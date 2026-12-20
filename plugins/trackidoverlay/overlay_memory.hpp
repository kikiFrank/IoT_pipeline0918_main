#pragma once

#include <gst/allocators/gstdmabuf.h>
#include <gst/video/video.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace aibox::overlay {

// Map only the plane's owning memory. A GstBuffer write map may coalesce
// planes or replace a shared decoder DMA-BUF with a heap allocation.
class MappedMemory {
 public:
  MappedMemory() = default;
  MappedMemory(const MappedMemory&) = delete;
  MappedMemory& operator=(const MappedMemory&) = delete;
  ~MappedMemory() { Close(); }

  void Open(GstMemory* mem, GstMapFlags access = GST_MAP_READWRITE) {
    if (memory_) return;
    if ((access & GST_MAP_WRITE) && (GST_MEMORY_IS_READONLY(mem) || !gst_memory_is_writable(mem)))
      throw std::runtime_error("shared or read-only memory");
    // GstDmaBufAllocator already brackets its maps. QTI decoder buffers can
    // also be plain GstFdMemory, where CPU ownership must be requested here.
    if (!gst_memory_map(mem, &map_, access))
      throw std::runtime_error("memory map failed");
    memory_ = mem;
    if (gst_is_fd_memory(mem) && !gst_is_dmabuf_memory(mem)) {
      const int fd = gst_fd_memory_get_fd(mem);
      direction_ = access == GST_MAP_READ ? DMA_BUF_SYNC_READ : DMA_BUF_SYNC_RW;
      if (!Sync(fd, DMA_BUF_SYNC_START)) throw std::runtime_error("DMA sync start failed");
      fd_ = fd;
    }
  }

  bool Close() noexcept {
    if (!memory_) return true;
    const bool ok = fd_ < 0 || Sync(fd_, DMA_BUF_SYNC_END);
    gst_memory_unmap(memory_, &map_);
    memory_ = nullptr;
    fd_ = -1;
    return ok;
  }

  guint8* At(gsize offset, gsize extent) const {
    if (offset > map_.size || extent > map_.size - offset)
      throw std::runtime_error("truncated plane");
    return map_.data + offset;
  }

 private:
  bool Sync(int fd, uint64_t phase) const {
    dma_buf_sync sync{direction_ | phase};
    int result;
    do {
      result = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    } while (result < 0 && (errno == EINTR || errno == EAGAIN));
    return result == 0;
  }

  GstMemory* memory_ = nullptr;
  GstMapInfo map_{};
  uint64_t direction_ = 0;
  int fd_ = -1;
};

inline bool Exclusive(GstBuffer* buffer) {
  if (!gst_buffer_is_writable(buffer)) return false;
  for (guint i = 0; i < gst_buffer_n_memory(buffer); ++i) {
    auto* memory = gst_buffer_peek_memory(buffer, i);
    if (GST_MEMORY_IS_READONLY(memory) || !gst_memory_is_writable(memory)) return false;
  }
  return true;
}

inline GstMemory* AllocateDmaMemory(gsize bytes) {
  if (!bytes) throw std::runtime_error("empty memory");
  int heap = open("/dev/dma_heap/qcom,system", O_RDONLY | O_CLOEXEC);
  if (heap < 0) heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
  if (heap < 0) throw std::runtime_error("DMA heap unavailable");
  dma_heap_allocation_data alloc{};
  alloc.len = bytes;
  alloc.fd_flags = O_CLOEXEC | O_RDWR;
  const int rc = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc);
  close(heap);
  if (rc != 0) throw std::runtime_error("DMA allocation failed");
  auto* allocator = gst_dmabuf_allocator_new();
  auto* mem = gst_dmabuf_allocator_alloc(allocator, alloc.fd, bytes);
  gst_object_unref(allocator);
  if (!mem) {
    close(alloc.fd);
    throw std::runtime_error("DMA wrap failed");
  }
  return mem;
}

inline GstMemory* CopyPlaneMemory(GstMemory* source) {
  const auto bytes = gst_memory_get_sizes(source, nullptr, nullptr);
  std::unique_ptr<GstMemory, decltype(&gst_memory_unref)> target(
      AllocateDmaMemory(bytes), gst_memory_unref);
  MappedMemory from, to;
  from.Open(source, GST_MAP_READ);
  to.Open(target.get());
  std::memcpy(to.At(0, bytes), from.At(0, bytes), bytes);
  if (!to.Close() || !from.Close()) throw std::runtime_error("DMA copy sync failed");
  return target.release();
}

// Install upstream of face inference. Its result-state meta intentionally has
// no copy transform. No new header may be made between that stage and blur.
inline GstPadProbeReturn PrepareFrame(GstPad* pad, GstPadProbeInfo* info, gpointer) noexcept {
  auto* frame = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!frame || Exclusive(frame)) return GST_PAD_PROBE_OK;
  const gint64 start = g_get_monotonic_time();
  try {
    // Never swap storage in a frame owned by the decoder's buffer pool.
    const guint count = gst_buffer_n_memory(frame);
    if (!count || count > 2) throw std::runtime_error("unsupported memory count");
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> copy(
        gst_buffer_copy(frame), gst_buffer_unref);
    if (!copy || gst_buffer_n_memory(copy.get()) != count ||
        (gst_buffer_get_video_meta(frame) && !gst_buffer_get_video_meta(copy.get())))
      throw std::runtime_error("lost video layout");
    for (guint i = 0; i < count; ++i)
      gst_buffer_replace_memory(copy.get(), i, CopyPlaneMemory(gst_buffer_peek_memory(frame, i)));
    g_printerr("[OVERLAY_DMA_COPY] pad=%s:%s pts=%" G_GUINT64_FORMAT " us=%" G_GINT64_FORMAT "\n",
               GST_DEBUG_PAD_NAME(pad), GST_BUFFER_PTS(frame), g_get_monotonic_time() - start);
    GST_PAD_PROBE_INFO_DATA(info) = copy.release();
    gst_buffer_unref(frame);
    return GST_PAD_PROBE_OK;
  } catch (const std::exception& error) {
    g_printerr("[OVERLAY_DMA_DROP] pts=%" G_GUINT64_FORMAT " reason=%s\n",
               GST_BUFFER_PTS(frame), error.what());
    return GST_PAD_PROBE_DROP;
  }
}

}  // namespace aibox::overlay
