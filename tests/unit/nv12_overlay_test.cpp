#include "aibox/pipeline/PpeTracking.hpp"
#include "../../plugins/trackidoverlay/overlay_memory.hpp"

#include <gst/allocators/gstdmabuf.h>
#include <gst/check/gstharness.h>
#include <gst/video/video.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void Check(bool ok, const char* reason) {
  if (!ok) {
    std::fprintf(stderr, "nv12_overlay_test: %s\n", reason);
    std::exit(1);
  }
}

// The visible planes start after a prefix and have both row and scanline padding.
constexpr int width = 320, height = 180, pitch = 352, first = 64;
constexpr int uv = first + 192 * pitch, bytes = uv + 96 * pitch;
constexpr guint8 background = 105;

GstBuffer* Frame(int heap, bool split, unsigned seq) {
  auto* buffer = gst_buffer_new();
  for (int size : {split ? uv : bytes, split ? bytes - uv : 0}) {
    if (!size) continue;
    GstMemory* memory;
    if (heap >= 0) {
      dma_heap_allocation_data alloc{};
      alloc.len = size;
      alloc.fd_flags = O_CLOEXEC | O_RDWR;
      Check(ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc) == 0, "DMA allocation");
      auto* allocator = gst_fd_allocator_new();
      memory = gst_fd_allocator_alloc(allocator, alloc.fd, size, GST_FD_MEMORY_FLAG_NONE);
      gst_object_unref(allocator);
    } else {
      memory = gst_allocator_alloc(nullptr, size, nullptr);
    }
    gst_buffer_append_memory(buffer, memory);
  }
  Check(gst_buffer_memset(buffer, 0, background, bytes) == bytes, "initialize");
  gsize offsets[GST_VIDEO_MAX_PLANES] = {first, uv};
  gint strides[GST_VIDEO_MAX_PLANES] = {pitch, pitch};
  gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12,
                                width, height, 2, offsets, strides);
  GST_BUFFER_PTS(buffer) = seq * (GST_SECOND / 25);
  return buffer;
}

std::vector<guint8> Render(GstHarness* h, int heap, bool split, unsigned seq, guint64 id,
                           guint64 temporary, guint color = 0xff0000ffU, bool invalid = false) {
  using namespace aibox::pipeline;
  GstBuffer* frame = Frame(heap, split, seq);
  auto* memory = gst_buffer_peek_memory(frame, 0);
  auto* last = gst_buffer_peek_memory(frame, split ? 1 : 0);
  auto* roi = gst_buffer_add_video_region_of_interest_meta(frame, "human", 30, 48, 110, 120);
  gst_video_region_of_interest_meta_add_param(roi, gst_structure_new("ObjectDetection",
      "color", G_TYPE_UINT, color, "confidence", G_TYPE_DOUBLE, 97.0, nullptr));
  gst_video_region_of_interest_meta_add_param(roi, gst_structure_new(kPpeTrackRoiParam,
      kBoxPersonIdField, G_TYPE_UINT64, id, kBoxTemporaryIdField, G_TYPE_UINT64, temporary,
      kPpeTrackIdField, G_TYPE_UINT, 501u, nullptr));
  auto* edge = gst_buffer_add_video_region_of_interest_meta(frame, "white_hat", 312, 174, 50, 40);
  gst_video_region_of_interest_meta_add_param(edge, gst_structure_new("ObjectDetection",
      "color", G_TYPE_UINT, color, nullptr));
  if (invalid) gst_buffer_get_video_meta(frame)->offset[1] = bytes - 8;
  auto* out = gst_harness_push_and_pull(h, frame);
  Check(out && out == frame && GST_BUFFER_PTS(out) == seq * (GST_SECOND / 25), "frame or PTS changed");
  Check(gst_buffer_n_memory(out) == (split ? 2u : 1u) && gst_buffer_peek_memory(out, 0) == memory &&
        gst_buffer_peek_memory(out, split ? 1 : 0) == last, "replaced decoder allocation");
  Check(gst_buffer_get_n_meta(out, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE) == 2 &&
        DisplayPersonId(gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam)) == id,
        "ROI metadata lost");
  std::vector<guint8> raw(bytes);
  Check(gst_buffer_extract(out, 0, raw.data(), raw.size()) == raw.size(), "read back");
  gst_buffer_unref(out);
  for (int i = 0; i < bytes; ++i) {
    const int offset = i < uv ? i - first : i - uv;
    if (invalid || !color || offset < 0 || offset % pitch >= width ||
        offset / pitch >= (i < uv ? height : height / 2))
      Check(raw[i] == background, "overwrote padding, invisible ROI or invalid frame");
  }
  if (invalid || !color) return {};
  Check(raw[first + 80 * pitch + 30] != background && raw[uv + 40 * pitch + 31] > 160,
        "missing red detection edge without a GLES compositor");
  Check(raw[first + 174 * pitch + 315] != background, "clipped ROI disappeared");
  std::vector<guint8> label;
  for (int y = 70; y < 132; ++y)
    label.insert(label.end(), raw.begin() + first + y * pitch + 35, raw.begin() + first + y * pitch + 134);
  return label;
}
}  // namespace

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  Check(argc == 2, "expected renderer library path");
  auto* element = gst_element_factory_make("qtivideotemplate", nullptr);
  if (!element) return 77;
  auto* sink = gst_element_get_static_pad(element, "sink");
  Check(gst_pad_add_probe(sink, GST_PAD_PROBE_TYPE_BUFFER, aibox::overlay::PrepareFrame,
                          nullptr, nullptr) != 0, "install ownership probe");
  gst_object_unref(sink);
  g_object_set(element, "custom-lib-name", argv[1], "custom-params", "overlay-test", nullptr);
  auto* harness = gst_harness_new_with_element(element, "sink", "src");
  gst_object_unref(element);
  const char* caps = "video/x-raw,format=NV12,width=320,height=180,framerate=25/1";
  gst_harness_set_caps_str(harness, caps, caps);
  const int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
  const auto empty = Render(harness, -1, false, 0, 0, 0);
  Check(std::all_of(empty.begin(), empty.end(), [](auto v) { return v == background; }),
        "internal tracker id exposed");
  const auto person = Render(harness, -1, true, 1, 7, 0);
  const auto provisional = Render(harness, -1, false, 2, 0, 7);
  Check(empty != person && empty != provisional && person != provisional, "missing ID or T prefix");
  Render(harness, -1, true, 3, 0, 0, 0);
  Render(harness, -1, false, 4, 7, 0, 0xff0000ffU, true);
  if (heap >= 0) {
    for (bool split : {false, true}) {
      for (bool shared_header : {false, true}) {
        auto* input = Frame(heap, split, 134);
        auto* roi = gst_buffer_add_video_region_of_interest_meta(input, "human", 30, 48, 110, 120);
        gst_video_region_of_interest_meta_add_param(roi, gst_structure_new("ObjectDetection",
            "color", G_TYPE_UINT, 0xff0000ffU, nullptr));
        gst_video_region_of_interest_meta_add_param(roi, gst_structure_new(aibox::pipeline::kPpeTrackRoiParam,
            aibox::pipeline::kBoxPersonIdField, G_TYPE_UINT64, guint64{7}, nullptr));
        auto* held = shared_header ? gst_buffer_ref(input) : gst_buffer_copy(input);
        auto* out = gst_harness_push_and_pull(harness, input);
        Check(out && GST_BUFFER_PTS(out) == GST_BUFFER_PTS(held), "shared buffer PTS");
        Check(gst_buffer_n_memory(out) == (split ? 2u : 1u), "changed plane count");
        for (guint i = 0; i < gst_buffer_n_memory(out); ++i) {
          auto* mem = gst_buffer_peek_memory(out, i);
          Check(mem != gst_buffer_peek_memory(held, i) && gst_is_dmabuf_memory(mem),
                "shared frame needs a private DMA-BUF");
        }
        auto* layout = gst_buffer_get_video_meta(out);
        Check(layout && layout->offset[1] == uv && layout->stride[0] == pitch,
              "lost padded NV12 layout");
        std::vector<guint8> raw(bytes);
        Check(gst_buffer_extract(held, 0, raw.data(), bytes) == bytes &&
              std::all_of(raw.begin(), raw.end(), [](auto v) { return v == background; }),
              "modified concurrent reader");
        Check(gst_buffer_extract(out, 0, raw.data(), bytes) == bytes &&
              raw[first + 80 * pitch + 30] != background, "shared frame lost detection");
        for (int y = 70; y < 132; ++y)
          Check(std::equal(raw.begin() + first + y * pitch + 35, raw.begin() + first + y * pitch + 134,
                           person.begin() + (y - 70) * 99), "shared frame lost ID");
        gst_buffer_unref(out);
        gst_buffer_unref(held);
      }
    }
    std::puts("4 shared DMA frames passed");
    for (int i = 5; i < 133; ++i)
      Check(person == Render(harness, heap, i % 2, i, 7, 22), "stale mapping or wrong ID precedence");
    close(heap);
    std::puts("128 DMA frames passed");
  }
  gst_harness_teardown(harness);
}
