#include "aibox/pipeline/PpeGlesInput.hpp"
#include "aibox/pipeline/PpeTracking.hpp"
#include "../../plugins/trackidoverlay/overlay_memory.hpp"
#include "../../plugins/aiboxframemeta_common/gstaiboxframemeta.h"
#include "../../plugins/qtifaceinfer/gst_plugin/gstfaceresultstatemeta.h"
#include <sys/stat.h>
#ifdef AIBOX_RENDER_CL
#include "aibox/pipeline/OverlayCopyCL.hpp"
#endif
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>
#include <unordered_map>

namespace aibox::pipeline {
namespace {
// Scratch buffers for tracked qtivoverlay only. PPE reads the decoder buffer directly.
constexpr guint kSlots = 3;
constexpr guint kOutputSlots = 12;  // per camera: encode + terminal + in-flight render
constexpr guint kHistorySlots = 16; // separate render history, never decoder surfaces
bool OptIn(const char* name) { return g_strcmp0(g_getenv(name), "1") == 0; }
struct TrackedOverlayPool { GstBufferPool base; guint allocated; };
struct TrackedOverlayPoolClass { GstBufferPoolClass base; };
G_DEFINE_TYPE(TrackedOverlayPool, tracked_overlay_pool, GST_TYPE_BUFFER_POOL)

GstFlowReturn Allocate(GstBufferPool* pool, GstBuffer** out, GstBufferPoolAcquireParams*) {
  auto* self = reinterpret_cast<TrackedOverlayPool*>(pool);
  auto* cfg = gst_buffer_pool_get_config(pool);
  guint size = 0, limit = 0;
  gst_buffer_pool_config_get_params(cfg, nullptr, &size, nullptr, &limit);
  gst_structure_free(cfg);
  // Never replace a retired FD under a live GLES import cache.
  if (self->allocated >= limit) return GST_FLOW_ERROR;
  try {
    auto* mem = overlay::AllocateDmaMemory(size);
    *out = gst_buffer_new();
    gst_buffer_append_memory(*out, mem);
    g_printerr("[OVERLAY_GLES_POOL] pool=%p fd=%d bytes=%u\n",
               static_cast<void*>(pool),
               gst_dmabuf_memory_get_fd(mem), size);
    ++self->allocated;
    return GST_FLOW_OK;
  } catch (const std::exception& ex) {
    GST_ERROR_OBJECT(pool, "%s", ex.what());
    return GST_FLOW_ERROR;
  }
}

void tracked_overlay_pool_class_init(TrackedOverlayPoolClass* cls) {
  GST_BUFFER_POOL_CLASS(cls)->alloc_buffer = Allocate;
}
void tracked_overlay_pool_init(TrackedOverlayPool* self) { self->allocated = 0; }

// Both passes select the same boxes, including the native blit limit.
auto DisplayBoxes(GstBuffer* src, guint width, guint height) {
  static const bool reid_only = g_strcmp0(g_getenv("AIBOX_REID_DISPLAY"), "1") == 0;
  gpointer iter = nullptr;
  std::vector<std::pair<unsigned, GstVideoRegionOfInterestMeta*>> ranked;
  std::unordered_map<GQuark, unsigned> counts;
  while (auto* m = gst_buffer_iterate_meta_filtered(
             src, &iter, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
    auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(m);
    auto* det = gst_video_region_of_interest_meta_get_param(roi, "ObjectDetection");
    guint color = 0;
    if (!det || !roi->roi_type || !roi->w || !roi->h || roi->x >= width || roi->y >= height ||
        !gst_structure_get_uint(det, "color", &color) || !(color & 255)) continue;
    if (reid_only) {
      if (roi->roi_type != g_quark_from_static_string("human") &&
          roi->roi_type != g_quark_from_static_string("gesture")) continue;
      const auto* track = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
      // The demo admits weaker detections for distant tracked people. Keep
      // the original public threshold until identity evidence is available.
      const auto* value = gst_structure_get_value(det, "confidence");
      const double confidence = value && G_VALUE_HOLDS_DOUBLE(value) ? g_value_get_double(value) :
                                value && G_VALUE_HOLDS_FLOAT(value) ? g_value_get_float(value) : 0;
      if (!DisplayPersonId(track) && confidence < 70.) continue;
    }
    ranked.emplace_back(counts[roi->roi_type]++, roi);
  }
  // Limit native blits without dropping any detector metadata downstream.
  if (ranked.size() > 50) {
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    ranked.resize(50);
  }
  return ranked;
}

void DisplayRois(GstBuffer* dst, GstBuffer* src, guint width, guint height) {
  for (const auto& entry : DisplayBoxes(src, width, height)) {
    auto* roi = entry.second;
    auto* det = gst_video_region_of_interest_meta_get_param(roi, "ObjectDetection");
    auto label = roi->roi_type;
    auto* caption = gst_structure_copy(det);
    gst_structure_remove_field(caption, "tracking-id");
    if (label == g_quark_from_static_string("gesture")) {
      auto* track = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
      const auto person = DisplayPersonId(track);
      const auto id = person ? person : DisplayTemporaryId(track);
      if (id && id <= G_MAXUINT) {
        if (!person) label = g_quark_from_static_string("gesture T");
        gst_structure_set(caption, "tracking-id", G_TYPE_UINT, guint(id), nullptr);
      }
    }
    auto* box = gst_buffer_add_video_region_of_interest_meta_id(dst, label, roi->x, roi->y,
        std::min(roi->w, width - roi->x), std::min(roi->h, height - roi->y));
    if (!box) {
      gst_structure_free(caption);
      throw std::runtime_error("display ROI allocation failed");
    }
    gst_video_region_of_interest_meta_add_param(box, caption);
  }
}

// Same 5x7 glyphs as the original OpenCL overlay. Use the already mapped
// write-back plane so no asynchronous work can outlive the DMA slot.
void DrawIds(GstBuffer* src, guint8* y, int stride, guint width, guint height) {
  static constexpr guint8 rows[][7] = {
      {14,17,19,21,25,17,14}, {4,12,4,4,4,4,14}, {14,17,1,2,4,8,31},
      {30,1,1,14,1,1,30}, {2,6,10,18,31,2,2}, {31,16,16,30,1,1,30},
      {14,16,16,30,17,17,14}, {31,1,2,4,8,8,8}, {14,17,17,14,17,17,14},
      {14,17,17,15,1,1,14}, {31,4,4,4,4,4,4}};
  for (const auto& entry : DisplayBoxes(src, width, height)) {
    auto* roi = entry.second;
    if (roi->roi_type != g_quark_from_static_string("human")) continue;
    auto* track = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
    const auto person = DisplayPersonId(track);
    const auto id = person ? person : DisplayTemporaryId(track);
    if (!id) continue;
    const auto text = (person ? "" : "T") + std::to_string(id);
    const int w = std::min(roi->w, width - roi->x);
    const int h = std::min(roi->h, height - roi->y);
    // Wrap only when even a single-pixel font cannot fit the full number.
    const int per_line = std::min(int(text.size()), (w - 5) / 6);
    if (per_line <= 0) continue;
    const int lines = (int(text.size()) + per_line - 1) / per_line;
    const int scale = std::min({std::clamp(int(height / 270), 2, 4),
                                (w - 6) / (6 * per_line - 1), (h - 6) / (10 * lines - 3)});
    if (scale < 1) continue;
    auto* start = y + gsize(roi->y + 3) * stride + roi->x + 3;
    for (int border : {1, 0}) {
      for (int i = 0; i < int(text.size()); ++i) {
        const char c = text[i];
        auto* glyph = start + gsize(i / per_line * 10 * scale) * stride + i % per_line * 6 * scale;
        const auto& bits = rows[c == 'T' ? 10 : c - '0'];
        for (int r = 0; r < 7; ++r) {
          for (int col = 0; col < 5; ++col) {
            if (!(bits[r] & (16 >> col))) continue;
            for (int dy = -border; dy < scale + border; ++dy)
              std::memset(glyph + gssize(r * scale + dy) * stride + col * scale - border,
                          border ? 16 : 235, scale + 2 * border);
          }
        }
      }
    }
  }
}

struct Input {
  GstBufferPool* pool = nullptr;
  GstVideoInfo format{};
  guint pitch = 0;
  gsize uv = 0;
  guint count = 0;
  const bool forward = OptIn("AIBOX_OVERLAY_FORWARD");
  const bool stats = OptIn("AIBOX_COPY_STATS");
#ifdef AIBOX_RENDER_CL
  OverlayCopyCL copier;
#endif
  const bool gpu = OptIn("AIBOX_OVERLAY_GPU_COPY");
  guint64 read_us = 0, write_us = 0, outputs = 0, misses = 0;
  guint64 bytes = 0;
  GstMemory* render_memory = nullptr;  // borrowed until synchronous src probe
  ~Input() {
    if (pool) {
      gst_buffer_pool_set_active(pool, FALSE);
      gst_object_unref(pool);
    }
  }

  void Configure(GstPad* pad) {
    std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> caps(
        gst_pad_get_current_caps(pad), gst_caps_unref);
    GstVideoInfo info{};
    if (!caps || !gst_video_info_from_caps(&info, caps.get()) ||
        GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12 ||
        info.width <= 0 || info.height <= 0 || info.width > 16384 || info.height > 16384 ||
        info.width % 2 || info.height % 2)
      throw std::runtime_error("expected linear NV12");
    if (pool) {
      if (info.width == format.width && info.height == format.height) return;
      // The synchronous renderer returned the previous frame before CAPS.
      // Each mixed branch owns its pool independently of the other cameras.
      gst_buffer_pool_set_active(pool, FALSE);
      gst_clear_object(&pool);
    }
    format = info;
    pitch = GST_ROUND_UP_128(info.width);
    uv = pitch * GST_ROUND_UP_32(info.height);
    const guint bytes = (uv + pitch * GST_ROUND_UP_16(info.height / 2) + 4095) & ~gsize(4095);
    pool = GST_BUFFER_POOL(g_object_new(tracked_overlay_pool_get_type(), nullptr));
    auto* cfg = gst_buffer_pool_get_config(pool);
    const bool retain = OptIn("AIBOX_SNAPSHOT_SHARED") && OptIn("AIBOX_SNAPSHOT_RENDER_REF");
    const guint slots = forward ? kOutputSlots + (retain ? kHistorySlots : 0) : kSlots;
    gst_buffer_pool_config_set_params(cfg, caps.get(), bytes, slots, slots);
    if (!gst_buffer_pool_set_config(pool, cfg) || !gst_buffer_pool_set_active(pool, TRUE))
      throw std::runtime_error("could not activate DMA pool");
  }

  GstBuffer* Copy(GstPad* pad, GstBuffer* src, bool early = false) {
    Configure(pad);
    const guint w = format.width, h = format.height;
    GstBufferPoolAcquireParams params{};
    params.flags = GST_BUFFER_POOL_ACQUIRE_FLAG_DONTWAIT;
    GstBuffer* raw = nullptr;
    auto flow = gst_buffer_pool_acquire_buffer(pool, &raw, &params);
    if (forward && flow == GST_FLOW_EOS) {
      if (++misses % 32 == 1)
        g_printerr("[OVERLAY_POOL_FULL] pad=%s:%s misses=%" G_GUINT64_FORMAT "\n",
                   GST_DEBUG_PAD_NAME(pad), misses);
      return nullptr;  // DONTWAIT: never publish the original in place of an annotated frame.
    }
    if (flow != GST_FLOW_OK)
      throw std::runtime_error("no free overlay slot");
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> dst(raw, gst_buffer_unref);
    if (!gst_buffer_copy_into(raw, src, GST_BUFFER_COPY_TIMESTAMPS, 0, -1))
      throw std::runtime_error("metadata copy failed");
    if (!early) DisplayRois(raw, src, w, h);
    GST_BUFFER_FLAG_UNSET(raw, GST_BUFFER_FLAG_TAG_MEMORY);
    while (auto* parent = gst_buffer_get_meta(raw, GST_PARENT_BUFFER_META_API_TYPE))
      if (!gst_buffer_remove_meta(raw, parent)) throw std::runtime_error("locked parent");
    while (auto* old = gst_buffer_get_video_meta(raw))
      if (!gst_buffer_remove_meta(raw, &old->meta)) throw std::runtime_error("locked layout");
    gsize offsets[GST_VIDEO_MAX_PLANES] = {0, uv};
    gint strides[GST_VIDEO_MAX_PLANES] = {int(pitch), int(pitch)};
    if (!gst_buffer_add_video_meta_full(raw, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12,
                                        w, h, 2, offsets, strides))
      throw std::runtime_error("DMA layout missing");
    const auto start = stats ? g_get_monotonic_time() : 0;
    if (early && gpu) {
#ifdef AIBOX_RENDER_CL
      copier.Run(src, raw, format, pitch, uv);
      if (stats && outputs % 256 == 0) {
        // Sample only during acceptance, before the privacy pass and without
        // keeping a CPU mapping across either GPU operation.
        GstVideoFrame a{}, b{};
        if (!gst_video_frame_map(&a, &format, src, GST_MAP_READ))
          throw std::runtime_error("copy check input map");
        if (!gst_video_frame_map(&b, &format, raw, GST_MAP_READ)) {
          gst_video_frame_unmap(&a);
          throw std::runtime_error("copy check output map");
        }
        bool equal = true;
        for (guint i = 0; i < 2; ++i) {
          auto* lhs = static_cast<guint8*>(GST_VIDEO_FRAME_PLANE_DATA(&a, i));
          auto* rhs = static_cast<guint8*>(GST_VIDEO_FRAME_PLANE_DATA(&b, i));
          for (guint y = 0; y < (i ? h/2 : h); ++y)
            if (std::memcmp(lhs + y*GST_VIDEO_FRAME_PLANE_STRIDE(&a,i),
                            rhs + y*GST_VIDEO_FRAME_PLANE_STRIDE(&b,i), w)) equal = false;
        }
        gst_video_frame_unmap(&b);
        gst_video_frame_unmap(&a);
        if (!equal) throw std::runtime_error("GPU overlay copy mismatch");
        g_printerr("[RENDER_VERIFY] pad=%s:%s identical=1\n", GST_DEBUG_PAD_NAME(pad));
      }
#else
      throw std::runtime_error("OpenCL render copy unavailable");
#endif
    } else {
      Transfer(src, raw, false);
    }
    if (stats) read_us += g_get_monotonic_time() - start;
    render_memory = gst_buffer_peek_memory(raw, 0);
    if (forward) {
      // Mini-object qdata is not propagated by buffer copies. Only output
      // pool members can be held by the bounded, read-only alarm history.
      static const auto private_frame = g_quark_from_static_string("aibox-private-render-frame");
      gst_mini_object_set_qdata(GST_MINI_OBJECT(raw), private_frame, GINT_TO_POINTER(1), nullptr);
    }
    if (early) {
      PublishMetadata(src, raw);
      if (stats && ++outputs % 100 == 0)
        g_printerr("[RENDER_INPUT] gpu=%d pad=%s:%s frames=%" G_GUINT64_FORMAT " us=%" G_GUINT64_FORMAT
                   " misses=%" G_GUINT64_FORMAT "\n", gpu, GST_DEBUG_PAD_NAME(pad), outputs, read_us, misses);
    }
    return dst.release();
  }

  // The slot is the output. Never swap memory on a decoder-owned buffer.
  // Only the display ROIs were clipped to 50; the event branch gets all ROIs.
  void Publish(GstBuffer* original, GstBuffer* slot) {
    const guint w = format.width, h = format.height;
    if (!overlay::Exclusive(slot) || gst_buffer_n_memory(slot) != 1 ||
        gst_buffer_peek_memory(slot, 0) != render_memory)
      throw std::runtime_error("overlay slot memory changed");
    {
      overlay::MappedMemory plane;
      plane.Open(render_memory);
      DrawIds(original, plane.At(0, gsize(pitch) * h), pitch, w, h);
      if (!plane.Close()) throw std::runtime_error("ID sync failed");
    }
    PublishMetadata(original, slot);
  }

  void PublishMetadata(GstBuffer* original, GstBuffer* slot) {
    const guint w = format.width, h = format.height;
    auto clear = [slot](GType type) {
      while (auto* meta = gst_buffer_get_meta(slot, type))
        if (!gst_buffer_remove_meta(slot, meta)) throw std::runtime_error("locked display meta");
    };
    clear(GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE);
    clear(GST_VIDEO_META_API_TYPE);
    if (!gst_buffer_copy_into(slot, original, GST_BUFFER_COPY_METADATA, 0, -1))
      throw std::runtime_error("overlay metadata transfer failed");
    clear(GST_PARENT_BUFFER_META_API_TYPE);
    clear(GST_VIDEO_META_API_TYPE);
    GST_BUFFER_FLAG_UNSET(slot, GST_BUFFER_FLAG_TAG_MEMORY);
    gsize offsets[GST_VIDEO_MAX_PLANES] = {0, uv};
    gint strides[GST_VIDEO_MAX_PLANES] = {int(pitch), int(pitch)};
    if (!gst_buffer_add_video_meta_full(slot, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12,
                                        w, h, 2, offsets, strides))
      throw std::runtime_error("output DMA layout missing");
    const auto api = g_type_from_name("GstAiboxFrameMetaAPI");
    const auto* src = api ? reinterpret_cast<GstAiboxFrameMeta*>(gst_buffer_get_meta(original, api)) : nullptr;
    const auto* dst = api ? reinterpret_cast<GstAiboxFrameMeta*>(gst_buffer_get_meta(slot, api)) : nullptr;
    const auto roi = GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE;
    const auto faces = g_type_from_name("GstFaceDetectionMetaAPI");
    if (!src || !dst || !src->camera_id || g_strcmp0(src->camera_id, dst->camera_id) ||
        src->frame_id != dst->frame_id || src->pts != dst->pts ||
        GST_BUFFER_PTS(slot) != GST_BUFFER_PTS(original) ||
        GST_BUFFER_DTS(slot) != GST_BUFFER_DTS(original) ||
        GST_BUFFER_OFFSET(slot) != GST_BUFFER_OFFSET(original) ||
        gst_buffer_get_n_meta(slot, roi) != gst_buffer_get_n_meta(original, roi) ||
        (faces && gst_buffer_get_n_meta(slot, faces) != gst_buffer_get_n_meta(original, faces)))
      throw std::runtime_error("output frame or detection mismatch");

    // Face state deliberately has no generic transform. Only after privacy
    // processing, for the very same frame, carry its validated inline payload.
    const auto status = g_type_from_name("GstFaceResultStateMetaAPI");
    auto* m = status ? gst_buffer_get_meta(original, status) : nullptr;
    if (m && !gst_buffer_get_meta(slot, status)) {
      const auto* state = reinterpret_cast<GstFaceResultStateMeta*>(m);
      if (m->info->size != sizeof(*state) || state->struct_size != sizeof(*state) ||
          state->abi_version != FACE_RESULT_STATE_META_ABI_VERSION ||
          state->applied_video_frame_id != src->frame_id)
        throw std::runtime_error("face state identity mismatch");
      auto* copy = gst_buffer_add_meta(slot, m->info, nullptr);
      if (!copy) throw std::runtime_error("face state allocation failed");
      constexpr auto start = offsetof(GstFaceResultStateMeta, abi_version);
      std::memcpy(reinterpret_cast<guint8*>(copy) + start,
                  reinterpret_cast<const guint8*>(state) + start, sizeof(*state) - start);
    }
    if (stats && outputs % 100 == 0) {
      struct stat st{};
      const int fd = gst_dmabuf_memory_get_fd(render_memory);
      if (fstat(fd, &st)) throw std::runtime_error("output DMA identity unavailable");
      g_printerr("[OVERLAY_FORWARD] cam=%s frame=%" G_GUINT64_FORMAT " fd=%d ino=%" G_GUINT64_FORMAT
                 " stride=%u uv=%zu rois=%u\n", src->camera_id, src->frame_id, fd,
                 guint64(st.st_ino), pitch, uv, gst_buffer_get_n_meta(slot, roi));
    }
  }

  void Transfer(GstBuffer* original, GstBuffer* slot, bool write_back) const {
    const auto* meta = gst_buffer_get_video_meta(original);
    const guint w = format.width, h = format.height;
    if (meta && (meta->n_planes != 2 || meta->format != GST_VIDEO_FORMAT_NV12 ||
                 meta->width != w || meta->height != h))
      throw std::runtime_error("NV12 layout mismatch");
    overlay::MappedMemory planes[2], dma;
    dma.Open(gst_buffer_peek_memory(slot, 0), write_back ? GST_MAP_READ : GST_MAP_READWRITE);
    for (unsigned p = 0; p < 2; ++p) {
      const auto offset = meta ? meta->offset[p] : format.offset[p];
      const gint stride = meta ? meta->stride[p] : format.stride[p];
      const guint rows = p ? h / 2 : h;
      const gsize extent = gsize(rows - 1) * stride + w;
      guint index = 0, blocks = 0;
      gsize skip = 0;
      if (stride < int(w) || offset > gst_buffer_get_size(original) ||
          extent > gst_buffer_get_size(original) - offset ||
          !gst_buffer_find_memory(original, offset, extent, &index, &blocks, &skip) ||
          index >= 2 || blocks != 1)
        throw std::runtime_error("truncated NV12 input");
      planes[index].Open(gst_buffer_peek_memory(original, index),
                         write_back ? GST_MAP_READWRITE : GST_MAP_READ);
      auto* in = planes[index].At(skip, extent);
      auto* out = dma.At(p ? uv : 0, gsize(rows) * pitch);
      if (write_back) std::swap(in, out);
      if (stride == int(w) && pitch == w) std::memcpy(out, in, extent);
      else for (guint y = 0; y < rows; ++y)
        std::memcpy(out + gsize(y) * (write_back ? stride : pitch),
                    in + gsize(y) * (write_back ? pitch : stride), w);
      if (write_back && p == 0) DrawIds(original, out, stride, w, h);
    }
    if (!dma.Close() || !planes[0].Close() || !planes[1].Close())
      throw std::runtime_error("DMA sync failed");
  }
};

// Split the immutable decoder input and the writable render slot before
// face inference. No CPU wait for the asynchronous SCRFD worker is needed.
static GQuark SourceKey() { return g_quark_from_static_string("aibox-face-immutable-input"); }
static GQuark EarlyKey() { return g_quark_from_static_string("aibox-render-slot"); }
static void UnrefBuffer(gpointer data) { gst_buffer_unref(GST_BUFFER(data)); }

GstPadProbeReturn SplitFrame(GstPad* pad, GstPadProbeInfo* info, gpointer data) noexcept {
  auto* frame = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!frame || (!gst_buffer_get_size(frame) && GST_BUFFER_FLAG_IS_SET(frame, GST_BUFFER_FLAG_GAP)))
    return GST_PAD_PROBE_OK;
  auto& state = *static_cast<Input*>(data);
  try {
    auto* slot = state.Copy(pad, frame, true);
    if (!slot) return GST_PAD_PROBE_DROP;
    gst_mini_object_set_qdata(GST_MINI_OBJECT(slot), EarlyKey(), state.render_memory, nullptr);
    gst_mini_object_set_qdata(GST_MINI_OBJECT(slot), SourceKey(), frame, UnrefBuffer);
    GST_PAD_PROBE_INFO_DATA(info) = slot;
    return GST_PAD_PROBE_OK;
  } catch (const std::exception& e) {
    if (auto* element = gst_pad_get_parent_element(pad)) {
      GST_ELEMENT_ERROR(element, RESOURCE, FAILED, ("Render input failed"), ("%s", e.what()));
      gst_object_unref(element);
    }
    return GST_PAD_PROBE_DROP;
  }
}

void RemoveRois(GstBuffer* frame) {
  while (auto* roi = gst_buffer_get_meta(frame, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE))
    if (!gst_buffer_remove_meta(frame, roi)) throw std::runtime_error("locked overlay ROI");
}

void CopyRois(GstBuffer* dst, GstBuffer* src) {
  GstMetaTransformCopy copy{FALSE, 0, gst_buffer_get_size(src)};
  gpointer it = nullptr;
  while (auto* m = gst_buffer_iterate_meta_filtered(src, &it, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE))
    if (!m->info->transform_func ||
        !m->info->transform_func(dst, m, src, _gst_meta_transform_copy, &copy))
      throw std::runtime_error("ROI copy failed");
}

// The early slot already carries the full frame and privacy metadata. Only
// trade the business ROIs for the limited display list during GPU rendering.
void RenderEarly(GstBuffer* frame, bool before) {
  static const auto key = g_quark_from_static_string("aibox-render-rois");
  auto* obj = GST_MINI_OBJECT(frame);
  auto* mem = gst_mini_object_get_qdata(obj, EarlyKey());
  auto* meta = gst_buffer_get_video_meta(frame);
  if (!mem || mem != gst_buffer_peek_memory(frame, 0) || !overlay::Exclusive(frame) ||
      !meta || meta->n_planes != 2 || meta->stride[0] < gint(meta->width))
    throw std::runtime_error("render slot changed");
  if (before) {
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> saved(gst_buffer_new(), gst_buffer_unref);
    CopyRois(saved.get(), frame);
    RemoveRois(frame);
    DisplayRois(frame, saved.get(), meta->width, meta->height);
    gst_mini_object_set_qdata(obj, key, saved.release(), UnrefBuffer);
  } else {
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> saved(
        static_cast<GstBuffer*>(gst_mini_object_steal_qdata(obj, key)), gst_buffer_unref);
    if (!saved) throw std::runtime_error("missing saved ROIs");
    RemoveRois(frame);
    CopyRois(frame, saved.get());
    overlay::MappedMemory plane;
    plane.Open(static_cast<GstMemory*>(mem));
    DrawIds(frame, plane.At(meta->offset[0], gsize(meta->stride[0])*meta->height),
            meta->stride[0], meta->width, meta->height);
    if (!plane.Close()) throw std::runtime_error("render ID sync failed");
    gst_mini_object_steal_qdata(obj, EarlyKey());
  }
}

// GLES sees a fixed private pool only. Forward mode gives downstream ownership
// of the rendered slot until both the encoder and terminal readers release it.
GstPadProbeReturn RenderFrame(GstPad* pad, GstPadProbeInfo* info, gpointer data) noexcept {
  auto* frame = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!frame) return GST_PAD_PROBE_OK;
  static const GQuark key = g_quark_from_static_string("aibox-overlay-original");
  auto& state = *static_cast<Input*>(data);
  try {
    if (gst_mini_object_get_qdata(GST_MINI_OBJECT(frame), EarlyKey())) {
      const bool before = GST_PAD_DIRECTION(pad) == GST_PAD_SINK;
      RenderEarly(frame, before);
      if (!before && state.stats && ++state.outputs % 100 == 0)
        g_printerr("[OVERLAY_INPLACE] pad=%s:%s frames=%" G_GUINT64_FORMAT " out_bytes=0\n",
                   GST_DEBUG_PAD_NAME(pad), state.outputs);
      return GST_PAD_PROBE_OK;
    }
    if (GST_PAD_DIRECTION(pad) == GST_PAD_SINK) {
      if (!gst_buffer_get_size(frame) && GST_BUFFER_FLAG_IS_SET(frame, GST_BUFFER_FLAG_GAP))
        return GST_PAD_PROBE_OK;
      if (!overlay::Exclusive(frame)) throw std::runtime_error("shared overlay destination");
      auto* slot = state.Copy(pad, frame);
      if (!slot) return GST_PAD_PROBE_DROP;
      gst_mini_object_set_qdata(GST_MINI_OBJECT(slot), key, frame,
          [](gpointer p) { gst_buffer_unref(GST_BUFFER(p)); });
      GST_PAD_PROBE_INFO_DATA(info) = slot;
    } else {
      auto* original = static_cast<GstBuffer*>(gst_mini_object_steal_qdata(GST_MINI_OBJECT(frame), key));
      if (!original && !gst_buffer_get_size(frame) && GST_BUFFER_FLAG_IS_SET(frame, GST_BUFFER_FLAG_GAP))
        return GST_PAD_PROBE_OK;
      std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> owner(original, gst_buffer_unref);
      if (!original || !overlay::Exclusive(original) || frame->pool != state.pool ||
          GST_BUFFER_PTS(original) != GST_BUFFER_PTS(frame))
        throw std::runtime_error("overlay frame ownership or timestamp mismatch");
      if (state.forward) {
        state.Publish(original, frame);
      } else {
        const auto start = state.stats ? g_get_monotonic_time() : 0;
        state.Transfer(original, frame, true);
        if (state.stats) state.write_us += g_get_monotonic_time() - start;
        GST_PAD_PROBE_INFO_DATA(info) = owner.release();
        gst_buffer_unref(frame);
      }
      state.render_memory = nullptr;
      if (state.stats) {
        state.bytes += guint64(state.format.width) * state.format.height * 3 / 2;
        if (++state.outputs % 100 == 0)
          g_printerr("[OVERLAY_COPY] pad=%s:%s frames=%" G_GUINT64_FORMAT
                     " in_bytes=%" G_GUINT64_FORMAT " out_bytes=%" G_GUINT64_FORMAT
                     " in_us=%" G_GUINT64_FORMAT " out_us=%" G_GUINT64_FORMAT
                     " misses=%" G_GUINT64_FORMAT "\n", GST_DEBUG_PAD_NAME(pad),
                     state.outputs, state.bytes, state.forward ? guint64(0) : state.bytes,
                     state.read_us, state.write_us, state.misses);
      }
      if (++state.count % 1000 == 1)
        g_printerr("[TRACK_QTIVOVERLAY] pool=%p frames=%u\n", static_cast<void*>(state.pool), state.count);
    }
    return GST_PAD_PROBE_OK;
  } catch (const std::exception& ex) {
    if (auto* element = gst_pad_get_parent_element(pad)) {
      GST_ELEMENT_ERROR(element, RESOURCE, FAILED, ("Tracked GPU overlay failed"), ("%s", ex.what()));
      gst_object_unref(element);
    }
    return GST_PAD_PROBE_DROP;
  }
}

}  // namespace

bool AttachRenderSplit(GstElement* face) {
  auto* pad = gst_element_get_static_pad(face, "sink");
  if (!pad) return false;
  auto* state = new Input;
  g_object_set_data_full(G_OBJECT(face), "aibox-render-pool", state,
                         [](gpointer p) { delete static_cast<Input*>(p); });
  auto id = gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, SplitFrame, state, nullptr);
  gst_object_unref(pad);
  return id != 0;
}

bool AttachTrackedGlesOverlay(GstElement* element) {
  auto* state = new Input;
  g_object_set_data_full(G_OBJECT(element), "aibox-overlay-pool", state,
                         [](gpointer p) { delete static_cast<Input*>(p); });
  for (const char* name : {"sink", "src"}) {
    auto* pad = gst_element_get_static_pad(element, name);
    if (!pad) return false;
    const auto id = gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, RenderFrame, state, nullptr);
    gst_object_unref(pad);
    if (!id) return false;
  }
  return true;
}
}  // namespace aibox::pipeline
