#include "aibox/pipeline/PpeTracking.hpp"

#include "overlay_memory.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// Qualcomm QIM SDK qtivideotemplate-defs.h ABI, as used by aibox_faceblur.
enum CustomStatus { Ok, Failed };
enum AllocationMode { Unused, InPlace };
struct CapsRange {
  int min_width, max_width, min_height, max_height;
  char formats[256];
};
struct CapsChoice {
  int width, height;
  char format[256];
};
struct Callbacks {
  void (*lock)(GstBuffer*);
  void (*unlock)(GstBuffer*);
  void (*allocate)(GstBuffer**, void*);
  CustomStatus (*done)(GstBuffer*, void*);
};

using aibox::overlay::MappedMemory;

class Surface {
 public:
  Surface(GstBuffer* buffer, const GstVideoInfo& info) {
    if (!gst_buffer_is_writable(buffer) || gst_buffer_n_memory(buffer) > 2)
      throw std::runtime_error("invalid NV12 buffer ownership");
    const auto* meta = gst_buffer_get_video_meta(buffer);
    const int w = info.width, h = info.height;
    if (meta && (meta->format != GST_VIDEO_FORMAT_NV12 || meta->n_planes != 2 ||
                 meta->width != guint(w) || meta->height != guint(h)))
      throw std::runtime_error("invalid NV12 metadata");
    gsize last_end = 0;
    for (unsigned p = 0; p < 2; ++p) {
      const int rows = p ? (h + 1) / 2 : h;
      const int cols = p ? (w + 1) / 2 : w;
      const int pitch = meta ? meta->stride[p] : info.stride[p];
      const gsize offset = meta ? meta->offset[p] : info.offset[p];
      const int row_bytes = cols * (p + 1);
      if (pitch < row_bytes || offset < last_end)
        throw std::runtime_error("invalid NV12 stride or offset");
      const gsize extent = gsize(rows - 1) * pitch + row_bytes;
      const gsize size = gst_buffer_get_size(buffer);
      guint index = 0, count = 0;
      gsize skip = 0;
      if (offset > size || extent > size - offset ||
          !gst_buffer_find_memory(buffer, offset, extent, &index, &count, &skip) || count != 1)
        throw std::runtime_error("plane outside decoder memory");
      last_end = offset + extent;
      auto& mapping = maps_[index];
      mapping.Open(gst_buffer_peek_memory(buffer, index));
      (p ? uv : y) = cv::Mat(rows, cols, p ? CV_8UC2 : CV_8UC1, mapping.At(skip, extent), pitch);
    }
  }

  void Finish() {
    const bool second = maps_[1].Close();
    if (!maps_[0].Close() || !second) throw std::runtime_error("DMA sync end failed");
  }

  cv::Mat y, uv;

 private:
  MappedMemory maps_[2];
};

struct Box {
  cv::Rect rect;
  guint color;
  const char* name;
  std::string id;
};

void DrawDetection(Surface& frame, const Box& box) {
  // Limited range BT.709. Draw only the outline and caption in the two planes.
  const int r = box.color >> 24, g = (box.color >> 16) & 255, b = (box.color >> 8) & 255;
  const auto y = cv::Scalar(16 + 0.183*r + 0.614*g + 0.062*b);
  const auto uv = cv::Scalar(128 - 0.101*r - 0.339*g + 0.439*b,
                             128 + 0.439*r - 0.399*g - 0.040*b);
  const auto paint = [&](cv::Rect rect, bool fill) {
    const auto end = rect.br();
    cv::Rect chroma(cv::Point(rect.x / 2, rect.y / 2), cv::Point((end.x+1)/2, (end.y+1)/2));
    cv::rectangle(frame.y, rect, y, fill ? cv::FILLED : 2);
    cv::rectangle(frame.uv, chroma, uv, fill ? cv::FILLED : 1);
  };
  paint(box.rect, false);
  constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
  const double scale = std::clamp(frame.y.rows / 1200.0, 0.4, 1.0);
  const int thick = frame.y.rows >= 720 ? 2 : 1;
  int baseline = 0;
  const auto text = cv::getTextSize(box.name, font, scale, thick, &baseline);
  const int w = std::min(frame.y.cols, text.width + 6);
  const int h = std::min(frame.y.rows, text.height + baseline + 6);
  const int left = std::min(box.rect.x, frame.y.cols - w);
  const int top = box.rect.y >= h ? box.rect.y - h : std::min(box.rect.br().y, frame.y.rows - h);
  paint({left, top, w, h}, true);
  cv::putText(frame.y, box.name, {left + 3, top + 3 + text.height}, font, scale,
              cv::Scalar(y[0] > 130 ? 16 : 235), thick);
}

void DrawId(cv::Mat& plane, const Box& box) {
  if (box.id.empty() || box.rect.width < 7 || box.rect.height < 10) return;
  constexpr int font = cv::FONT_HERSHEY_DUPLEX;
  const auto shape = cv::getTextSize(box.id, font, 1.0, 1, nullptr);
  const double scale = std::min({std::clamp(plane.rows / 880.0, 0.6, 1.25),
      (box.rect.width - 6.0) / shape.width, (box.rect.height - 8.0) / shape.height});
  if (scale < 0.2) return;
  const int thick = scale >= 0.85 ? 2 : 1;
  const auto size = cv::getTextSize(box.id, font, scale, thick, nullptr);
  const int start = std::min(box.rect.height/3, box.rect.height - size.height - 4);
  const cv::Point anchor(3, std::max(3, start) + size.height);
  cv::Mat region = plane(box.rect);
  cv::putText(region, box.id, anchor, font, scale, cv::Scalar(16), thick + 2);
  cv::putText(region, box.id, anchor, font, scale, cv::Scalar(235), thick);
}

class TrackIdOverlay {
 public:
  void Configure(const GstVideoInfo& input, const GstVideoInfo& output) {
    info_ = input;
    configured_ = GST_VIDEO_INFO_FORMAT(&input) == GST_VIDEO_FORMAT_NV12 &&
        GST_VIDEO_INFO_FORMAT(&output) == GST_VIDEO_FORMAT_NV12 &&
        input.width > 0 && input.height > 0 &&
        input.width == output.width && input.height == output.height;
  }

  void SetName(const char* name) {
    g_strlcpy(name_, name ? name : "trackid", sizeof(name_));
  }

  CustomStatus Process(GstBuffer* buffer) noexcept {
    try {
      if (!buffer || !configured_) return Failed;
      const gint64 begin = g_get_monotonic_time();
      Collect(buffer);
      if (boxes_.empty()) return Ok;
      Surface frame(buffer, info_);
      for (const auto& box : boxes_) DrawDetection(frame, box);
      for (const auto& box : boxes_) DrawId(frame.y, box);
      frame.Finish();
      const gint64 end = g_get_monotonic_time();
      ++frames_;
      elapsed_ += end - begin;
      maximum_ = std::max(maximum_, end - begin);
      if (end - last_report_ >= 10 * G_TIME_SPAN_SECOND) {
        g_printerr("[TRACK_OVERLAY_NV12] group=%s frames=%u mean_us=%" G_GINT64_FORMAT
                   " max_us=%" G_GINT64_FORMAT " errors=%u\n",
                   name_, frames_, elapsed_ / frames_, maximum_, errors_);
        last_report_ = end;
        elapsed_ = maximum_ = frames_ = 0;
      }
    } catch (const std::exception& e) {
      if (++errors_ == 1 || errors_ % 100 == 0)
        g_printerr("[TRACK_OVERLAY_ERROR] group=%s errors=%u reason=%s\n", name_, errors_, e.what());
    } catch (...) {
      if (++errors_ == 1) g_printerr("[TRACK_OVERLAY_ERROR] group=%s\n", name_);
    }
    // The privacy filter has already run. Never stop decoding for a missing caption.
    return Ok;
  }

 private:
  void Collect(GstBuffer* buffer) {
    using namespace aibox::pipeline;
    boxes_.clear();
    const guint w = info_.width, h = info_.height;
    gpointer state = nullptr;
    while (auto* meta = gst_buffer_iterate_meta_filtered(
               buffer, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
      auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(meta);
      if (!roi->w || !roi->h || roi->x >= w || roi->y >= h) continue;
      const auto* detection = gst_video_region_of_interest_meta_get_param(roi, "ObjectDetection");
      const auto* name = g_quark_to_string(roi->roi_type);
      guint color = 0;
      if (!name || !detection || !gst_structure_get_uint(detection, "color", &color) ||
          !(color & 0xff)) continue;
      Box box{{int(roi->x), int(roi->y), int(std::min(roi->w, w - roi->x)),
               int(std::min(roi->h, h - roi->y))}, color, name, {}};
      if (roi->roi_type == g_quark_from_static_string("human") ||
          roi->roi_type == g_quark_from_static_string("gesture")) {
        const auto* tracking = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
        if (auto id = DisplayPersonId(tracking)) box.id = std::to_string(id);
        else if (auto temporary = DisplayTemporaryId(tracking)) box.id = "T" + std::to_string(temporary);
      }
      boxes_.push_back(std::move(box));
    }
  }

  GstVideoInfo info_{};
  bool configured_ = false;
  char name_[128] = "trackid";
  std::vector<Box> boxes_;
  gint64 last_report_ = 0, elapsed_ = 0, maximum_ = 0;
  guint frames_ = 0, errors_ = 0;
};

}  // namespace

extern "C" {

TrackIdOverlay* custom_create_handle(Callbacks* callbacks, void*) {
  return callbacks ? new (std::nothrow) TrackIdOverlay() : nullptr;
}

void custom_delete_handle(TrackIdOverlay* overlay) { delete overlay; }

void custom_set_custom_params(TrackIdOverlay* overlay, const char* name) {
  if (overlay) overlay->SetName(name);
}

void custom_set_cfg(TrackIdOverlay* overlay, const GstVideoInfo* input, const GstVideoInfo* output) {
  if (overlay) overlay->Configure(*input, *output);
}

void custom_query_possible_srcpad_cfgs(const CapsRange* input, CapsRange* output) {
  *output = *input;
  g_strlcpy(output->formats, "NV12", sizeof(output->formats));
}

void custom_query_possible_sinkpad_cfgs(const CapsRange* output, CapsRange* input) {
  custom_query_possible_srcpad_cfgs(output, input);
}

void custom_query_preferred_src_pad_cfg(TrackIdOverlay*, const CapsRange* input,
                                       const CapsRange* output, CapsChoice* choice) {
  choice->width = std::max(input->min_width, output->min_width);
  choice->height = std::max(input->min_height, output->min_height);
  g_strlcpy(choice->format, "NV12", sizeof(choice->format));
}

void custom_query_buffer_alloc_mode(TrackIdOverlay*, AllocationMode* mode) { *mode = InPlace; }

CustomStatus custom_process_buffer_inplace(TrackIdOverlay* overlay, GstBuffer* buffer) {
  return overlay ? overlay->Process(buffer) : Failed;
}

CustomStatus custom_process_buffer(TrackIdOverlay*, GstBuffer*, GstBuffer*) { return Failed; }
CustomStatus custom_process_buffer_custom(TrackIdOverlay*, GstBuffer*) { return Failed; }

}  // extern "C"
