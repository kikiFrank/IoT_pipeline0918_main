#pragma once

#include "face_async_types.hpp"
#include "aibox/face/PrivacyMask.hpp"
#include <algorithm>
#include <cmath>

namespace face_async {

// ResultStore::latest has already enforced the per-camera epoch and sample
// TTL. A person/gesture crop is never a mask, even on a detection miss.
inline std::vector<aibox::face::privacy::Rect>
MeasuredMasks(const FaceResultEntry* result, std::uint64_t frame,
              std::uint32_t width, std::uint32_t height) {
  std::vector<aibox::face::privacy::Rect> out;
  if (!result || !result->current() || result->status != ResultStatus::VALID_FACES ||
      result->width != width || result->height != height || result->det_frame_id > frame)
    return out;
  out.reserve(result->faces.size());
  for (const auto& b : result->faces) {
    if (!std::isfinite(b.x1) || !std::isfinite(b.x2) ||
        !std::isfinite(b.y1) || !std::isfinite(b.y2)) continue;
    const float x1 = std::max(0.f, b.x1), y1 = std::max(0.f, b.y1);
    const float x2 = std::min(float(width), b.x2), y2 = std::min(float(height), b.y2);
    if (x2 > x1 && y2 > y1) out.push_back({x1, y1, x2, y2});
  }
  return out;
}

}  // namespace face_async
