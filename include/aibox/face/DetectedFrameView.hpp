#pragma once

#include <cstdint>

#include "aibox/face/face_mask_policy.hpp"

namespace aibox::face {

// qtifaceinfer's detected-frame signal. Pointers are valid only during the
// synchronous callback on the inference thread.
struct DetectedFrameView {
  const char* camera_id;
  std::uint64_t frame_id;
  std::int64_t captured_unix_us;
  std::uint32_t width, height;
  const std::uint8_t* y;
  const std::uint8_t* uv;
  std::uint32_t y_stride, uv_stride;
  const RawBox* boxes;
  std::uint32_t count;
};

}  // namespace aibox::face
