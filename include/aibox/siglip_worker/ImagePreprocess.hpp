#pragma once
#include <cstddef>
#include <cstdint>
#include <gst/gst.h>
#include <memory>
#include <string>
#include <vector>

namespace aibox::siglip {
inline constexpr int kImageSide = 224;
inline constexpr int kRgbRowBytes = kImageSide * 3;
// Adreno needs an aligned RGB surface, including full pixels in the padding.
inline constexpr int kRgbStride = ((kImageSide + 63) / 64) * 64 * 3;
struct BufferUnref {
  void operator()(GstBuffer* buffer) const { gst_buffer_unref(buffer); }
};
using OwnedBuffer = std::unique_ptr<GstBuffer, BufferUnref>;
struct PreparedImage {
  OwnedBuffer rgb;
  std::string source_sha256;
  std::string inference_sha256;
  int source_width = 0, source_height = 0;
};
PreparedImage PrepareImage(const std::vector<std::uint8_t>& jpeg);
OwnedBuffer PrepareRgbImage(const std::uint8_t* rgb, int width, int height,
                            std::size_t stride, std::string* pixel_sha256 = nullptr);
}  // namespace aibox::siglip
