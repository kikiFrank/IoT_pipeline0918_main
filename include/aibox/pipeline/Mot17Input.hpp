#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace aibox::pipeline {

inline constexpr int kMot17Width = 1088;
inline constexpr int kMot17Height = 608;
inline constexpr int kMot17Channels = 3;
inline constexpr int kMot17TensorBytes =
    kMot17Width * kMot17Height * kMot17Channels * sizeof(std::uint16_t);
inline constexpr int kMot17Padding = 114;
inline constexpr double kMot17InputScale = 0.00007260096026584506;
inline constexpr int kMot17InputOffset = -29172;

using Mot17InputCodes = std::array<std::array<std::uint16_t, 256>, kMot17Channels>;

inline Mot17InputCodes MakeMot17InputCodes() {
  constexpr std::array<double, 3> mean{.485, .456, .406};
  constexpr std::array<double, 3> deviation{.229, .224, .225};
  Mot17InputCodes codes{};
  for (int channel = 0; channel < kMot17Channels; ++channel) {
    for (int pixel = 0; pixel < 256; ++pixel) {
      // The calibration tool stores the normalized input as FP32.
      const float value = (pixel / 255.0 - mean[channel]) / deviation[channel];
      const double code = std::nearbyint(value / kMot17InputScale) - kMot17InputOffset;
      codes[channel][pixel] = static_cast<std::uint16_t>(std::clamp(code, 0.0, 65535.0));
    }
  }
  return codes;
}

// The converter uses full-range 16-bit RGB. Convert its resized RGB bytes
// using the same per-channel arithmetic as the calibration images.
inline bool EncodeMot17Rgb(std::uint16_t* samples, int width, int height,
                          const Mot17InputCodes& codes) {
  if (!samples || width <= 0 || width > kMot17Width || height <= 0 || height > kMot17Height)
    return false;
  const auto r = codes[0][kMot17Padding];
  const auto g = codes[1][kMot17Padding];
  const auto b = codes[2][kMot17Padding];
  for (int y = 0; y < kMot17Height; ++y) {
    auto* pixel = samples + y * kMot17Width * kMot17Channels;
    const int active = y < height ? width : 0;
    for (int x = 0; x < active; ++x, pixel += kMot17Channels) {
      pixel[0] = codes[0][(pixel[0] + 128U) / 257U];
      pixel[1] = codes[1][(pixel[1] + 128U) / 257U];
      pixel[2] = codes[2][(pixel[2] + 128U) / 257U];
    }
    for (int x = active; x < kMot17Width; ++x, pixel += kMot17Channels) {
      pixel[0] = r;
      pixel[1] = g;
      pixel[2] = b;
    }
  }
  return true;
}

}  // namespace aibox::pipeline
