#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace aibox::pipeline {

using YoloxCodes = std::array<std::uint16_t, 256>;

// FastCV leaves studio-range black and white at 16 and 235. Apply the
// expansion before quantization, only to image pixels (never letterbox).
inline YoloxCodes ExpandYoloxRange(const YoloxCodes& codes) {
  YoloxCodes expanded{};
  for (int v = 0; v < 256; ++v)
    expanded[v] = codes[std::clamp(((v - 16) * 255 + 109) / 219, 0, 255)];
  return expanded;
}

// The writable interval always contains complete, interleaved U16 triplets.
inline void EncodeYoloxRow(std::uint16_t* first, std::uint16_t* last,
                           const YoloxCodes& codes, bool rgb) {
  const auto encode = [&codes](unsigned v) { return codes[(v + 128U) / 257U]; };
  if (rgb) {
    for (; first != last; first += 3) {
      const auto red = encode(first[0]);
      first[0] = encode(first[2]);
      first[1] = encode(first[1]);
      first[2] = red;
    }
  } else {
    for (; first != last; ++first) *first = encode(*first);
  }
}

}  // namespace aibox::pipeline
