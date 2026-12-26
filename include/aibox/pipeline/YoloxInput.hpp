#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

namespace aibox::pipeline {

using YoloxCodes = std::array<std::uint16_t, 256>;

// Both PPE generations use the same decoder. Only the MOT17-derived PPE
// model consumes RGB bytes and performs ImageNet normalization in the graph.
enum class YoloxPixelPath { TopLeftBgr, HeadCentreBgr, CentreRgb, Invalid };

inline YoloxPixelPath SelectYoloxPixelPath(std::string_view module,
                                         std::string_view model,
                                         std::string_view preprocess) {
  const bool rgb_model = model == "tracker_ppe_mot17_w8a16";
  const bool rgb_input = preprocess == "tracker_ppe_rgb_centre";
  if (rgb_model || rgb_input) {
    return rgb_model && rgb_input && module == "yolox-ppe-gesture1121"
        ? YoloxPixelPath::CentreRgb : YoloxPixelPath::Invalid;
  }
  return module == "yolox-ppe-head1210" ? YoloxPixelPath::HeadCentreBgr
                                      : YoloxPixelPath::TopLeftBgr;
}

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
