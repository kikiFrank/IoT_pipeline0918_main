#include "aibox/pipeline/YoloxInput.hpp"

#include <cstdlib>
#include <iostream>

int main() {
  using namespace aibox::pipeline;
  YoloxCodes codes{};
  for (unsigned i = 0; i < codes.size(); ++i) codes[i] = i * 257;
  const auto expanded = ExpandYoloxRange(codes);
  if (expanded[16] != 0 || expanded[235] != 65535 || codes[114] != 29298) return 1;

  // Matched colour bars from 1920x1080 NV12 bt709, sampled on the 165 board.
  const int regular[][3] = {{16,16,16}, {235,235,235}, {220,0,17}, {30,255,20},
                            {18,1,231}, {62,137,168}, {125,125,125}};
  const int gles_bgr[][3] = {{0,0,0}, {255,255,255}, {2,0,233}, {9,255,20},
                             {244,0,3}, {175,140,55}, {127,127,127}};
  for (int i = 0; i < 7; ++i) {
    std::uint16_t row[] = {codes[114], codes[regular[i][0]], codes[regular[i][1]],
                           codes[regular[i][2]], codes[114]};
    EncodeYoloxRow(row + 1, row + 4, expanded, true);
    if (row[0] != codes[114] || row[4] != codes[114]) return 2;
    for (int c = 0; c < 3; ++c) {
      if (std::abs(row[1+c] / 257 - gles_bgr[i][c]) > 6) {
        std::cerr << "colour mismatch for patch " << i << ", channel " << c << '\n';
        return 3;
      }
    }
  }
  std::uint16_t rgb[] = {0, 2571, 65535, 256, 0, 65534};
  EncodeYoloxRow(rgb, rgb + 6, codes, true);
  const std::uint16_t expected[] = {65535, 2570, 0, 65535, 0, 257};
  if (!std::equal(rgb, rgb + 6, expected)) return 4;
  EncodeYoloxRow(rgb, rgb + 6, codes, false);
  return std::equal(rgb, rgb + 6, expected) ? 0 : 5;
}
