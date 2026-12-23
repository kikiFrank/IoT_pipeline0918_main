#include "aibox/pipeline/Mot17Input.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

using namespace aibox::pipeline;

int main(int argc, char** argv) {
  const auto codes = MakeMot17InputCodes();
  constexpr auto count = kMot17TensorBytes / sizeof(std::uint16_t);
  std::vector<std::uint16_t> tensor(count, 255 * 257);
  if (argc == 5) {
    std::ifstream input(argv[1], std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(tensor.data()), kMot17TensorBytes) ||
        input.peek() != std::char_traits<char>::eof() ||
        !EncodeMot17Rgb(tensor.data(), std::atoi(argv[2]), std::atoi(argv[3]), codes))
      return 1;
    std::ofstream output(argv[4], std::ios::binary);
    return !output.write(reinterpret_cast<const char*>(tensor.data()), kMot17TensorBytes);
  }
  if (argc != 1) return 1;
  tensor[0] = 50 * 257;
  tensor[1] = 80 * 257;
  tensor[2] = 170 * 257;
  if (!EncodeMot17Rgb(tensor.data(), 1080, 607, codes)) return 1;
  const auto sample = [&](int x, int y, int c) {
    return tensor[(y * kMot17Width + x) * kMot17Channels + c];
  };
  for (int c = 0; c < kMot17Channels; ++c) {
    const int color[] = {50, 80, 170};
    if (sample(0, 0, c) != codes[c][color[c]] || sample(1079, 606, c) != codes[c][255] ||
        sample(1080, 0, c) != codes[c][114] || sample(0, 607, c) != codes[c][114])
      return 1;
  }
  if (EncodeMot17Rgb(tensor.data(), 1089, 608, codes)) return 1;
  std::cout << "MOT17 RGB order and right/bottom padding OK\n";
}
