#include "aibox/reid/BodyQuality.hpp"

#include <cmath>
#include <cstdlib>
#include <vector>

int main() {
    const auto q = aibox::reid::EvaluateBodyQuality(90, 200, .8, .2, 60.);
    if (std::abs(q.body - .792) > 1e-8) return EXIT_FAILURE;
    std::vector<uint8_t> pixels(16*128*3, 127);
    if (aibox::reid::BodySharpness(pixels, 16, 128) > 1e-8) return EXIT_FAILURE;
    for (unsigned y = 0; y < 128; ++y)
        for (unsigned x = 0; x < 16; ++x)
            for (unsigned c = 0; c < 3; ++c) pixels[(y*16+x)*3+c] = x%2 ? 255 : 0;
    return aibox::reid::BodySharpness(pixels, 16, 128) > 100. ? EXIT_SUCCESS : EXIT_FAILURE;
}
