#include "FaceTypes.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace face_infer;
    const auto wide = MakeScrfdLetterbox(1920, 1080, true);
    const auto tall = MakeScrfdLetterbox(1024, 1392, true);
    const auto legacy = MakeScrfdLetterbox(1920, 1080, false);
    if (wide.width != 640 || wide.height != 360 || wide.top != 140 || wide.left != 0 ||
        tall.width != 470 || tall.height != 640 || tall.left != 85 || tall.top != 0 ||
        legacy.top != 0 || legacy.left != 0) {
        std::cerr << "Unexpected letterbox geometry\n";
        return 1;
    }

    std::array<std::vector<float>, 9> storage;
    std::array<const float*, 9> outputs{};
    for (int stride = 0; stride < 3; ++stride) {
        for (int column = 0; column < 3; ++column) {
            constexpr int channels[] = {1, 4, 10};
            const int index = stride * 3 + column;
            storage[index].resize(ScrfdTensorMap::anchor_count[stride] * channels[column]);
            outputs[index] = storage[index].data();
        }
    }

    const int anchor = (20 * 80 + 10) * 2;
    storage[0][anchor] = 0.31f;
    for (int i = 0; i < 4; ++i) storage[1][anchor * 4 + i] = 1.0f;
    storage[0][0] = 0.9f; // Higher score, but its zero-area box is entirely in the padding.
    FaceDetection det{};
    const int found = ScrfdDecode(outputs.data(), wide, 1920, 1080, 0.30f, 0.40f, &det, 1);
    if (found != 1 || std::fabs(det.x1 - 216.0f) > 0.001f ||
        std::fabs(det.y1 - 36.0f) > 0.001f ||
        std::fabs(det.landmarks[0][1] - 60.0f) > 0.001f) {
        std::cerr << "Centered boxes and landmarks must use the same inverse mapping\n";
        return 1;
    }
    return 0;
}
