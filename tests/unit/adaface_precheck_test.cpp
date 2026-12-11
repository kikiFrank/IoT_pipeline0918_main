#include "FacePrecheck.hpp"

#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using aibox::adaface::CheckFace;
    const float front[5][2]{{80, 75}, {112, 75}, {96, 93}, {84, 112}, {108, 112}};
    const auto good = CheckFace(60, 55, 132, 130, front, 1920, 1080);
    assert(good.usable);
    assert(good.side < 0.01f);
    assert(good.fit_error < 0.15f && good.coverage > 0.95f);

    const float profile[5][2]{{80, 75}, {105, 75}, {102, 93}, {84, 112}, {108, 112}};
    const auto side = CheckFace(60, 55, 132, 130, profile, 1920, 1080);
    assert(side.usable && side.side > 0.30f);

    const float clipped[5][2]{{1, 75}, {33, 75}, {17, 93}, {5, 112}, {29, 112}};
    assert(CheckFace(0, 55, 60, 130, clipped, 1920, 1080).coverage < 1.0f);
    assert(!CheckFace(60, 55, 132, 80, front, 1920, 1080).usable);

    const float eyes_too_close[5][2]{{80, 75}, {82, 75}, {96, 93}, {84, 112}, {108, 112}};
    assert(!CheckFace(60, 55, 132, 130, eyes_too_close, 1920, 1080).usable);
    const float broken[5][2]{{80, 75}, {112, 75}, {NAN, 93}, {84, 112}, {108, 112}};
    assert(!CheckFace(60, 55, 132, 130, broken, 1920, 1080).usable);
    assert(!CheckFace(60, 55, std::numeric_limits<float>::infinity(), 130, front, 1920, 1080).usable);
}
