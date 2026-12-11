#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace aibox::adaface {

struct FacePrecheck {
    bool usable = false;
    float side = 0;
    float fit_error = 0;
    float coverage = 0;
    std::array<float, 6> inverse{};

    bool CanSample(float x, float y, uint32_t width, uint32_t height) const {
        const float sx = inverse[0] * x + inverse[1] * y + inverse[2];
        const float sy = inverse[3] * x + inverse[4] * y + inverse[5];
        return sx >= 0 && sy >= 0 && sx < static_cast<float>(width) - 1 &&
               sy < static_cast<float>(height) - 1;
    }
};

// The CPU fit measures quality. The production tensor still uses the OpenCL fit
// and sampling in adaface_preprocess.cl.
inline FacePrecheck CheckFace(float x1, float y1, float x2, float y2,
                              const float (&points)[5][2], uint32_t width, uint32_t height) {
    FacePrecheck quality;
    if (width < 2 || height < 2 || !std::isfinite(x1) || !std::isfinite(y1) ||
        !std::isfinite(x2) || !std::isfinite(y2) || x2 <= x1 || y2 - y1 < 40.0f) return quality;
    for (const auto& point : points)
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || point[0] < 0 || point[1] < 0 ||
            point[0] >= width || point[1] >= height) return quality;

    const float ex = points[1][0] - points[0][0];
    const float ey = points[1][1] - points[0][1];
    const float eye_squared = ex * ex + ey * ey;
    if (eye_squared < 100.0f) return quality;
    quality.side = std::abs((points[2][0] - (points[0][0] + points[1][0]) * 0.5f) * ex +
                            (points[2][1] - (points[0][1] + points[1][1]) * 0.5f) * ey) / eye_squared;

    constexpr float target[5][2]{{38.2946f, 59.6963f}, {73.5318f, 59.5014f},
                                 {56.0252f, 79.7366f}, {41.5493f, 100.3655f},
                                 {70.7299f, 100.2041f}};
    float sx = 0, sy = 0, tx = 0, ty = 0;
    for (int i = 0; i < 5; ++i) {
        sx += points[i][0] * 0.2f;
        sy += points[i][1] * 0.2f;
        tx += target[i][0] * 0.2f;
        ty += target[i][1] * 0.2f;
    }
    float a = 0, b = 0, d = 0;
    for (int i = 0; i < 5; ++i) {
        const float x = points[i][0] - sx, y = points[i][1] - sy;
        const float u = target[i][0] - tx, v = target[i][1] - ty;
        a += x*u + y*v;
        b += y*u - x*v;
        d += x*x + y*y;
    }
    a /= d;
    b /= d;
    const float det = a*a + b*b;
    if (!std::isfinite(det) || det <= 1e-12f) return quality;
    const float ia = a/det, ib = b/det;
    quality.inverse = {ia, ib, sx-ia*tx-ib*ty, -ib, ia, sy+ib*tx-ia*ty};
    float error = 0;
    for (int i = 0; i < 5; ++i) {
        const float x = points[i][0] - sx, y = points[i][1] - sy;
        const float dx = a*x+b*y+tx-target[i][0], dy = -b*x+a*y+ty-target[i][1];
        error += dx*dx+dy*dy;
    }
    quality.fit_error = std::sqrt(error * 0.2f) / 35.24f;
    unsigned visible = 0;
    for (int y = 50; y < 104; y += 4)
        for (int x = 30; x < 84; x += 4)
            visible += quality.CanSample(x, y, width, height);
    quality.coverage = static_cast<float>(visible) / 196.0f;
    quality.usable = std::isfinite(quality.fit_error) && visible != 0;
    return quality;
}

}  // namespace aibox::adaface
