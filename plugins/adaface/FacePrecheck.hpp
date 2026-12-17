#pragma once

#include "../qtifaceinfer/face_preprocess/inverse_affine.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace aibox::adaface {

// Validate the source rectangle only. Quality is estimated by eDifFIQA-T.
inline bool ValidFaceBox(float x1, float y1, float x2, float y2,
                         uint32_t width, uint32_t height) {
    return width >= 2 && height >= 2 &&
           std::isfinite(x1) && std::isfinite(y1) && std::isfinite(x2) && std::isfinite(y2) &&
           x1 < x2 && y1 < y2 && x1 < width && y1 < height && x2 > 0 && y2 > 0;
}

inline bool MeetsFaceCropHeight(double y1, double y2, double min_height) {
    return std::isfinite(y1) && std::isfinite(y2) && y2 > y1 && y2 - y1 >= min_height;
}

// EutHRIFaces geometry applied to the original-frame landmarks.
inline double GeometryFaceScore(double width, double confidence, const float (&points)[5][2],
                                double min_confidence = .50, double side = .10, double front = .18) {
    if (!std::isfinite(width) || width <= 0 || !std::isfinite(confidence) ||
        confidence < min_confidence || !(front > side))
        return 0;
    for (const auto& point : points)
        if (!std::isfinite(point[0]) || !std::isfinite(point[1])) return 0;
    const double ratio = std::abs(double(points[1][0]) - points[0][0]) / width;
    if (ratio <= side) return 0;
    if (ratio >= front) return 1;
    return (ratio - side) / (front - side);
}

// UniFace 112x112 similarity alignment. The sampling kernel needs the inverse
// of the least-squares source-to-template transform, including its rotation.
using InverseAffine = std::array<float, 6>;
inline std::optional<InverseAffine> AlignmentFromLandmarks(const float (&points)[5][2]) {
    const auto& target = face_infer::kArcfaceRefLandmarks;
    double sx = 0, sy = 0, tx = 0, ty = 0;
    for (int i = 0; i < 5; ++i) {
        if (!std::isfinite(points[i][0]) || !std::isfinite(points[i][1])) return {};
        sx += points[i][0];
        sy += points[i][1];
        tx += target[i][0];
        ty += target[i][1];
    }
    sx /= 5;
    sy /= 5;
    tx /= 5;
    ty /= 5;
    double dot = 0, cross = 0, variance = 0;
    for (int i = 0; i < 5; ++i) {
        const double x = points[i][0] - sx, y = points[i][1] - sy;
        const double u = target[i][0] - tx, v = target[i][1] - ty;
        dot += x*u + y*v;
        cross += x*v - y*u;
        variance += x*x + y*y;
    }
    const double magnitude = dot*dot + cross*cross;
    if (!(variance > 0) || !(magnitude > 0)) return {};
    const double a = dot * variance / magnitude;
    const double b = cross * variance / magnitude;
    const InverseAffine matrix{
        static_cast<float>(a), static_cast<float>(b), static_cast<float>(sx - a*tx - b*ty),
        static_cast<float>(-b), static_cast<float>(a), static_cast<float>(sy + b*tx - a*ty)};
    for (float value : matrix)
        if (!std::isfinite(value)) return {};
    return matrix;
}

// Invert the BGR U16 quantization (pixel / 127.5 - 1, offset -32768).
inline constexpr uint8_t BgrPixel(uint16_t code) {
    return static_cast<uint8_t>((static_cast<unsigned>(code) + 128u) / 257u);
}

}  // namespace aibox::adaface
