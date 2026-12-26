#pragma once

#include "../adaface/PersonRoi.hpp"
#include "async/face_async_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace face_infer::atlas {

using Crop = aibox::adaface::PersonRoi;

// Disjoint work rectangles partition the entire tensor, including padding.
// The letterbox coordinates are absolute in the atlas, not tile-relative.
struct Tile {
    Crop source;
    int x, y, width, height;
    ScrfdLetterbox content;
};

inline Crop Union(const Crop& a, const Crop& b) {
    const auto x = std::min(a.x, b.x), y = std::min(a.y, b.y);
    return {x, y, std::max(a.x + a.width, b.x + b.width) - x,
                  std::max(a.y + a.height, b.y + b.height) - y, 0};
}

inline bool Overlapping(const Crop& a, const Crop& b) {
    const auto x = std::max(a.x, b.x), y = std::max(a.y, b.y);
    const auto r = std::min(a.x + a.width, b.x + b.width);
    const auto d = std::min(a.y + a.height, b.y + b.height);
    if (x >= r || y >= d) return false;
    const auto area = [](const Crop& c) { return double(c.width) * c.height; };
    return double(r - x) * (d - y) >= .75 * std::min(area(a), area(b));
}

inline Tile Fit(const Crop& roi, int x, int y, int w, int h) {
    // Small black gutters separate adjoining persons, not part of the image.
    const int inner_w = w - (w < kScrfdInputSize ? 8 : 0);
    const int inner_h = h - (h < kScrfdInputSize ? 8 : 0);
    const int rw = std::max(1, std::min(inner_w, int(int64_t(inner_h) * roi.width / roi.height)));
    const int rh = std::max(1, std::min(inner_h, int(int64_t(inner_w) * roi.height / roi.width)));
    return {roi, x, y, w, h,
            {rw, rh, x + (w - rw) / 2, y + (h - rh) / 2,
             float(roi.width) / rw, float(roi.height) / rh, true}};
}

inline std::vector<Tile> Plan(const std::vector<face_async::PersonBox>& people,
                              uint32_t width, uint32_t height) {
    std::vector<Crop> crops;
    if ((width | height) & 1u) return {};
    // Once individual cells would fall below 64 pixels, group people by
    // taking their spatial envelope. Never drop the tail of a candidate list.
    constexpr int kMaxAxis = kScrfdInputSize / 64;
    constexpr int kMaxCells = kMaxAxis * kMaxAxis;
    Crop envelope{};
    for (const auto& p : people) {
        if (!p.w || !p.h || p.x >= width || p.y >= height) continue;
        const uint32_t w = std::min(p.w, width - p.x);
        const uint32_t h = std::min(p.h, height - p.y);
        const auto x = (p.x - std::min(p.x, w / 8)) & ~1u;
        static const bool high = [] {
            const char* v = std::getenv("AIBOX_FACE_ATLAS_HIGH");
            return v && std::strcmp(v,"1")==0;
        }();
        const auto y = (p.y - std::min(p.y, high ? h / 3 : h / 8)) & ~1u;
        const auto r = std::min<uint64_t>(width, uint64_t(p.x) + w + w / 8 + 1) & ~1u;
        const auto d = (p.y + h + 1) & ~1u;
        Crop roi{x, y, uint32_t(r) - x, d - y, p.track_id};
        envelope = envelope.width ? Union(envelope, roi) : roi;
        if (crops.size() > kMaxCells) continue;
        auto match = std::find_if(crops.begin(), crops.end(),
                                  [&](const Crop& a) { return Overlapping(roi, a); });
        if (match == crops.end()) crops.push_back(roi);
        else *match = Union(*match, roi);
    }
    if (!envelope.width) return {};
    if (crops.size() == 1 || crops.size() > kMaxCells)
        return {Fit(envelope, 0, 0, kScrfdInputSize, kScrfdInputSize)};

    // Keep the ordering stable when detector scores fluctuate. For an
    // incomplete last row give its cells the entire remaining width.
    std::sort(crops.begin(), crops.end(), [](const Crop& a, const Crop& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    const int n = int(crops.size());
    auto edge = [](int i, int count) { return (kScrfdInputSize / 16 * i / count) * 16; };
    std::vector<Tile> trial, best;
    trial.reserve(n);
    float best_cost = 0;
    for (int rows = 1; rows <= std::min(n, kMaxAxis); ++rows) {
        if ((n + rows - 1) / rows > kMaxAxis) continue;
        float worst = 0, sum = 0;
        trial.clear();
        for (int row = 0; row < rows; ++row) {
            const int cols = n / rows + (row < n % rows);
            const int y = edge(row, rows), h = edge(row + 1, rows) - y;
            for (int col = 0; col < cols; ++col) {
                const int x = edge(col, cols);
                const Tile t = Fit(crops[trial.size()], x, y, edge(col + 1, cols) - x, h);
                const float cost = std::max(t.content.inverse_x, t.content.inverse_y);
                worst = std::max(worst, cost);
                sum += cost;
                trial.push_back(t);
            }
        }
        const float cost = worst + sum / n;
        if (best.empty() || cost < best_cost) {
            best_cost = cost;
            best = trial;
        }
    }
    // A near-camera person may fill the sensor. Never shrink that person's
    // face substantially below full-frame resolution just to fit a grid.
    const float baseline = float(std::max(width, height)) / kScrfdInputSize;
    for (const auto& t : best) {
        if (std::max(t.content.inverse_x, t.content.inverse_y) > baseline * 1.05f)
            return {Fit(envelope, 0, 0, kScrfdInputSize, kScrfdInputSize)};
    }
    return best;
}

inline bool Restore(const std::vector<Tile>& tiles, FaceDetection& d) {
    const float cx = (d.x1 + d.x2) / 2, cy = (d.y1 + d.y2) / 2;
    if (!std::isfinite(d.score) || !(d.x2 > d.x1 && d.y2 > d.y1)) return false;
    for (const auto& t : tiles) {
        const auto& c = t.content;
        if (!(cx >= c.left && cx < c.left + c.width && cy >= c.top && cy < c.top + c.height))
            continue;
        // Reject detections spanning a seam. Slight spill into black padding
        // is normal for real faces near the crop edge; clip it to the view.
        if (d.x1 < t.x || d.y1 < t.y || d.x2 > t.x + t.width || d.y2 > t.y + t.height)
            return false;
        auto rx = [&](float x) { return std::clamp((x - c.left) * c.inverse_x, 0.f, float(t.source.width)); };
        auto ry = [&](float y) { return std::clamp((y - c.top) * c.inverse_y, 0.f, float(t.source.height)); };
        d.x1 = rx(d.x1);
        d.x2 = rx(d.x2);
        d.y1 = ry(d.y1);
        d.y2 = ry(d.y2);
        for (auto& point : d.landmarks) {
            if (!std::isfinite(point[0]) || !std::isfinite(point[1])) return false;
            point[0] = rx(point[0]);
            point[1] = ry(point[1]);
        }
        t.source.Restore(d);
        return true;
    }
    return false;
}

// ScrfdDecode returns descending scores. Overlapping source views may
// re-detect a face at unrelated positions on the tensor.
inline std::vector<FaceDetection> RestoreAll(const std::vector<Tile>& tiles,
                                             FaceDetection* detections, int count, float threshold) {
    std::vector<FaceDetection> result;
    for (int i = 0; i < count; ++i) {
        auto& d = detections[i];
        if (!Restore(tiles, d)) continue;
        const auto duplicate = [&](const FaceDetection& b) {
            const float w = std::max(0.f, std::min(b.x2, d.x2) - std::max(b.x1, d.x1));
            const float h = std::max(0.f, std::min(b.y2, d.y2) - std::max(b.y1, d.y1));
            const float total = (d.x2 - d.x1) * (d.y2 - d.y1) + (b.x2 - b.x1) * (b.y2 - b.y1);
            return w * h > threshold * (total - w * h);
        };
        if (std::none_of(result.begin(), result.end(), duplicate)) result.push_back(d);
    }
    return result;
}

}  // namespace face_infer::atlas
