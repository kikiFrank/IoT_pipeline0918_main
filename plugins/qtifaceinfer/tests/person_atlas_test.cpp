// g++ -std=c++17 -Wall -Wextra tests/person_atlas_test.cpp -o person_atlas_test
#include "../PersonAtlas.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <limits>

using namespace face_infer;
using face_async::PersonBox;

namespace {
constexpr FramePlaneInfo frame{-1, 2048 * 1632, 0, 2048 * 1088, 2048, 2048, 1920, 1080};

void CheckGrid(const std::vector<PersonBox>& boxes, size_t expected) {
    const auto tiles = atlas::Plan(boxes, frame.width, frame.height);
    assert(tiles.size() == expected);
    std::array<int, 40 * 40> occupancy{};
    for (const auto& t : tiles) {
        assert(!(t.x % 16 || t.y % 16 || t.width % 16 || t.height % 16));
        assert(t.x >= 0 && t.y >= 0 && t.width >= 64 && t.height >= 64);
        assert(t.x + t.width <= 640 && t.y + t.height <= 640);
        for (int y = t.y; y < t.y + t.height; y += 16)
            for (int x = t.x; x < t.x + t.width; x += 16)
                ++occupancy[(y/16) * 40 + x/16];
        const auto& roi = t.source;
        const auto view = roi.View(frame);
        assert(view && view->y_stride == frame.y_stride && view->uv_stride == frame.uv_stride);
        assert(view->y_offset == frame.y_offset + roi.y * frame.y_stride + roi.x);
        assert(view->uv_offset == frame.uv_offset + (roi.y/2) * frame.uv_stride + roi.x);
        const auto& c = t.content;
        assert(c.left >= t.x && c.left + c.width <= t.x + t.width);
        assert(c.top >= t.y && c.top + c.height <= t.y + t.height);
        FaceDetection face{};
        face.x1 = float(c.left);
        face.y1 = float(c.top);
        face.x2 = float(c.left + c.width);
        face.y2 = float(c.top + c.height);
        for (auto& p : face.landmarks) {
            p[0] = c.left + c.width * .25f;
            p[1] = c.top + c.height * .75f;
        }
        assert(atlas::Restore(tiles, face));
        assert(face.x1 == roi.x && face.y1 == roi.y);
        assert(std::abs(face.x2 - roi.x - roi.width) < .001f);
        assert(std::abs(face.y2 - roi.y - roi.height) < .001f);
        for (auto& p : face.landmarks) {
            assert(std::abs(p[0] - roi.x - roi.width * .25f) < .001f);
            assert(std::abs(p[1] - roi.y - roi.height * .75f) < .001f);
        }
    }
    for (auto n : occupancy) assert(n == 1);
    // Every valid person, including those beyond the tile budget, is covered.
    for (const auto& b : boxes) {
        assert(std::any_of(tiles.begin(), tiles.end(), [&](const atlas::Tile& t) {
            const auto& r = t.source;
            return r.x <= b.x && r.y <= b.y &&
                   r.x + r.width >= b.x + std::min(b.w, frame.width - b.x) &&
                   r.y + r.height >= b.y + std::min(b.h, frame.height - b.y);
        }));
    }
}
}

int main() {
    assert(atlas::Plan({}, 1920, 1080).empty());
    assert(atlas::Plan({{1970, 90, 50, 50, 1}, {0, 0, 0, 0, 0}}, 1920, 1080).empty());
    std::vector<PersonBox> people;
    for (unsigned n = 0; n < 101; ++n) {
        people.push_back({10 + (n % 15) * 117, 21 + (n / 15) * 138, 47, 89, n});
        CheckGrid(people, n == 100 ? 1 : n + 1);
    }
    CheckGrid({{1919, 1079, UINT32_MAX, UINT32_MAX, 0}}, 1);
    CheckGrid({{51, 71, 89, 220, 1}, {55, 75, 89, 220, 2}}, 1);
    CheckGrid({{0, 0, 1910, 988, 1}, {1898, 950, 20, 130, 2}}, 1);

    const auto grid = atlas::Plan({{200, 300, 100, 400, 1}, {500, 300, 100, 400, 2}}, 1920, 1080);
    assert(grid.size() == 2 && grid[0].width == 320);
    FaceDetection pad{0, 0, 24, 50, .6f, {}};
    assert(!atlas::Restore(grid, pad));
    FaceDetection seam{95, 20, 325, 310, .8f, {}};
    assert(!atlas::Restore(grid, seam));
    FaceDetection bad{100, 20, 200, 310, std::numeric_limits<float>::quiet_NaN(), {}};
    assert(!atlas::Restore(grid, bad));

    atlas::Crop duplicate{200, 100, 200, 400, 0};
    std::vector<atlas::Tile> overlap = {atlas::Fit(duplicate, 0, 0, 320, 640),
                                        atlas::Fit(duplicate, 320, 0, 320, 640)};
    FaceDetection detections[] = {{120, 60, 200, 120, .9f, {}},
                                  {440, 60, 520, 120, .8f, {}},
                                  {440, 260, 520, 320, .7f, {}}};
    const auto result = atlas::RestoreAll(overlap, detections, 3, .4f);
    assert(result.size() == 2 && result.front().score == .9f && result.back().score == .7f);
    std::puts("PASS: atlas N=1..101, coverage, stride, padding, seam, inverse mapping, original-frame NMS");
}
