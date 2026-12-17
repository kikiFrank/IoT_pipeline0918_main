#include "FacePrecheck.hpp"
#include "PersonRoi.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using namespace aibox::adaface;
    constexpr float upright[5][2]{{38.2946f, 51.6963f}, {73.5318f, 51.5014f},
                                  {56.0252f, 71.7366f}, {41.5493f, 92.3655f},
                                  {70.7299f, 92.2041f}};
    assert(!MeetsFaceCropHeight(10, 49, 40));
    assert(MeetsFaceCropHeight(10, 50, 40));
    assert(MeetsFaceCropHeight(10, 51, 40));
    float geometry[5][2]{};
    for (int i = 0; i < 5; ++i) {
        geometry[i][0] = upright[i][0];
        geometry[i][1] = upright[i][1];
    }
    geometry[0][0] = 0;
    geometry[1][0] = 10;
    assert(GeometryFaceScore(100, .5, geometry) == 0);
    geometry[1][0] = 14;
    assert(std::abs(GeometryFaceScore(100, .5, geometry) - .5) < 1e-9);
    geometry[1][0] = 18;
    assert(GeometryFaceScore(100, .5, geometry) == 1);
    assert(GeometryFaceScore(100, .49, geometry) == 0);
    geometry[1][1] += 17;
    assert(GeometryFaceScore(100, .5, geometry) == 1);
    geometry[1][1] = NAN;
    assert(GeometryFaceScore(100, .5, geometry) == 0);
    const auto identity = AlignmentFromLandmarks(upright);
    assert(identity);
    const float expected[]{1, 0, 0, 0, 1, 0};
    for (int i = 0; i != 6; ++i)
        assert(std::abs((*identity)[i] - expected[i]) < 0.0001f);

    // A tilted face, including a small crop with less than 10 px between eyes.
    for (const float scale : {0.2f, 1.5f}) {
        float tilted[5][2];
        for (int i = 0; i != 5; ++i) {
            const float x = upright[i][0], y = upright[i][1];
            tilted[i][0] = 60 + scale * (0.8f*x - 0.6f*y);
            tilted[i][1] = 30 + scale * (0.6f*x + 0.8f*y);
        }
        const auto inverse = AlignmentFromLandmarks(tilted);
        assert(inverse);
        for (int i = 0; i != 5; ++i) {
            const auto& m = *inverse;
            const float x = upright[i][0], y = upright[i][1];
            assert(std::abs(m[0]*x + m[1]*y + m[2] - tilted[i][0]) < 0.001f);
            assert(std::abs(m[3]*x + m[4]*y + m[5] - tilted[i][1]) < 0.001f);
        }
    }
    float degenerate[5][2]{};
    assert(!AlignmentFromLandmarks(degenerate));
    degenerate[1][1] = std::numeric_limits<float>::quiet_NaN();
    assert(!AlignmentFromLandmarks(degenerate));
    assert(ValidFaceBox(0, 0, 15, 24, 1920, 1080));
    assert(!ValidFaceBox(10, 0, 10, 24, 1920, 1080));
    assert(!ValidFaceBox(-10, -10, -1, 0, 1920, 1080));
    assert(!ValidFaceBox(10, 0, INFINITY, 42, 1920, 1080));
    // NV12 with separate luma/chroma strides and non-zero slot offsets.
    const face_infer::FramePlaneInfo frame{-1, 3000000, 128, 2000000, 2048, 1920, 1920, 960};
    const PersonRoi roi{160, 100, 320, 480, 37};
    const auto plane = roi.View(frame);
    assert(plane && plane->width == 320 && plane->height == 480);
    assert(plane->y_offset == 128 + 100*2048 + 160);
    assert(plane->uv_offset == 2000000 + 50*1920 + 160);
    assert(plane->y_stride == frame.y_stride && plane->uv_stride == frame.uv_stride);
    auto invalid_roi = roi;
    invalid_roi.x = 3;
    assert(!invalid_roi.View(frame));
    invalid_roi.x = 1800;
    assert(!invalid_roi.View(frame));
    auto truncated = frame;
    truncated.frame_len = 2100000;
    assert(!roi.View(truncated));
    face_infer::FaceDetection detection{10, 20, 110, 140, 0.8f, {{55, 65}, {}, {}, {}, {82, 109}}};
    roi.Restore(detection);
    assert(detection.x1 == 170 && detection.y1 == 120 && detection.x2 == 270 && detection.y2 == 240);
    assert(detection.landmarks[0][0] == 215 && detection.landmarks[0][1] == 165);
    assert(detection.landmarks[4][0] == 242 && detection.landmarks[4][1] == 209);
    for (unsigned pixel = 0; pixel != 256; ++pixel) {
        for (int delta : {-1, 0, 1}) {
            const int native = 257 * static_cast<int>(pixel) + delta;
            if (native >= 0 && native <= 65535)
                assert(BgrPixel(static_cast<uint16_t>(native)) == pixel);
        }
    }
}
