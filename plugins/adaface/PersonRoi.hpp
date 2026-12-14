#pragma once

#include "../qtifaceinfer/mem_management/mem_types.hpp"
#include "../qtifaceinfer/scrfd_infer/FaceTypes.hpp"

#include <cstdint>
#include <optional>

namespace aibox::adaface {

struct PersonRoi {
    uint32_t x = 0, y = 0, width = 0, height = 0, track_id = 0;

    // Shift only the origins. Both planes stay in the owned full-frame slot.
    std::optional<face_infer::FramePlaneInfo> View(const face_infer::FramePlaneInfo& src) const {
        if (((x | y | width | height) & 1u) || width < 2 || height < 2 ||
            x >= src.width || width > src.width - x ||
            y >= src.height || height > src.height - y ||
            src.y_stride < src.width || src.uv_stride < src.width) return {};
        const uint64_t y_start = src.y_offset + uint64_t{y} * src.y_stride + x;
        const uint64_t uv_start = src.uv_offset + uint64_t{y / 2} * src.uv_stride + x;
        if (y_start + uint64_t{height - 1} * src.y_stride + width > src.frame_len ||
            uv_start + uint64_t{height / 2 - 1} * src.uv_stride + width > src.frame_len)
            return {};
        auto roi = src;
        roi.y_offset = static_cast<uint32_t>(y_start);
        roi.uv_offset = static_cast<uint32_t>(uv_start);
        roi.width = width;
        roi.height = height;
        return roi;
    }

    void Restore(face_infer::FaceDetection& box) const {
        box.x1 += x;
        box.x2 += x;
        box.y1 += y;
        box.y2 += y;
        for (auto& point : box.landmarks) {
            point[0] += x;
            point[1] += y;
        }
    }
};

}  // namespace aibox::adaface
