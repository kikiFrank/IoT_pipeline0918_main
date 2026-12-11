#pragma once

#include <array>
#include <cstdint>

namespace aibox::adaface {

// Same-host SOCK_SEQPACKET protocol. The hello and its fds are delivered together.
inline constexpr uint32_t kMagic = 0x41444131;
inline constexpr uint32_t kSlotCount = 14;
inline constexpr uint32_t kTensorBytes = 112 * 112 * 3 * sizeof(uint16_t);
inline constexpr uint32_t kOsNetMagic = 0x4f534e31;
inline constexpr uint32_t kOsNetTensorBytes = 256 * 128 * 3 * sizeof(uint16_t);
enum class Model { AdaFace, OsNet };
inline constexpr uint32_t kFeatureSize = 512;
inline constexpr uint32_t kCameraIdSize = 64;
inline constexpr int kSampleIntervalMs = 200;

// Local GPU writer result. An uncertain write cannot return the slot to the pool.
enum class TensorWrite { Complete, Unsubmitted, Uncertain };

struct Hello {
    uint32_t magic = kMagic;
    uint32_t slot_count = kSlotCount;
    uint64_t session_id = 0;
    uint32_t allocation_bytes = 0;
    uint32_t tensor_bytes = kTensorBytes;
};

struct Request {
    uint64_t session_id = 0;
    uint64_t generation = 0;
    uint64_t frame_id = 0;
    uint64_t pts_ns = 0;
    int64_t sample_mono_us = 0;
    uint32_t slot_id = 0;
    uint32_t face_index = 0;  // Face index for AdaFace, local track ID for OSNet.
    char camera_id[kCameraIdSize]{};
};

struct Result {
    Request request;
    int32_t status = 0;
    std::array<float, kFeatureSize> embedding{};
};

static_assert(sizeof(float) == 4);
static_assert(sizeof(Hello) == 24);
static_assert(sizeof(Request) == 112);
static_assert(sizeof(Result) == 2168);

}  // namespace aibox::adaface
