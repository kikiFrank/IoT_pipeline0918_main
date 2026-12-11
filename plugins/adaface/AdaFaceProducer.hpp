#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <CL/cl.h>
#include <functional>
#include <memory>
#include <string_view>

namespace aibox::adaface {

struct FrameView {
    cl_mem nv12;
    uint32_t y_offset, uv_offset;
    uint32_t y_stride, uv_stride;
    uint32_t width, height;
    std::string_view camera_id;
    uint64_t frame_id, pts_ns;
    int64_t sample_mono_us;
};

// One GPU producer per detection thread shares the process's IPC connection.
class Producer {
public:
    using ResultCallback = std::function<void(const Result&)>;

    Producer();
    ~Producer();
    Producer(const Producer&) = delete;
    Producer& operator=(const Producer&) = delete;

    static bool Enabled();

    // The queue, NV12 memory and landmarks are borrowed until Submit returns.
    // GPU work finishes before the source slot can be recycled. The result
    // callback, if invoked, runs later on the IPC receiver thread.
    void Submit(cl_command_queue queue, const FrameView& frame,
                const float (&landmarks)[5][2], uint32_t face_index, ResultCallback callback);
    TensorWrite WriteTensor(cl_command_queue queue, const FrameView& frame,
                            const float (&landmarks)[5][2], uint64_t session,
                            uint32_t slot, int fd, uint32_t bytes);
    TensorWrite ReadNativeTensor(cl_command_queue queue, const FrameView& frame,
                                 const float (&landmarks)[5][2], uint16_t* destination);

    // Release the GPU context's resources after its detection thread stops.
    void Reset();

private:
    struct Gpu;
    std::unique_ptr<Gpu> gpu_;
};

}  // namespace aibox::adaface
