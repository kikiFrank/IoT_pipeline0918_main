#include "AdaFaceProducer.hpp"

#include "AdaFaceClient.hpp"
#include "adaface_kernel_source.hpp"

#include <CL/cl_ext_qcom.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace aibox::adaface {
namespace {

class SharedTensor {
public:
    SharedTensor() = default;
    ~SharedTensor() { Reset(); }
    SharedTensor(const SharedTensor&) = delete;
    SharedTensor& operator=(const SharedTensor&) = delete;

    bool Import(cl_context context, int fd, size_t bytes) {
        fd_ = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (fd_ < 0) return false;
        size_ = bytes;
        map_ = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (map_ == MAP_FAILED) {
            Reset();
            return false;
        }

        cl_mem_dmabuf_host_ptr descriptor{};
        descriptor.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
        descriptor.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
        descriptor.dmabuf_filedesc = fd_;
        descriptor.dmabuf_hostptr = map_;
        cl_int status = CL_SUCCESS;
        buffer_ = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM,
                                 size_, &descriptor, &status);
        if (status != CL_SUCCESS || !buffer_) {
            fprintf(stderr, "[ADAFACE_GPU] DMA-BUF import failed: %d\n", status);
            Reset();
            return false;
        }
        return true;
    }

    cl_mem Get() const { return buffer_; }

    void Reset() {
        if (buffer_) clReleaseMemObject(std::exchange(buffer_, nullptr));
        if (map_ != MAP_FAILED) munmap(std::exchange(map_, MAP_FAILED), size_);
        if (fd_ >= 0) close(std::exchange(fd_, -1));
    }

private:
    int fd_ = -1;
    size_t size_ = 0;
    void* map_ = MAP_FAILED;
    cl_mem buffer_ = nullptr;
};

bool SetArg(cl_kernel kernel, cl_uint index, size_t bytes, const void* value) {
    const auto status = clSetKernelArg(kernel, index, bytes, value);
    if (status == CL_SUCCESS) return true;
    fprintf(stderr, "[ADAFACE_GPU] clSetKernelArg(%u) failed: %d\n", index, status);
    return false;
}

}  // namespace

struct Producer::Gpu {
    const cl_command_queue queue;
    cl_context context = nullptr;
    cl_program program = nullptr;
    cl_kernel fit = nullptr;
    cl_kernel warp = nullptr;
    cl_mem matrix = nullptr;
    cl_mem native_output = nullptr;
    bool ready = false;
    uint64_t session = 0;
    std::array<SharedTensor, kSlotCount> slots;

    explicit Gpu(cl_command_queue source_queue) : queue(source_queue) {
        ready = Initialize();
    }
    ~Gpu() {
        for (auto& slot : slots) slot.Reset();
        if (native_output) clReleaseMemObject(native_output);
        if (matrix) clReleaseMemObject(matrix);
        if (fit) clReleaseKernel(fit);
        if (warp) clReleaseKernel(warp);
        if (program) clReleaseProgram(program);
    }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    bool Initialize() {
        cl_device_id device = nullptr;
        cl_int status = clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(context), &context, nullptr);
        if (status == CL_SUCCESS)
            status = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);
        if (status != CL_SUCCESS) {
            fprintf(stderr, "[ADAFACE_GPU] cannot read source queue: %d\n", status);
            return false;
        }

        const char* source = kAdaFaceKernelSource;
        const size_t length = sizeof(kAdaFaceKernelSource) - 1;
        program = clCreateProgramWithSource(context, 1, &source, &length, &status);
        if (status == CL_SUCCESS)
            status = clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (status != CL_SUCCESS) {
            char log[4096]{};
            if (program)
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            fprintf(stderr, "[ADAFACE_GPU] embedded kernel build failed: %d\n%s\n", status, log);
            return false;
        }

        fit = clCreateKernel(program, "fit_matrix", &status);
        if (status == CL_SUCCESS) warp = clCreateKernel(program, "adaface_preprocess", &status);
        if (status == CL_SUCCESS) matrix = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                                           6 * sizeof(float), nullptr, &status);
        if (status != CL_SUCCESS || !fit || !warp || !matrix) {
            fprintf(stderr, "[ADAFACE_GPU] kernel initialization failed: %d\n", status);
            return false;
        }
        fprintf(stderr, "[ADAFACE_GPU] built embedded adaface_preprocess.cl\n");
        return true;
    }

    TensorWrite Align(const FrameView& frame, const float (&landmarks)[5][2],
                      uint64_t request_session, uint32_t slot, int fd, uint32_t bytes) {
        if (!ready || slot >= slots.size()) return TensorWrite::Unsubmitted;
        if (session != request_session) {
            for (auto& prior : slots) prior.Reset();
            session = request_session;
        }
        auto& target = slots[slot];
        if (!target.Get() && !target.Import(context, fd, bytes)) return TensorWrite::Unsubmitted;
        return AlignInto(frame, landmarks, target.Get());
    }

    TensorWrite ReadNative(const FrameView& frame, const float (&landmarks)[5][2],
                           uint16_t* destination) {
        if (!ready) return TensorWrite::Unsubmitted;
        if (!native_output) {
            cl_int status = CL_SUCCESS;
            native_output = clCreateBuffer(context, CL_MEM_READ_WRITE, kTensorBytes, nullptr, &status);
            if (status != CL_SUCCESS || !native_output) return TensorWrite::Unsubmitted;
        }
        const auto result = AlignInto(frame, landmarks, native_output);
        if (result != TensorWrite::Complete) return result;
        const auto status = clEnqueueReadBuffer(queue, native_output, CL_TRUE, 0, kTensorBytes,
                                                destination, 0, nullptr, nullptr);
        return status == CL_SUCCESS ? TensorWrite::Complete : TensorWrite::Unsubmitted;
    }

    TensorWrite AlignInto(const FrameView& frame, const float (&landmarks)[5][2], cl_mem tensor) {
        float points[16]{};
        std::memcpy(points, landmarks, sizeof(landmarks));
        constexpr uint32_t size = 112;
        const uint32_t geometry[]{frame.y_offset, frame.uv_offset, frame.y_stride, frame.uv_stride,
                                  frame.width, frame.height, size};
        if (!SetArg(fit, 0, sizeof(points), points) || !SetArg(fit, 1, sizeof(matrix), &matrix) ||
            !SetArg(warp, 0, sizeof(frame.nv12), &frame.nv12) ||
            !SetArg(warp, 1, sizeof(tensor), &tensor)) return TensorWrite::Unsubmitted;
        for (cl_uint i = 0; i < std::size(geometry); ++i) {
            if (!SetArg(warp, i + 2, sizeof(geometry[i]), &geometry[i])) return TensorWrite::Unsubmitted;
        }
        if (!SetArg(warp, 9, sizeof(matrix), &matrix)) return TensorWrite::Unsubmitted;

        const size_t one = 1, extent[]{size, size};
        auto status = clEnqueueNDRangeKernel(queue, fit, 1, nullptr, &one, nullptr, 0, nullptr, nullptr);
        if (status != CL_SUCCESS) return TensorWrite::Unsubmitted;
        cl_event event = nullptr;
        status = clEnqueueNDRangeKernel(queue, warp, 2, nullptr, extent, nullptr, 0, nullptr, &event);
        if (status != CL_SUCCESS) {
            return clFinish(queue) == CL_SUCCESS ? TensorWrite::Unsubmitted : TensorWrite::Uncertain;
        }
        const auto waited = clWaitForEvents(1, &event);
        clReleaseEvent(event);
        if (waited == CL_SUCCESS) return TensorWrite::Complete;
        if (waited == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST || clFinish(queue) == CL_SUCCESS)
            return TensorWrite::Unsubmitted;
        return TensorWrite::Uncertain;
    }
};

Producer::Producer() = default;
Producer::~Producer() = default;

bool Producer::Enabled() {
    return AdaFaceClient::Get() != nullptr;
}

void Producer::Submit(cl_command_queue queue, const FrameView& frame, const float (&landmarks)[5][2],
                      uint32_t face_index, ResultCallback callback) {
    auto* client = AdaFaceClient::Get();
    if (!client) return;
    client->Submit(frame.camera_id, frame.frame_id, frame.pts_ns, frame.sample_mono_us, face_index,
        [&](uint64_t session, uint32_t slot, int fd, uint32_t bytes) {
            return WriteTensor(queue, frame, landmarks, session, slot, fd, bytes);
        }, std::move(callback));
}

TensorWrite Producer::WriteTensor(cl_command_queue queue, const FrameView& frame,
                                   const float (&landmarks)[5][2], uint64_t session,
                                   uint32_t slot, int fd, uint32_t bytes) {
    if (!queue || !frame.nv12 || frame.width < 2 || frame.height < 2)
        return TensorWrite::Unsubmitted;
    for (const auto& xy : landmarks) {
        if (!std::isfinite(xy[0]) || !std::isfinite(xy[1])) return TensorWrite::Unsubmitted;
    }
    const float eye_x = landmarks[1][0] - landmarks[0][0];
    const float eye_y = landmarks[1][1] - landmarks[0][1];
    if (eye_x * eye_x + eye_y * eye_y <= 1.0f) return TensorWrite::Unsubmitted;
    if (!gpu_ || gpu_->queue != queue) gpu_ = std::make_unique<Gpu>(queue);
    return gpu_->Align(frame, landmarks, session, slot, fd, bytes);
}

void Producer::Reset() {
    gpu_.reset();
}

TensorWrite Producer::ReadNativeTensor(cl_command_queue queue, const FrameView& frame,
                                       const float (&landmarks)[5][2], uint16_t* destination) {
    if (!queue || !frame.nv12 || !destination) return TensorWrite::Unsubmitted;
    if (!gpu_ || gpu_->queue != queue) gpu_ = std::make_unique<Gpu>(queue);
    return gpu_->ReadNative(frame, landmarks, destination);
}

}  // namespace aibox::adaface
