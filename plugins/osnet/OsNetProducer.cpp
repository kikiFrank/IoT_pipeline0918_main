#include "aibox/pipeline/DmaTrace.hpp"
#include "OsNetProducer.hpp"
#include "aibox/media/TrackSampleWriter.hpp"
#include "aibox/pipeline/TrackManager.hpp"
#include "aibox/util/TimingStats.hpp"
#include "AdaFaceClient.hpp"
#include "osnet_kernel_source.hpp"

#include <CL/cl.h>
#include <CL/cl_ext_qcom.h>
#include <gst/allocators/gstfdmemory.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <list>
#include <cstdio>

namespace aibox::reid {
namespace {

int64_t Now() { return g_get_monotonic_time(); }

AssociationPolicy ReadPolicy() {
    const auto number = [](const char* key, double fallback, double lower, double upper) {
        const char* text = g_getenv(key);
        if (!text || !*text) return fallback;
        char* end = nullptr;
        const double value = g_ascii_strtod(text, &end);
        return *end == '\0' && value >= lower && value <= upper ? value : fallback;
    };
    AssociationPolicy policy;
    policy.similarity = number("AIBOX_OSNET_SIMILARITY", policy.similarity, 0.0, 1.0);
    policy.new_person_ceiling = number("AIBOX_OSNET_NEW_PERSON_CEILING", policy.new_person_ceiling,
                                      0.0, policy.similarity);
    policy.new_person_ceiling = std::min(policy.similarity, policy.new_person_ceiling);
    policy.margin = number("AIBOX_OSNET_MARGIN", policy.margin, 0.0, 1.0);
    policy.identity_ttl_us = number("AIBOX_OSNET_GALLERY_TTL_SECONDS", 120, 1, 86400) * 1'000'000;
    policy.identity_limit = number("AIBOX_OSNET_GALLERY_CAPACITY", policy.identity_limit, 1, 4096);
    return policy;
}

struct Imported {
    aibox::dma_trace::Key trace{};
    ~Imported() {
        if (memory) clReleaseMemObject(memory);
        aibox::dma_trace::Leave(trace, true);
        if (address != MAP_FAILED) munmap(address, size);
        if (owned_fd >= 0) close(owned_fd);
    }
    Imported() = default;
    Imported(const Imported&) = delete;
    Imported& operator=(const Imported&) = delete;

    bool Load(cl_context context, int fd, size_t bytes, bool write) {
        // Tensor imports can outlive an IPC session. Give OpenCL a descriptor
        // whose lifetime is tied to the import, like the AdaFace producer.
        if (write || g_strcmp0(g_getenv("AIBOX_OSNET_KEEP_IMPORTS"), "1") == 0) {
            owned_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
            if (owned_fd < 0) return false;
            fd = owned_fd;
        }
        address = mmap(nullptr, bytes, write ? PROT_READ | PROT_WRITE : PROT_READ,
                       MAP_SHARED, fd, 0);
        if (address == MAP_FAILED) return false;
        size = bytes;
        cl_mem_dmabuf_host_ptr descriptor{};
        descriptor.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
        descriptor.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
        descriptor.dmabuf_filedesc = fd;
        descriptor.dmabuf_hostptr = address;
        cl_int status = CL_SUCCESS;
        if (!write) trace = aibox::dma_trace::Enter(fd, true);
        memory = clCreateBuffer(context, (write ? CL_MEM_WRITE_ONLY : CL_MEM_READ_ONLY) |
                               CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM, size, &descriptor, &status);
        return status == CL_SUCCESS && memory;
    }
    void* address = MAP_FAILED;
    size_t size = 0;
    cl_mem memory = nullptr;
    int owned_fd = -1;
};

struct Plane {
    int fd;
    size_t bytes;
    cl_int offset;
    cl_int stride;
};

std::optional<Plane> FindPlane(GstBuffer* frame, const GstVideoInfo& info,
                               const GstVideoMeta* meta, guint index) {
    const auto width = GST_VIDEO_INFO_WIDTH(&info);
    const auto height = GST_VIDEO_INFO_HEIGHT(&info);
    const auto offset = meta ? meta->offset[index] : info.offset[index];
    const auto stride = meta ? meta->stride[index] : info.stride[index];
    const auto columns = index ? (width + 1) & ~1 : width;
    const auto rows = index ? (height + 1) / 2 : height;
    if (stride < columns || rows < 1 || columns < 1) return {};
    const auto extent = size_t(rows - 1) * stride + columns;
    guint memory_index = 0, count = 0;
    gsize skip = 0;
    if (!gst_buffer_find_memory(frame, offset, extent, &memory_index, &count, &skip) || count != 1)
        return {};
    auto* memory = gst_buffer_peek_memory(frame, memory_index);
    if (!gst_is_fd_memory(memory)) return {};
    gsize base = 0, maximum = 0;
    gst_memory_get_sizes(memory, &base, &maximum);
    if (maximum > G_MAXINT || base > maximum || skip > maximum - base ||
        extent > maximum - base - skip) return {};
    return Plane{gst_fd_memory_get_fd(memory), maximum, static_cast<cl_int>(base + skip), stride};
}

struct CropInputs {
    std::shared_ptr<Imported> y, uv;
    cl_event ended = nullptr;
    GstBuffer* retained = nullptr;
    ~CropInputs() {
        if (ended) clReleaseEvent(ended);
        if (retained) gst_buffer_unref(retained);
    }
};

}  // namespace

struct OsNetProducer::Gpu {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_kernel kernel = nullptr, thumbnail = nullptr;
    cl_mem pixels = nullptr;
    TimingStats crop, kernel_wait, thumbnail_read;
    uint64_t session = 0;
    bool warned = false;
    std::unique_ptr<CropInputs> quarantined;
    std::array<std::unique_ptr<Imported>, adaface::kSlotCount> slots;

    // Keep the CL mapping and its own descriptor, never the decoder frame.
    // A retained fd keeps the inode valid. Each GPU context owns its cache.
    struct Mapping {
        dev_t dev;
        ino_t ino;
        std::shared_ptr<Imported> input;
    };
    std::list<Mapping> mappings;
    std::shared_ptr<Imported> ReadInput(int fd, size_t bytes) {
        struct stat st{};
        const bool keep = g_strcmp0(g_getenv("AIBOX_OSNET_KEEP_IMPORTS"), "1") == 0;
        if (keep) {
            if (fstat(fd, &st) || !st.st_ino) return {};
            for (auto it = mappings.begin(); it != mappings.end(); ++it) {
                if (it->dev == st.st_dev && it->ino == st.st_ino && it->input->size == bytes) {
                    mappings.splice(mappings.begin(), mappings, it);
                    return mappings.front().input;
                }
            }
        }
        auto input = std::make_shared<Imported>();
        if (!input->Load(context, fd, bytes, false)) return {};
        if (keep) {
            mappings.push_front({st.st_dev, st.st_ino, input});
            if (mappings.size() > 96) mappings.pop_back();
        }
        return input;
    }

    ~Gpu() {
        // If the driver still cannot establish completion, leave this single
        // frame, event and mapping quarantined until process exit.
        if (quarantined && clFinish(queue) != CL_SUCCESS) {
            quarantined.release();
            for (auto& slot : slots) slot.release();
        }
        quarantined.reset();
        mappings.clear();
        for (auto& slot : slots) slot.reset();
        crop.Report("osnet_crop");
        kernel_wait.Report("osnet_kernel_wait");
        thumbnail_read.Report("osnet_thumbnail_read");
        if (pixels) clReleaseMemObject(pixels);
        if (thumbnail) clReleaseKernel(thumbnail);
        if (kernel) clReleaseKernel(kernel);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    bool Init() {
        cl_platform_id platform = nullptr;
        cl_device_id device = nullptr;
        if (clGetPlatformIDs(1, &platform, nullptr) != CL_SUCCESS ||
            clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr) != CL_SUCCESS)
            return false;
        cl_int status = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        if (status != CL_SUCCESS) return false;
        queue = clCreateCommandQueueWithProperties(context, device, nullptr, &status);
        if (status != CL_SUCCESS) return false;
        const char* source = kOsNetKernelSource;
        auto program = clCreateProgramWithSource(context, 1, &source, nullptr, &status);
        if (status != CL_SUCCESS) return false;
        status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (status == CL_SUCCESS) {
            kernel = clCreateKernel(program, "osnet_crop", &status);
            if (status == CL_SUCCESS && (pipeline::LocalTrackSamplesEnabled() || pipeline::TrackWireEnabled())) {
                thumbnail = clCreateKernel(program, "osnet_thumbnail", &status);
                if (status == CL_SUCCESS)
                    pixels = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 256*256*3, nullptr, &status);
            }
        } else {
            char log[2048]{};
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            std::fprintf(stderr, "[OSNET_GPU] build error %d %s\n", status, log);
        }
        clReleaseProgram(program);
        return status == CL_SUCCESS && kernel;
    }

    adaface::TensorWrite Crop(GstBuffer* frame, const GstVideoInfo& info, const Person& person,
                             uint64_t request_session, uint32_t slot, int fd, uint32_t bytes,
                             media::SampleImage* image) {
        using adaface::TensorWrite;
        if (session != request_session) {
            for (auto& previous : slots) previous.reset();
            session = request_session;
        }
        auto& target = slots.at(slot);
        if (!target) {
            auto imported = std::make_unique<Imported>();
            if (!imported->Load(context, fd, bytes, true)) return TensorWrite::Unsubmitted;
            target = std::move(imported);
        }

        const auto* meta = gst_buffer_get_video_meta(frame);
        if (meta && (meta->format != GST_VIDEO_FORMAT_NV12 || meta->n_planes != 2 ||
                     meta->width != guint(info.width) || meta->height != guint(info.height)))
            return TensorWrite::Unsubmitted;
        const auto y = FindPlane(frame, info, meta, 0);
        const auto uv = FindPlane(frame, info, meta, 1);
        auto inputs = std::make_unique<CropInputs>();
        if (!y || !uv || !(inputs->y = ReadInput(y->fd, y->bytes)))
            return TensorWrite::Unsubmitted;
        cl_mem chroma = inputs->y->memory;
        if (uv->fd != y->fd || uv->bytes != y->bytes) {
            if (!(inputs->uv = ReadInput(uv->fd, uv->bytes))) return TensorWrite::Unsubmitted;
            chroma = inputs->uv->memory;
        }
        const cl_int4 planes{{y->offset, y->stride, uv->offset, uv->stride}};
        const cl_int4 box{{cl_int(person.x), cl_int(person.y), cl_int(person.width), cl_int(person.height)}};
        double kr = 0.299, kb = 0.114;
        if (!gst_video_color_matrix_get_Kr_Kb(info.colorimetry.matrix, &kr, &kb)) {
            // Match GStreamer's usual SD/HD fallback when caps omit a matrix.
            kr = info.height >= 720 ? 0.2126 : 0.299;
            kb = info.height >= 720 ? 0.0722 : 0.114;
        }
        const auto kg = 1.0 - kr - kb;
        const bool full = info.colorimetry.range == GST_VIDEO_COLOR_RANGE_0_255;
        const auto chroma_scale = full ? 1.0 : 255.0 / 224.0;
        const cl_float4 matrix{{float(2 * (1 - kr) * chroma_scale),
                                float(-2 * kb * (1 - kb) / kg * chroma_scale),
                                float(-2 * kr * (1 - kr) / kg * chroma_scale),
                                float(2 * (1 - kb) * chroma_scale)}};
        const cl_float2 gains{{full ? 0.0f : 16.0f, full ? 1.0f : 255.0f / 219.0f}};
        const auto setup = [&](cl_kernel op, cl_mem output) {
            const auto arg = [op](cl_uint index, const auto& value) {
                return clSetKernelArg(op, index, sizeof(value), &value) == CL_SUCCESS;
            };
            return op && output && arg(0, inputs->y->memory) && arg(1, chroma) && arg(2, output) &&
                   arg(3, planes) && arg(4, box) && arg(5, matrix) && arg(6, gains);
        };
        if (!setup(kernel, target->memory)) return TensorWrite::Unsubmitted;
        if (image) {
            if (!setup(thumbnail, pixels)) return TensorWrite::Unsubmitted;
            const auto side = std::max({person.width, person.height, 256u});
            image->width = std::max(1u, (person.width * 256 + side / 2) / side);
            image->height = std::max(1u, (person.height * 256 + side / 2) / side);
            image->rgb.resize(size_t{image->width} * image->height * 3);
        }
        constexpr size_t work[]{128, 256};
        if (clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, work, nullptr, 0, nullptr,
                                   &inputs->ended) != CL_SUCCESS) return TensorWrite::Unsubmitted;

        // Keep the DMA imports alive through both commands. The thumbnail
        // reads the original frame, independently of the 128x256 tensor.
        cl_int status = CL_SUCCESS;
        if (image) {
            const size_t extent[] = {image->width, image->height};
            cl_event done = nullptr;
            status = clEnqueueNDRangeKernel(queue, thumbnail, 2, nullptr, extent, nullptr,
                                            1, &inputs->ended, &done);
            if (status == CL_SUCCESS) {
                clReleaseEvent(inputs->ended);
                inputs->ended = done;
            }
        }
        const auto waiting = Now();
        const auto wait = clWaitForEvents(1, &inputs->ended);
        kernel_wait.Add(Now() - waiting);
        if (wait == CL_SUCCESS) {
            if (status != CL_SUCCESS) return TensorWrite::Unsubmitted;
            if (image) {
                const auto reading = Now();
                const auto read = clEnqueueReadBuffer(queue, pixels, CL_TRUE, 0,
                    image->rgb.size(), image->rgb.data(), 0, nullptr, nullptr);
                thumbnail_read.Add(Now() - reading);
                if (read != CL_SUCCESS) return TensorWrite::Unsubmitted;
            }
            return TensorWrite::Complete;
        }
        if (wait == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST || clFinish(queue) == CL_SUCCESS)
            return TensorWrite::Unsubmitted;
        inputs->retained = gst_buffer_ref(frame);
        quarantined = std::move(inputs);
        return TensorWrite::Uncertain;
    }
};

OsNetProducer::OsNetProducer(std::unique_ptr<Gpu> gpu) : gpu_(std::move(gpu)) {
    if (pipeline::TracksEnabled()) return;
    static const auto shared_association = std::make_shared<PersonAssociation>(ReadPolicy());
    association_ = shared_association;
}
OsNetProducer::~OsNetProducer() = default;

std::unique_ptr<OsNetProducer> OsNetProducer::Create() {
    if (!adaface::AdaFaceClient::Get(adaface::Model::OsNet)) return {};
    auto gpu = std::make_unique<Gpu>();
    if (!gpu->Init()) {
        std::fprintf(stderr, "[OSNET_GPU] preprocessing unavailable\n");
        return {};
    }
    return std::unique_ptr<OsNetProducer>(new OsNetProducer(std::move(gpu)));
}

void OsNetProducer::Forget(const std::string& camera, uint64_t epoch) {
    if (association_) association_->Forget(camera, epoch);
}

bool OsNetProducer::Process(GstBuffer* frame, GstCaps* caps, const std::string& camera,
                            uint64_t epoch, uint64_t frame_id, GstClockTime pts,
                            std::vector<Person>& people) {
    if (gpu_->quarantined || !caps) return true;
    GstVideoInfo info{};
    if (!gst_video_info_from_caps(&info, caps) || GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12 ||
        info.width <= 0 || info.height <= 0) return true;
    for (auto& person : people) {
        const auto width = static_cast<uint32_t>(info.width);
        const auto height = static_cast<uint32_t>(info.height);
        person.width = person.x < width ? std::min(person.width, width - person.x) : 0;
        person.height = person.y < height ? std::min(person.height, height - person.y) : 0;
        person.sampleable = person.width >= 24 && person.height >= 60;
    }
    const auto now = Now();
    auto* client = adaface::AdaFaceClient::Get(adaface::Model::OsNet);
    const bool adaptive = !association_ && pipeline::AdaptiveBodySampling();
    if (adaptive && !client->CanSubmit(camera)) return true;
    uint64_t request_id = 0;
    std::optional<Person> selected;
    if (association_) {
        selected = association_->Observe(camera, epoch, now, people);
    } else {
        const auto id = pipeline::SelectBody(camera, epoch, frame_id, pts, &request_id);
        for (const auto& person : people)
            if (id && person.local_id == id) selected = person;
    }
    if (!selected) return true;
    auto image = request_id ? std::make_shared<media::SampleImage>() : nullptr;
    bool safe = true;
    const bool submitted = client->Submit(camera, frame_id, pts, now, selected->local_id,
        [&](uint64_t session, uint32_t slot, int fd, uint32_t bytes) {
            if (association_) association_->MarkSample(camera, epoch, selected->local_id, now);
            const auto begin = Now();
            const auto result = gpu_->Crop(frame, info, *selected, session, slot, fd, bytes, image.get());
            gpu_->crop.Add(Now() - begin);
            safe = result != adaface::TensorWrite::Uncertain;
            if (result != adaface::TensorWrite::Complete && (!gpu_->warned || !safe)) {
                std::fprintf(stderr, "[OSNET_GPU] camera=%s frame=%llu crop=%s\n", camera.c_str(),
                             static_cast<unsigned long long>(frame_id),
                             safe ? "skipped" : "quarantined; GPU completion unknown");
                gpu_->warned = true;
            }
            return result;
        }, [weak = std::weak_ptr<PersonAssociation>(association_), camera, epoch,
            tracking = !association_, request_id, image](const auto& result) {
            if (tracking) pipeline::AcceptBody(camera, epoch, result, request_id, image);
            else if (const auto association = weak.lock()) association->Accept(camera, epoch, result, Now());
        }, adaptive);
    if (!submitted && adaptive)
        pipeline::CancelBody(camera, epoch, selected->local_id, request_id);
    return safe;
}

}  // namespace aibox::reid
