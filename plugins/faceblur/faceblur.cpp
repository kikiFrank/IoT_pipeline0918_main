#include "aibox/face/face_detection_meta_types.hpp"
#include "aibox/face/face_result_state_meta_types.hpp"
#include "kernel_source.hpp"

#include <CL/cl.h>
#include <CL/cl_ext_qcom.h>
#include <gst/allocators/gstfdmemory.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <gst/video/video.h>

#include "aibox/face/PrivacyMask.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

// ABI from Qualcomm QIM SDK qtivideotemplate-defs.h. The library uses the
// plugin's native GstBuffer and preserves its metadata and timestamps.
enum CustomStatus { Ok, Failed };
enum AllocationMode { Unused, InPlace };
struct CapsRange {
  int min_width, max_width, min_height, max_height;
  char formats[256];
};
struct CapsChoice {
  int width, height;
  char format[256];
};
struct Callbacks {
  void (*lock)(GstBuffer*);
  void (*unlock)(GstBuffer*);
  void (*allocate)(GstBuffer**, void*);
  CustomStatus (*done)(GstBuffer*, void*);
};

// Keep the mmap address valid for the lifetime of the imported OpenCL buffer.
struct ImportedMemory {
  void* address = MAP_FAILED;
  size_t size = 0;
  cl_mem gpu = nullptr;
  int fd = -1;
  int held_fd = -1;
  struct stat identity{};
  ~ImportedMemory() {
    if (gpu) clReleaseMemObject(gpu);
    if (address != MAP_FAILED) munmap(address, size);
    if (held_fd >= 0) close(held_fd);
  }
};

struct Plane {
  cl_mem gpu;
  int offset, stride, fd;
};

struct Event {
  cl_event id = nullptr;
  ~Event() { if (id) clReleaseEvent(id); }
};

void Check(cl_int error) {
  if (error != CL_SUCCESS) throw error;
}

#include "FlowTracker.hpp"

class FaceBlur {
 public:


  ~FaceBlur() {
    if (queue_) clFinish(queue_);
    pinned_.clear();
    if (scratch_) clReleaseMemObject(scratch_);
    if (kernel_) clReleaseKernel(kernel_);
    if (reduce_) clReleaseKernel(reduce_);
    if (expand_) clReleaseKernel(expand_);
    if (program_) clReleaseProgram(program_);
    if (queue_) clReleaseCommandQueue(queue_);
    if (context_) clReleaseContext(context_);
  }

  void Init() {
    cl_uint count = 0;
    Check(clGetPlatformIDs(0, nullptr, &count));
    std::vector<cl_platform_id> platforms(count);
    Check(clGetPlatformIDs(count, platforms.data(), nullptr));
    cl_device_id device = nullptr;
    for (const auto platform : platforms) {
      if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr) == CL_SUCCESS)
        break;
      device = nullptr;
    }
    if (!device) throw static_cast<cl_int>(CL_DEVICE_NOT_FOUND);
    cl_int error = CL_SUCCESS;
    context_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
    Check(error);
    queue_ = clCreateCommandQueue(context_, device, CL_QUEUE_PROFILING_ENABLE, &error);
    Check(error);
    const char* source = kKernelSource;
    program_ = clCreateProgramWithSource(context_, 1, &source, nullptr, &error);
    Check(error);
    error = clBuildProgram(program_, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (error != CL_SUCCESS) {
      char log[4096] = {};
      clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
      g_printerr("[FACE_BLUR_GPU_ERROR] OpenCL build status=%d %s\n", error, log);
      Check(error);
    }
    kernel_ = clCreateKernel(program_, "blur_lines", &error);
    Check(error);

    if (aibox::face::privacy::Enabled()) {
      reduce_ = clCreateKernel(program_, "privacy_reduce", &error);
      Check(error);
      expand_ = clCreateKernel(program_, "privacy_expand", &error);
      Check(error);
      flow_.Init(context_,queue_,program_);
    }
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_), device_, nullptr);
  }

  void Configure(const GstVideoInfo& input, const GstVideoInfo& output) {
    if (input.width != info_.width || input.height != info_.height) {
      pinned_.clear();
      flow_.Reset();
    }
    info_ = input;
    configured_ = GST_VIDEO_INFO_FORMAT(&input) == GST_VIDEO_FORMAT_NV12 &&
        GST_VIDEO_INFO_FORMAT(&output) == GST_VIDEO_FORMAT_NV12 &&
        input.width == output.width && input.height == output.height;
  }

  void SetName(const char* name) {
    g_strlcpy(name_, name ? name : "face", sizeof(name_));
    g_printerr("[FACE_BLUR_GPU_READY] group=%s device=%s\n", name_, device_);
  }

  CustomStatus Process(GstBuffer* buffer) {
    const gint64 start = g_get_monotonic_time();
    try {
      if (!configured_) return Failed;
      auto boxes = Boxes(buffer);
      if (flow_.Audit() && !flow_.Enabled() && valid_privacy_)
        flow_.Run(buffer,info_.width,info_.height,{},boxes);
      if (boxes.empty() && !flow_.Enabled()) return Ok;
      const cl_ulong gpu_ns = FilterFrame(buffer, boxes);
      if (boxes.empty()) return Ok;
      const gint64 finish = g_get_monotonic_time();
      Report(finish, finish - start, gpu_ns, boxes.size());
      return Ok;
    } catch (cl_int error) {
      g_printerr("[FACE_BLUR_GPU_ERROR] group=%s process_status=%d\n", name_, error);
    } catch (...) {
      g_printerr("[FACE_BLUR_GPU_ERROR] group=%s face blur failed\n", name_);
    }
    if (queue_) clFinish(queue_);
    return Failed;
  }

 private:
  cl_ulong FilterFrame(GstBuffer* buffer, std::vector<aibox::face::IntBox>& boxes) {
    ImportedMemory imported[2];
    const GstVideoMeta* meta = gst_buffer_get_video_meta(buffer);
    const Plane y = GetPlane(buffer, meta, 0, imported);
    const Plane uv = GetPlane(buffer, meta, 1, imported);
    // GstBuffer and its memory remain borrowed until the last GPU write completes.
    Event first, last;
    try {
      if (flow_.Enabled() && valid_privacy_) {
        flow_.Run(buffer,info_.width,info_.height,y,boxes);
        if (boxes.empty()) return 0;
      }
      if (reduce_ && !(info_.width % 2 || info_.height % 2)) {
        FilterBatch(boxes, y, uv, &first.id, &last.id);
      } else {
        size_t required = 0;
        for (const auto& box : boxes) {
          const size_t luma = static_cast<size_t>(box.w) * box.h;
          const size_t chroma = 2ULL * ((box.w + 2) / 2) * ((box.h + 2) / 2);
          required = std::max(required, luma + chroma);
        }
        if (required > capacity_) {
          cl_mem replacement = Allocate(required);
          if (scratch_) clReleaseMemObject(scratch_);
          scratch_ = replacement;
          capacity_ = required;
        }
        for (size_t i = 0; i < boxes.size(); ++i)
          Filter(boxes[i], y, uv, i == 0 ? &first.id : nullptr,
                 i + 1 == boxes.size() ? &last.id : nullptr);
      }
      Check(clFinish(queue_));
    } catch (...) {
      clFinish(queue_);
      throw;
    }
    cl_ulong begin = 0, end = 0;
    Check(clGetEventProfilingInfo(first.id, CL_PROFILING_COMMAND_START, sizeof(begin), &begin, nullptr));
    Check(clGetEventProfilingInfo(last.id, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr));
    const cl_ulong gpu_ns = end - begin;
    if (!reported_import_) {
      std::ifstream fdinfo("/proc/self/fdinfo/" + std::to_string(y.fd));
      std::string line, exporter = "unknown";
      while (std::getline(fdinfo, line))
        if (line.rfind("exp_name:", 0) == 0) exporter = line.substr(9);
      g_printerr("[FACE_BLUR_IMPORT] group=%s fd=%d exporter=%s planes=%u strides=%d,%d offsets=%d,%d\n",
                 name_, y.fd, exporter.c_str(), gst_buffer_n_memory(buffer),
                 y.stride, uv.stride, y.offset, uv.offset);
      reported_import_ = true;
    }
    return gpu_ns;
  }

  Plane GetPlane(GstBuffer* buffer, const GstVideoMeta* meta, unsigned plane,
                 ImportedMemory (&imports)[2]) const {
    if (meta && (meta->format != GST_VIDEO_FORMAT_NV12 || plane >= meta->n_planes ||
                 meta->width != static_cast<guint>(info_.width) ||
                 meta->height != static_cast<guint>(info_.height)))
      throw static_cast<cl_int>(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
    const size_t offset = meta ? meta->offset[plane] : info_.offset[plane];
    const int stride = meta ? meta->stride[plane] : info_.stride[plane];
    const int rows = plane ? (info_.height + 1) / 2 : info_.height;
    const int width = plane ? 2 * ((info_.width + 1) / 2) : info_.width;
    if (stride < width || rows <= 0) throw static_cast<cl_int>(CL_INVALID_VALUE);
    const size_t extent = size_t(rows - 1) * stride + width;
    guint index = 0, count = 0;
    gsize skip = 0;
    if (!gst_buffer_find_memory(buffer, offset, extent, &index, &count, &skip) || count != 1)
      throw static_cast<cl_int>(CL_INVALID_BUFFER_SIZE);
    auto* memory = gst_buffer_peek_memory(buffer, index);
    if (!gst_is_fd_memory(memory) || GST_MEMORY_IS_READONLY(memory)) {
      g_printerr("[FACE_BLUR_GPU_ERROR] allocator=%s plane=%u requires DMA-BUF\n",
                 memory->allocator->mem_type, plane);
      throw static_cast<cl_int>(CL_INVALID_HOST_PTR);
    }
    const int fd = gst_fd_memory_get_fd(memory);
    gsize base = 0, maximum = 0;
    gst_memory_get_sizes(memory, &base, &maximum);
    if (base + skip + extent > maximum || maximum > size_t(G_MAXINT))
      throw static_cast<cl_int>(CL_INVALID_BUFFER_SIZE);
    // A finite render pool repeatedly visits the same DMA buffers. Keep the
    // import alive for the renderer lifetime instead of freeing a GPU mapping
    // immediately before the in-place GLES consumer. Pin identity, not fd number.
    auto* current = plane && imports[0].fd == fd && imports[0].size >= maximum
                   ? &imports[0] : &imports[plane];
    if (pin_) {
      struct stat st{};
      if (fstat(fd, &st)) throw static_cast<cl_int>(CL_INVALID_HOST_PTR);
      auto found = std::find_if(pinned_.begin(), pinned_.end(), [&](const auto& x) {
        return x->identity.st_dev == st.st_dev && x->identity.st_ino == st.st_ino &&
               x->size == maximum;
      });
      if (found != pinned_.end()) {
        current = found->get();
      } else {
        auto next = std::make_unique<ImportedMemory>();
        next->identity = st;
        next->held_fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
        if (next->held_fd < 0) throw static_cast<cl_int>(CL_OUT_OF_RESOURCES);
        if (pinned_.size() == 32) pinned_.erase(pinned_.begin());
        current = next.get();
        pinned_.push_back(std::move(next));
      }
    }
    auto& imported = *current;
    if (!imported.gpu) {
      imported.fd = imported.held_fd >= 0 ? imported.held_fd : fd;
      imported.size = maximum;
      imported.address = mmap(nullptr, maximum, PROT_READ | PROT_WRITE, MAP_SHARED, imported.fd, 0);
      if (imported.address == MAP_FAILED) throw static_cast<cl_int>(CL_MAP_FAILURE);
      cl_mem_dmabuf_host_ptr descriptor{};
      descriptor.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
      descriptor.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
      descriptor.dmabuf_filedesc = imported.fd;
      descriptor.dmabuf_hostptr = imported.address;
      cl_int error = CL_SUCCESS;
      imported.gpu = clCreateBuffer(context_, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR |
                                    CL_MEM_EXT_HOST_PTR_QCOM, maximum, &descriptor, &error);
      Check(error);
    }
    return {imported.gpu, static_cast<int>(base + skip), stride, imported.fd};
  }

  FlowTracker flow_;
  bool valid_privacy_=false;
  size_t privacy_frames_{}, privacy_masks_{}, privacy_missing_{};
  std::vector<aibox::face::IntBox> Boxes(GstBuffer* buffer) {
    if (aibox::face::privacy::Enabled()) {
      std::vector<aibox::face::privacy::Rect> rects;
      std::vector<aibox::face::IntBox> boxes;
      valid_privacy_=aibox::face::privacy::Read(buffer,info_.width,info_.height,rects);
      if (!valid_privacy_) {
        flow_.Reset();
        ++privacy_missing_;
        boxes.push_back({0, 0, info_.width, info_.height});
      } else {
        boxes.reserve(rects.size());
        for (const auto& r : rects) {
          const int x = std::floor(r.x1), y = std::floor(r.y1);
          boxes.push_back({x, y, int(std::ceil(r.x2)) - x, int(std::ceil(r.y2)) - y});
        }
      }
      privacy_masks_ += boxes.size();
      if (++privacy_frames_ == 1 || privacy_frames_ % 500 == 0)
        g_printerr("[PRIVACY_GPU] group=%s frames=%zu masks=%zu missing=%zu\n",
                   name_, privacy_frames_, privacy_masks_, privacy_missing_);
      return boxes;
    }
    const auto state_api = g_type_from_name("GstFaceResultStateMetaAPI");
    const auto face_api = g_type_from_name("GstFaceDetectionMetaAPI");
    if (!state_api || !face_api) return {};
    const auto* state = reinterpret_cast<const GstFaceResultStateMeta*>(
        gst_buffer_get_meta(buffer, state_api));
    const auto* detection = reinterpret_cast<const GstFaceDetectionMeta*>(
        gst_buffer_get_meta(buffer, face_api));
    if (!state || state->meta.info->size < sizeof(*state) ||
        state->abi_version != FACE_RESULT_STATE_META_ABI_VERSION ||
        state->result_status != FACE_RESULT_STATE_VALID_FACES ||
        !detection || detection->meta.info->size < sizeof(*detection)) return {};
    std::array<aibox::face::RawBox, FACE_META_MAX_FACES> raw;
    const auto count = std::min<guint>(detection->n_faces, raw.size());
    for (guint i = 0; i < count; ++i) {
      const auto& box = detection->faces[i];
      raw[i] = {box.x1, box.y1, box.x2, box.y2};
    }
    return aibox::face::ValidateBoxes(raw.data(), count, info_.width, info_.height);
  }

  cl_mem Allocate(size_t bytes) const {
    cl_int error = CL_SUCCESS;
    cl_mem memory = clCreateBuffer(context_, CL_MEM_READ_WRITE, bytes, nullptr, &error);
    Check(error);
    return memory;
  }

  // Eight is the CL argument packet size, never a per-frame limit.
  // Serialize intersecting chroma cells so each pixel has a single writer.
  void FilterBatch(const std::vector<aibox::face::IntBox>& boxes, Plane y, Plane uv,
                   cl_event* first, cl_event* last) {
    struct Packet { cl_int4 rects[8]; };
    const cl_int4 layout = {{y.offset, y.stride, uv.offset, uv.stride}};
    constexpr size_t grid_bytes = 8 * 3 * 256 * sizeof(float);
    if (capacity_ < grid_bytes) {
      cl_mem replacement = Allocate(grid_bytes);
      if (scratch_) clReleaseMemObject(scratch_);
      scratch_ = replacement;
      capacity_ = grid_bytes;
    }
    for (size_t pos = 0; pos < boxes.size();) {
      Packet packet{};
      const size_t start = pos;
      size_t w = 0, h = 0;
      while (pos < boxes.size() && pos - start < 8) {
        const auto& b = boxes[pos];
        const int x = b.x & ~1, row = b.y & ~1;
        const int r = (b.x + b.w + 1) & ~1, end = (b.y + b.h + 1) & ~1;
        bool overlap = false;
        for (size_t j = 0; j < pos - start; ++j) {
          const auto& a = packet.rects[j].s;
          if (x < a[0]+a[2] && row < a[1]+a[3] && r > a[0] && end > a[1])
            overlap = true;
        }
        if (overlap) break;
        packet.rects[pos - start] = {{x, row, r-x, end-row}};
        w = std::max(w, size_t(r-x)/2);
        h = std::max(h, size_t(end-row)/2);
        ++pos;
      }
      for (const auto k : {reduce_, expand_}) {
        Check(clSetKernelArg(k, 0, sizeof(y.gpu), &y.gpu));
        Check(clSetKernelArg(k, 1, sizeof(uv.gpu), &uv.gpu));
        Check(clSetKernelArg(k, 2, sizeof(scratch_), &scratch_));
        Check(clSetKernelArg(k, 3, sizeof(layout), &layout));
        Check(clSetKernelArg(k, 4, sizeof(packet), &packet));
      }
      const size_t local[] = {16, 16, 1};
      const size_t grid[] = {16, 16, 3*(pos-start)};
      const size_t image[] = {w, h, pos-start};
      Check(clEnqueueNDRangeKernel(queue_, reduce_, 3, nullptr, grid, local, 0, nullptr,
                                   start == 0 ? first : nullptr));
      Check(clEnqueueNDRangeKernel(queue_, expand_, 3, nullptr, image, nullptr, 0, nullptr,
                                   pos == boxes.size() ? last : nullptr));
    }
  }

  void Filter(const aibox::face::IntBox& box, Plane y, Plane uv,
              cl_event* first, cl_event* last) {
    const int x = box.x / 2, row = box.y / 2;
    const cl_int4 luma = {{y.offset + box.y * y.stride + box.x, y.stride, box.w, box.h}};
    const cl_int4 chroma = {{uv.offset + row * uv.stride + 2 * x, uv.stride,
        (box.x + box.w + 1) / 2 - x, (box.y + box.h + 1) / 2 - row}};
    const cl_int radius = std::max(3, std::min(box.w, box.h) / 8);
    Check(clSetKernelArg(kernel_, 0, sizeof(y.gpu), &y.gpu));
    Check(clSetKernelArg(kernel_, 1, sizeof(uv.gpu), &uv.gpu));
    Check(clSetKernelArg(kernel_, 2, sizeof(scratch_), &scratch_));
    Check(clSetKernelArg(kernel_, 3, sizeof(luma), &luma));
    Check(clSetKernelArg(kernel_, 4, sizeof(chroma), &chroma));
    Check(clSetKernelArg(kernel_, 5, sizeof(radius), &radius));
    const size_t lines = std::max({box.w, box.h, 2 * chroma.s[2], 2 * chroma.s[3]});
    const size_t work[] = {lines, 2};
    for (int pass = 0; pass < 6; ++pass) {
      const cl_int vertical = pass % 2;
      Check(clSetKernelArg(kernel_, 6, sizeof(vertical), &vertical));
      cl_event* event = pass == 0 ? first : pass == 5 ? last : nullptr;
      Check(clEnqueueNDRangeKernel(queue_, kernel_, 2, nullptr, work, nullptr, 0, nullptr, event));
    }
  }

  void Report(gint64 now, gint64 elapsed, cl_ulong gpu_ns, size_t faces) {
    if (!last_report_) last_report_ = now;
    timings_.push_back(elapsed);
    gpu_ns_ += gpu_ns;
    faces_ += faces;
    if (now - last_report_ < 5 * G_TIME_SPAN_SECOND) return;
    std::sort(timings_.begin(), timings_.end());
    const size_t count = timings_.size();
    g_printerr("[FACE_BLUR_GPU] group=%s frames=%zu faces=%zu p50_us=%lld p95_us=%lld max_us=%lld gpu_mean_us=%llu\n",
               name_, count, faces_, static_cast<long long>(timings_[(count - 1) / 2]),
               static_cast<long long>(timings_[(count - 1) * 95 / 100]),
               static_cast<long long>(timings_.back()),
               static_cast<unsigned long long>(gpu_ns_ / count / 1000));
    timings_.clear();
    last_report_ = now;
    gpu_ns_ = 0;
    faces_ = 0;
  }

  const bool pin_ = g_strcmp0(g_getenv("AIBOX_FACEBLUR_PIN"), "1") == 0;
  mutable std::vector<std::unique_ptr<ImportedMemory>> pinned_;
  bool reported_import_ = false;
  GstVideoInfo info_{};
  bool configured_ = false;
  char name_[128] = "face";
  char device_[128] = {};
  cl_context context_ = nullptr;
  cl_command_queue queue_ = nullptr;
  cl_program program_ = nullptr;
  cl_kernel kernel_ = nullptr, reduce_ = nullptr, expand_ = nullptr;
  cl_mem scratch_ = nullptr;
  size_t capacity_ = 0;
  std::vector<gint64> timings_;
  gint64 last_report_ = 0;
  cl_ulong gpu_ns_ = 0;
  size_t faces_ = 0;
};

}  // namespace

extern "C" {

FaceBlur* custom_create_handle(Callbacks* callbacks, void*) {
  try {
    if (!callbacks) return nullptr;
    auto blur = std::make_unique<FaceBlur>();
    blur->Init();
    return blur.release();
  } catch (cl_int error) {
    g_printerr("[FACE_BLUR_GPU_ERROR] OpenCL init status=%d\n", error);
  } catch (...) {
    g_printerr("[FACE_BLUR_GPU_ERROR] cannot initialize face blur\n");
  }
  return nullptr;
}

void custom_delete_handle(FaceBlur* blur) { delete blur; }

void custom_set_custom_params(FaceBlur* blur, const char* name) {
  if (blur) blur->SetName(name);
}

void custom_set_cfg(FaceBlur* blur, const GstVideoInfo* input, const GstVideoInfo* output) {
  if (blur) blur->Configure(*input, *output);
}

void custom_query_possible_srcpad_cfgs(const CapsRange* input, CapsRange* output) {
  *output = *input;
  g_strlcpy(output->formats, "NV12", sizeof(output->formats));
}

void custom_query_possible_sinkpad_cfgs(const CapsRange* output, CapsRange* input) {
  custom_query_possible_srcpad_cfgs(output, input);
}

void custom_query_preferred_src_pad_cfg(FaceBlur*, const CapsRange* input,
                                       const CapsRange* output, CapsChoice* choice) {
  choice->width = std::max(input->min_width, output->min_width);
  choice->height = std::max(input->min_height, output->min_height);
  g_strlcpy(choice->format, "NV12", sizeof(choice->format));
}

void custom_query_buffer_alloc_mode(FaceBlur*, AllocationMode* mode) { *mode = InPlace; }

CustomStatus custom_process_buffer_inplace(FaceBlur* blur, GstBuffer* buffer) {
  return blur ? blur->Process(buffer) : Failed;
}

CustomStatus custom_process_buffer(FaceBlur*, GstBuffer*, GstBuffer*) { return Failed; }
CustomStatus custom_process_buffer_custom(FaceBlur*, GstBuffer*) { return Failed; }

}  // extern "C"
