#include "kernel_source.hpp"
#include "aibox/pipeline/PpeTracking.hpp"

#include <CL/cl.h>
#include <CL/cl_ext_qcom.h>
#include <gst/allocators/gstfdmemory.h>
#include <gst/video/video.h>
#include <sys/mman.h>

#include <algorithm>
#include <memory>
#include <vector>

namespace {

// Qualcomm QIM SDK qtivideotemplate-defs.h ABI, as used by aibox_faceblur.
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

constexpr int kDigitWidth = 5;
constexpr int kDigitHeight = 7;
constexpr int kDigitAdvance = kDigitWidth + 1;
constexpr int kOutline = 1;
constexpr int kPadding = 2;

struct Label {
  cl_int4 geometry;  // x, y, pixel scale, digit count
  cl_ulong digits;   // first digit is in the least-significant four bits
};

struct ImportedMemory {
  void* address = MAP_FAILED;
  size_t size = 0;
  cl_mem gpu = nullptr;

  ~ImportedMemory() {
    if (gpu) clReleaseMemObject(gpu);
    if (address != MAP_FAILED) munmap(address, size);
  }

  ImportedMemory() = default;
  ImportedMemory(const ImportedMemory&) = delete;
  ImportedMemory& operator=(const ImportedMemory&) = delete;
};

void Check(cl_int status) {
  if (status != CL_SUCCESS) throw status;
}

class TrackIdOverlay {
 public:
  ~TrackIdOverlay() {
    if (kernel_) clReleaseKernel(kernel_);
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

    cl_int status = CL_SUCCESS;
    context_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    Check(status);
    queue_ = clCreateCommandQueue(context_, device, 0, &status);
    Check(status);
    const char* source = kTrackIdKernelSource;
    program_ = clCreateProgramWithSource(context_, 1, &source, nullptr, &status);
    Check(status);
    status = clBuildProgram(program_, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (status != CL_SUCCESS) {
      char log[4096] = {};
      clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
      g_printerr("[TRACK_ID_OVERLAY_GPU_ERROR] OpenCL build status=%d %s\n", status, log);
      Check(status);
    }
    kernel_ = clCreateKernel(program_, "draw_track_id", &status);
    Check(status);
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_), device_, nullptr);
  }

  void Configure(const GstVideoInfo& input, const GstVideoInfo& output) {
    info_ = input;
    configured_ = GST_VIDEO_INFO_FORMAT(&input) == GST_VIDEO_FORMAT_NV12 &&
        GST_VIDEO_INFO_FORMAT(&output) == GST_VIDEO_FORMAT_NV12 &&
        input.width > 0 && input.height > 0 &&
        input.width == output.width && input.height == output.height;
  }

  void SetName(const char* name) {
    g_strlcpy(name_, name ? name : "trackid", sizeof(name_));
  }

  CustomStatus Process(GstBuffer* buffer) {
    if (!configured_ || !kernel_) return Ok;
    try {
      CollectLabels(buffer);
      if (labels_.empty()) return Ok;

      Draw(buffer);
      if (!reported_render_) {
        g_printerr("[TRACK_ID_OVERLAY_GPU] source=box-person-id,box-temporary-id group=%s labels=%zu device=%s\n",
                   name_, labels_.size(), device_);
        reported_render_ = true;
      }
      return Ok;
    } catch (cl_int status) {
      if (!reported_error_) {
        g_printerr("[TRACK_ID_OVERLAY_GPU_ERROR] group=%s process_status=%d\n", name_, status);
      }
    } catch (...) {
      if (!reported_error_) {
        g_printerr("[TRACK_ID_OVERLAY_GPU_ERROR] group=%s cannot render track IDs\n", name_);
      }
    }
    reported_error_ = true;
    return Ok;
  }

 private:
  void CollectLabels(GstBuffer* buffer) {
    labels_.clear();
    const auto human = g_quark_from_static_string("human");
    const auto gesture = g_quark_from_static_string("gesture");
    const auto width = static_cast<guint>(info_.width);
    const auto height = static_cast<guint>(info_.height);
    const int desired_scale = std::clamp(info_.height / 270, 2, 4);
    gpointer state = nullptr;
    while (auto* meta = gst_buffer_iterate_meta_filtered(
               buffer, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
      auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(meta);
      if ((roi->roi_type != human && roi->roi_type != gesture) ||
          roi->x >= width || roi->y >= height) continue;
      const auto* tracking = gst_video_region_of_interest_meta_get_param(
          roi, aibox::pipeline::kPpeTrackRoiParam);
      auto id = aibox::pipeline::DisplayPersonId(tracking);
      const bool temporary = !id;
      if (temporary) id = aibox::pipeline::DisplayTemporaryId(tracking);
      // Packed glyphs use four bits each, including the optional T prefix.
      if (!id || id >= 10'000'000'000'000'000ULL) continue;

      cl_ulong digits = 0;
      int count = 0;
      do {
        digits = (digits << 4) | (id % 10);
        ++count;
        id /= 10;
      } while (id != 0);
      if (temporary) {
        digits = (digits << 4) | 10;
        ++count;
      }

      const int available_width = std::min(roi->w, width - roi->x);
      const int available_height = std::min(roi->h, height - roi->y);
      const int margins = 2 * (kPadding + kOutline);
      const int scale = std::min({desired_scale,
          (available_width - margins) / (count * kDigitAdvance - 1),
          (available_height - margins) / kDigitHeight});
      if (scale < 1) continue;
      const cl_int x = static_cast<cl_int>(roi->x) + kPadding;
      // Below the detector captions, near the upper third of the person box.
      const int shift = std::min(available_height / 3, available_height -
                                scale * kDigitHeight - kPadding - kOutline);
      const cl_int y = static_cast<cl_int>(roi->y) + std::max(kPadding, shift);
      labels_.push_back({{{x, y, scale, count}}, digits});
    }
  }

  cl_int2 ImportLuma(GstBuffer* buffer, ImportedMemory& luma) const {
    const GstVideoMeta* meta = gst_buffer_get_video_meta(buffer);
    if (meta && (meta->format != GST_VIDEO_FORMAT_NV12 || meta->n_planes != 2 ||
                 meta->width != static_cast<guint>(info_.width) ||
                 meta->height != static_cast<guint>(info_.height)))
      throw static_cast<cl_int>(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
    const size_t offset = meta ? meta->offset[0] : info_.offset[0];
    const int stride = meta ? meta->stride[0] : info_.stride[0];
    if (stride < info_.width) throw static_cast<cl_int>(CL_INVALID_VALUE);
    const size_t extent = size_t(info_.height - 1) * stride + info_.width;
    guint index = 0, count = 0;
    gsize skip = 0;
    if (!gst_buffer_find_memory(buffer, offset, extent, &index, &count, &skip) || count != 1)
      throw static_cast<cl_int>(CL_INVALID_BUFFER_SIZE);

    auto* memory = gst_buffer_peek_memory(buffer, index);
    if (!gst_is_fd_memory(memory) || GST_MEMORY_IS_READONLY(memory))
      throw static_cast<cl_int>(CL_INVALID_HOST_PTR);
    const int fd = gst_fd_memory_get_fd(memory);
    gsize base = 0, maximum = 0;
    gst_memory_get_sizes(memory, &base, &maximum);
    if (maximum > G_MAXINT || base > maximum || skip > maximum - base ||
        extent > maximum - base - skip) throw static_cast<cl_int>(CL_INVALID_BUFFER_SIZE);

    luma.size = maximum;
    luma.address = mmap(nullptr, maximum, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (luma.address == MAP_FAILED) throw static_cast<cl_int>(CL_MAP_FAILURE);

    cl_mem_dmabuf_host_ptr descriptor{};
    descriptor.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
    descriptor.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
    descriptor.dmabuf_filedesc = fd;
    descriptor.dmabuf_hostptr = luma.address;
    cl_int status = CL_SUCCESS;
    luma.gpu = clCreateBuffer(context_, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR |
                            CL_MEM_EXT_HOST_PTR_QCOM, maximum, &descriptor, &status);
    Check(status);
    return {{static_cast<cl_int>(base + skip), stride}};
  }

  void Draw(GstBuffer* buffer) {
    ImportedMemory luma;
    const auto layout = ImportLuma(buffer, luma);
    Check(clSetKernelArg(kernel_, 0, sizeof(luma.gpu), &luma.gpu));
    Check(clSetKernelArg(kernel_, 1, sizeof(layout), &layout));
    try {
      // The in-order queue serializes labels whose boxes overlap.
      for (const auto& label : labels_) {
        const int scale = label.geometry.s[2];
        const int count = label.geometry.s[3];
        const size_t work[] = {
            static_cast<size_t>((count * kDigitAdvance - 1) * scale + 2 * kOutline),
            static_cast<size_t>(kDigitHeight * scale + 2 * kOutline),
        };
        Check(clSetKernelArg(kernel_, 2, sizeof(label.geometry), &label.geometry));
        Check(clSetKernelArg(kernel_, 3, sizeof(label.digits), &label.digits));
        Check(clEnqueueNDRangeKernel(queue_, kernel_, 2, nullptr, work, nullptr, 0, nullptr, nullptr));
      }
      // Keep the imported address and its GstBuffer alive until all writes finish.
      Check(clFinish(queue_));
    } catch (...) {
      clFinish(queue_);
      throw;
    }
  }

  GstVideoInfo info_{};
  bool configured_ = false;
  bool reported_render_ = false;
  bool reported_error_ = false;
  char name_[128] = "trackid";
  char device_[128] = {};
  cl_context context_ = nullptr;
  cl_command_queue queue_ = nullptr;
  cl_program program_ = nullptr;
  cl_kernel kernel_ = nullptr;
  std::vector<Label> labels_;
};

}  // namespace

extern "C" {

TrackIdOverlay* custom_create_handle(Callbacks* callbacks, void*) {
  if (!callbacks) return nullptr;
  std::unique_ptr<TrackIdOverlay> overlay;
  try {
    overlay = std::make_unique<TrackIdOverlay>();
    overlay->Init();
  } catch (cl_int status) {
    g_printerr("[TRACK_ID_OVERLAY_GPU_ERROR] OpenCL init status=%d\n", status);
  } catch (...) {
    g_printerr("[TRACK_ID_OVERLAY_GPU_ERROR] cannot initialize track ID overlay\n");
  }
  return overlay.release();
}

void custom_delete_handle(TrackIdOverlay* overlay) { delete overlay; }

void custom_set_custom_params(TrackIdOverlay* overlay, const char* name) {
  if (overlay) overlay->SetName(name);
}

void custom_set_cfg(TrackIdOverlay* overlay, const GstVideoInfo* input, const GstVideoInfo* output) {
  if (overlay) overlay->Configure(*input, *output);
}

void custom_query_possible_srcpad_cfgs(const CapsRange* input, CapsRange* output) {
  *output = *input;
  g_strlcpy(output->formats, "NV12", sizeof(output->formats));
}

void custom_query_possible_sinkpad_cfgs(const CapsRange* output, CapsRange* input) {
  custom_query_possible_srcpad_cfgs(output, input);
}

void custom_query_preferred_src_pad_cfg(TrackIdOverlay*, const CapsRange* input,
                                       const CapsRange* output, CapsChoice* choice) {
  choice->width = std::max(input->min_width, output->min_width);
  choice->height = std::max(input->min_height, output->min_height);
  g_strlcpy(choice->format, "NV12", sizeof(choice->format));
}

void custom_query_buffer_alloc_mode(TrackIdOverlay*, AllocationMode* mode) { *mode = InPlace; }

CustomStatus custom_process_buffer_inplace(TrackIdOverlay* overlay, GstBuffer* buffer) {
  return overlay ? overlay->Process(buffer) : Failed;
}

CustomStatus custom_process_buffer(TrackIdOverlay*, GstBuffer*, GstBuffer*) { return Failed; }
CustomStatus custom_process_buffer_custom(TrackIdOverlay*, GstBuffer*) { return Failed; }

}  // extern "C"
