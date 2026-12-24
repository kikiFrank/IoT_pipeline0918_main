#include "aibox/pipeline/Mot17Input.hpp"
#include "../aiboxframemeta_common/gstaiboxframemeta.h"

#include <CL/cl.h>
#include <CL/cl_ext_qcom.h>
#include <gst/allocators/gstfdmemory.h>
#include <gst/base/gstbasetransform.h>
#include <gst/gstprotection.h>
#include <gst/video/video.h>

extern "C" {
#include <gst/allocators/gstqtiallocator.h>
#include <gst/ml/gstmlpool.h>
#include <gst/ml/ml-module-utils.h>
#include <gst/utils/batch-utils.h>
#include <gst/video/video-converter-engine.h>
}

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <list>
#include <memory>

namespace {
using namespace aibox::pipeline;

GST_DEBUG_CATEGORY_STATIC(mot17_debug);
#define GST_CAT_DEFAULT mot17_debug

constexpr char kTensorCaps[] =
    "neural-network/tensors,type=(string)UINT16,dimensions=<<1,608,1088,3>>";
constexpr char kNv12Caps[] = "video/x-raw,format=(string)NV12";
constexpr char kMixedCaps[] = "application/x-aibox-frame";
constexpr char kQuantizeKernel[] = R"CLC(
__kernel void quantize(__global const uchar* rgb, __global ushort* tensor,
                       __constant const ushort* lut, int rgb_offset, int rgb_stride,
                       int tensor_offset, int image_width, int image_height) {
  int x = get_global_id(0);
  int y = get_global_id(1);
  uchar3 pixel = (uchar3)(114);
  if (x < image_width && y < image_height)
    pixel = vload3(x, rgb + rgb_offset + y * rgb_stride);
  const ushort3 result = (ushort3)(lut[pixel.x], lut[256 + pixel.y], lut[512 + pixel.z]);
  vstore3(result, y * 1088 + x, tensor + tensor_offset);
}
)CLC";

struct DmaImport {
  ~DmaImport() {
    if (buffer) clReleaseMemObject(buffer);
    if (address != MAP_FAILED) munmap(address, bytes);
    if (fd >= 0) close(fd);
  }

  bool Open(cl_context context, int source, gsize size, bool writable) {
    fd = fcntl(source, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return false;
    bytes = size;
    address = mmap(nullptr, bytes, writable ? PROT_READ | PROT_WRITE : PROT_READ,
                   MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) return false;
    cl_mem_dmabuf_host_ptr descriptor{};
    descriptor.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
    descriptor.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
    descriptor.dmabuf_filedesc = fd;
    descriptor.dmabuf_hostptr = address;
    cl_int error = CL_SUCCESS;
    buffer = clCreateBuffer(context, CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM |
                            (writable ? CL_MEM_WRITE_ONLY : CL_MEM_READ_ONLY),
                            bytes, &descriptor, &error);
    return error == CL_SUCCESS && buffer;
  }

  int fd = -1;
  gsize bytes = 0;
  void* address = MAP_FAILED;
  cl_mem buffer = nullptr;
};

struct ImportedBuffer {
  cl_mem buffer = nullptr;
  cl_int offset = 0;
  dev_t device = 0;
  ino_t inode = 0;
};

// One slot per camera on this TimeMux. Hold the caps reference to detect
// renegotiation without comparing strings or parsing caps in the hot path.
struct Geometry {
  GstCaps* caps = nullptr;
  GstVideoInfo info{};
  GstVideoRectangle region{};

  ~Geometry() { gst_clear_caps(&caps); }

  bool Configure(GstCaps* raw) {
    if (!raw) return false;
    if (raw == caps) return true;
    GstVideoInfo next{};
    if (!gst_video_info_from_caps(&next, raw) ||
        GST_VIDEO_INFO_FORMAT(&next) != GST_VIDEO_FORMAT_NV12)
      return false;
    const int width = next.width, height = next.height;
    if (width < 2 || height < 2 || width % 2 || height % 2) return false;
    const double ratio = std::min(double(kMot17Width) / width, double(kMot17Height) / height);
    const GstVideoRectangle scaled{0, 0, GST_ROUND_DOWN_2(static_cast<int>(width * ratio)),
                                         GST_ROUND_DOWN_2(static_cast<int>(height * ratio))};
    if (scaled.w == 0 || scaled.h == 0) return false;
    gst_caps_replace(&caps, raw);
    info = next;
    region = scaled;
    return true;
  }
};

struct Converter {
  ~Converter() {
    if (queue) clFinish(queue);
    imports.clear();
    if (engine) {
      gst_video_converter_engine_flush(engine);
      gst_video_converter_engine_free(engine);
    }
    if (scratch) gst_buffer_unref(scratch);
    if (output_pool) {
      gst_buffer_pool_set_active(output_pool, FALSE);
      gst_object_unref(output_pool);
    }
    if (table) clReleaseMemObject(table);
    if (kernel) clReleaseKernel(kernel);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
  }

  bool Start(GstElement* element) {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    if (clGetPlatformIDs(1, &platform, nullptr) != CL_SUCCESS ||
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr) != CL_SUCCESS)
      return false;
    cl_int error = CL_SUCCESS;
    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
    if (error != CL_SUCCESS || !context) return false;
    queue = clCreateCommandQueueWithProperties(context, device, nullptr, &error);
    if (error != CL_SUCCESS || !queue) return false;
    const char* source = kQuantizeKernel;
    cl_program program = clCreateProgramWithSource(context, 1, &source, nullptr, &error);
    if (error != CL_SUCCESS || !program) return false;
    error = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (error == CL_SUCCESS)
      kernel = clCreateKernel(program, "quantize", &error);
    else {
      char log[2048]{};
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
      GST_ERROR_OBJECT(element, "MOT17 OpenCL build failed: %s", log);
    }
    clReleaseProgram(program);
    if (error != CL_SUCCESS || !kernel) return false;

    auto lut = MakeMot17InputCodes();
    table = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                           sizeof(lut), lut.data(), &error);
    if (error != CL_SUCCESS || !table) return false;
    engine = gst_video_converter_engine_new(GST_VCE_BACKEND_GLES, nullptr);
    return engine != nullptr;
  }

  bool Configure(GstCaps* input, GstCaps* output) {
    mixed = gst_structure_has_name(gst_caps_get_structure(input, 0), kMixedCaps);
    if (!mixed && !sources[0].Configure(input)) return false;

    if (output_pool) return true;  // The tensor shape is independent of the input caps.
    if (!gst_video_info_set_format(&rgb_info, GST_VIDEO_FORMAT_RGB, kMot17Width, kMot17Height))
      return false;
    GstAllocator* allocator = gst_qti_allocator_new(GST_FD_MEMORY_FLAG_KEEP_MAPPED);
    if (!allocator) return false;
    GstMemory* memory = gst_allocator_alloc(allocator, rgb_info.size, nullptr);
    if (memory) {
      scratch = gst_buffer_new();
      gst_buffer_append_memory(scratch, memory);
    }
    if (scratch) output_pool = gst_ml_buffer_pool_new(GST_ML_BUFFER_POOL_TYPE_DMA);
    bool ok = false;
    if (output_pool) {
      auto* config = gst_buffer_pool_get_config(output_pool);
      gst_buffer_pool_config_set_params(config, output, kMot17TensorBytes, 2, 8);
      gst_buffer_pool_config_set_allocator(config, allocator, nullptr);
      gst_buffer_pool_config_add_option(config, GST_ML_BUFFER_POOL_OPTION_TENSOR_META);
      ok = gst_buffer_pool_set_config(output_pool, config) &&
           gst_buffer_pool_set_active(output_pool, TRUE);
    }
    gst_object_unref(allocator);
    if (!ok) {
      gst_clear_object(&output_pool);
      gst_clear_buffer(&scratch);
    }
    return ok;
  }

  ImportedBuffer Import(GstBuffer* buffer, gsize required, bool writable) {
    if (gst_buffer_n_memory(buffer) != 1) return {};
    auto* memory = gst_buffer_peek_memory(buffer, 0);
    if (!gst_is_fd_memory(memory)) return {};
    gsize offset = 0, capacity = 0;
    const auto available = gst_memory_get_sizes(memory, &offset, &capacity);
    if (offset > G_MAXINT || available < required || capacity < offset ||
        required > capacity - offset || (writable && offset % sizeof(std::uint16_t)))
      return {};
    const int fd = gst_fd_memory_get_fd(memory);
    struct stat identity{};
    if (fstat(fd, &identity) || !identity.st_ino) return {};
    for (auto& entry : imports) {
      if (entry.device == identity.st_dev && entry.inode == identity.st_ino &&
          entry.writable == writable && entry.memory->bytes == capacity)
        return {entry.memory->buffer, static_cast<cl_int>(offset), entry.device, entry.inode};
    }
    auto new_import = std::make_unique<DmaImport>();
    if (!new_import->Open(context, fd, capacity, writable)) return {};
    const auto handle = new_import->buffer;
    imports.push_back({identity.st_dev, identity.st_ino, writable, std::move(new_import)});
    // Entries own a duplicate FD. Keep the cache bounded across renegotiations.
    if (imports.size() > 16) imports.pop_front();
    return {handle, static_cast<cl_int>(offset), identity.st_dev, identity.st_ino};
  }

  const Geometry* Source(GstBuffer* input) {
    if (!mixed) return &sources[0];
    const auto* frame = gst_buffer_get_aibox_frame_meta(input);
    if (!frame || frame->mux_slot_id >= sources.size()) return nullptr;
    auto& source = sources[frame->mux_slot_id];
    return source.Configure(frame->source_raw_caps) ? &source : nullptr;
  }

  bool Convert(GstElement* element, GstBuffer* input, GstBuffer* output, const Geometry& source) {
    // Passing opaque/tiled layouts to the vendor engine preserves its NV12
    // import and color conversion. The OpenCL kernel sees only linear RGB8.
    GstVideoInfo frame_info = source.info;
    const auto& region = source.region;
    if (const auto* meta = gst_buffer_get_video_meta(input)) {
      if (meta->format != GST_VIDEO_FORMAT_NV12 || meta->n_planes != 2 ||
          meta->width != guint(frame_info.width) || meta->height != guint(frame_info.height))
        return false;
      for (guint i = 0; i < meta->n_planes; ++i) {
        frame_info.offset[i] = meta->offset[i];
        frame_info.stride[i] = meta->stride[i];
      }
      frame_info.size = gst_buffer_get_size(input);
    }
    if (gst_buffer_n_memory(input) == 0) return false;
    for (guint i = 0; i < gst_buffer_n_memory(input); ++i) {
      if (!gst_is_fd_memory(gst_buffer_peek_memory(input, i))) return false;
    }

    GstVideoBlit blit = GST_VCE_BLIT_INIT;
    blit.buffer = input;
    blit.info = &frame_info;
    blit.mask = GST_VCE_MASK_SOURCE | GST_VCE_MASK_DESTINATION;
    const auto width = static_cast<gfloat>(frame_info.width);
    const auto height = static_cast<gfloat>(frame_info.height);
    blit.source = {{0, 0}, {0, height}, {width, 0}, {width, height}};
    blit.destination = region;
    GstVideoComposition composition = GST_VCE_COMPOSITION_INIT;
    composition.blits = &blit;
    composition.n_blits = 1;
    composition.buffer = scratch;
    composition.info = &rgb_info;
    composition.bgfill = TRUE;
    composition.datatype = GST_VCE_DATA_TYPE_U8;
    if (!gst_video_converter_engine_compose(engine, &composition, 1, nullptr)) return false;

    const auto rgb = Import(scratch, rgb_info.size, false);
    const auto tensor = Import(output, kMot17TensorBytes, true);
    if (!rgb.buffer || !tensor.buffer ||
        gst_buffer_get_size(output) != kMot17TensorBytes || !gst_buffer_get_ml_tensor_meta(output))
      return false;
    const cl_int stride = rgb_info.stride[0];
    const cl_int out_offset = tensor.offset / sizeof(std::uint16_t);
    const auto arg = [&](cl_uint index, const auto& value) {
      return clSetKernelArg(kernel, index, sizeof(value), &value) == CL_SUCCESS;
    };
    if (!(arg(0, rgb.buffer) && arg(1, tensor.buffer) && arg(2, table) && arg(3, rgb.offset) &&
          arg(4, stride) && arg(5, out_offset) && arg(6, region.w) && arg(7, region.h)))
      return false;
    const size_t dimensions[]{kMot17Width, kMot17Height};
    cl_event done = nullptr;
    const cl_int status = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, dimensions,
                                                nullptr, 0, nullptr, &done);
    if (status != CL_SUCCESS || !done) return false;
    const bool completed = clWaitForEvents(1, &done) == CL_SUCCESS;
    clReleaseEvent(done);
    if (!completed) {
      // Keep both allocations referenced if the queue cannot prove completion.
      if (clFinish(queue) != CL_SUCCESS) {
        gst_buffer_ref(scratch);
        gst_buffer_ref(output);
      }
      return false;
    }
    GST_LOG_OBJECT(element, "MOT17 DMA-BUF device=%ju inode=%ju offset=%d",
                   static_cast<uintmax_t>(tensor.device), static_cast<uintmax_t>(tensor.inode), tensor.offset);
    return true;
  }

  struct CacheEntry {
    dev_t device;
    ino_t inode;
    bool writable;
    std::unique_ptr<DmaImport> memory;
  };
  std::list<CacheEntry> imports;
  bool mixed = false;
  std::array<Geometry, 16> sources{};
  GstVideoInfo rgb_info{};
  GstBuffer* scratch = nullptr;
  GstBufferPool* output_pool = nullptr;
  GstVideoConvEngine* engine = nullptr;
  cl_context context = nullptr;
  cl_command_queue queue = nullptr;
  cl_kernel kernel = nullptr;
  cl_mem table = nullptr;
};

struct AiboxMot17Converter {
  GstBaseTransform parent;
  Converter* converter;
};

struct AiboxMot17ConverterClass {
  GstBaseTransformClass parent;
};

G_DEFINE_TYPE(AiboxMot17Converter, aibox_mot17_converter, GST_TYPE_BASE_TRANSFORM)

Converter* State(GstBaseTransform* base) {
  return reinterpret_cast<AiboxMot17Converter*>(base)->converter;
}

gboolean Start(GstBaseTransform* base) {
  auto converter = std::make_unique<Converter>();
  if (!converter->Start(GST_ELEMENT(base))) {
    GST_ELEMENT_ERROR(base, RESOURCE, OPEN_READ_WRITE, ("Cannot initialize the MOT17 GPU converter"), (nullptr));
    return FALSE;
  }
  reinterpret_cast<AiboxMot17Converter*>(base)->converter = converter.release();
  return TRUE;
}

gboolean Stop(GstBaseTransform* base) {
  auto* self = reinterpret_cast<AiboxMot17Converter*>(base);
  delete self->converter;
  self->converter = nullptr;
  return TRUE;
}

GstCaps* TransformCaps(GstBaseTransform* base, GstPadDirection direction,
                       GstCaps*, GstCaps* filter) {
  auto* pad = direction == GST_PAD_SINK ? GST_BASE_TRANSFORM_SRC_PAD(base) : GST_BASE_TRANSFORM_SINK_PAD(base);
  auto* caps = gst_pad_get_pad_template_caps(pad);
  if (!filter) return caps;
  auto* intersect = gst_caps_intersect_full(filter, caps, GST_CAPS_INTERSECT_FIRST);
  gst_caps_unref(caps);
  return intersect;
}

gboolean SetCaps(GstBaseTransform* base, GstCaps* input, GstCaps* output) {
  return State(base) && State(base)->Configure(input, output);
}

GstFlowReturn PrepareOutput(GstBaseTransform* base, GstBuffer* input, GstBuffer** output) {
  auto* state = State(base);
  if (!state || !state->output_pool) return GST_FLOW_NOT_NEGOTIATED;
  if (GST_BUFFER_FLAG_IS_SET(input, GST_BUFFER_FLAG_GAP) && !gst_buffer_get_size(input))
    *output = gst_buffer_new();
  else {
    const auto flow = gst_buffer_pool_acquire_buffer(state->output_pool, output, nullptr);
    if (flow != GST_FLOW_OK) return flow;
  }
  gst_buffer_copy_into(*output, input,
                      static_cast<GstBufferCopyFlags>(GST_BUFFER_COPY_TIMESTAMPS | GST_BUFFER_COPY_FLAGS),
                      0, -1);
  return GST_FLOW_OK;
}

GstFlowReturn Transform(GstBaseTransform* base, GstBuffer* input, GstBuffer* output) {
  auto* state = State(base);
  const Geometry* source = state->Source(input);
  if (!source || (gst_buffer_get_size(output) && !state->Convert(GST_ELEMENT(base), input, output, *source))) {
    GST_ELEMENT_ERROR(base, STREAM, FAILED, ("MOT17 GPU conversion failed"),
                      ("Expected FD-backed NV12 and a single writable DMA tensor"));
    return GST_FLOW_ERROR;
  }
  // Each frame contains a complete one-entry sequence. The metadata mux waits
  // until the index equals the entry count before matching by timestamp.
  const auto* channel = gst_batch_channel_name(0);
  auto* batch = gst_structure_new(channel, "sequence-index", G_TYPE_UINT, 1u,
                                  "sequence-num-entries", G_TYPE_UINT, 1u,
                                  "timestamp", G_TYPE_UINT64, GST_BUFFER_PTS(input), nullptr);
  gpointer iterator = nullptr;
  while (auto* meta = gst_buffer_iterate_meta_filtered(input, &iterator, GST_PROTECTION_META_API_TYPE)) {
    const auto* upstream = reinterpret_cast<GstProtectionMeta*>(meta)->info;
    if (!gst_structure_has_name(upstream, channel)) continue;
    for (const char* field : {"stream-id", "stream-timestamp"}) {
      if (const auto* value = gst_structure_get_value(upstream, field))
        gst_structure_set_value(batch, field, value);
    }
    break;
  }
  auto region = source->region;
  gst_ml_structure_set_source_region(batch, &region);
  gst_ml_structure_set_source_dimensions(batch, kMot17Width, kMot17Height);
  gst_buffer_add_protection_meta(output, batch);
  GST_BUFFER_OFFSET(output) = 1;
  return GST_FLOW_OK;
}

gboolean Query(GstBaseTransform* base, GstPadDirection direction, GstQuery* query) {
  if (GST_QUERY_TYPE(query) == GST_QUERY_CUSTOM) {
    auto* info = gst_query_writable_structure(query);
    if (info && gst_structure_has_name(info, "ml-preprocess-information")) {
      gst_structure_set(info, "stage-id", G_TYPE_UINT, 0u, nullptr);
      gst_ml_structure_set_source_dimensions(info, kMot17Width, kMot17Height);
      return TRUE;
    }
  }
  return GST_BASE_TRANSFORM_CLASS(aibox_mot17_converter_parent_class)->query(base, direction, query);
}

void aibox_mot17_converter_class_init(AiboxMot17ConverterClass* klass) {
  auto* element = GST_ELEMENT_CLASS(klass);
  gst_element_class_set_static_metadata(element, "AIBox MOT17 GPU Converter", "Filter/Video",
      "Convert DMA-backed NV12 to a quantized MOT17 tensor on the GPU", "AIBox");
  auto* input = gst_caps_from_string(kNv12Caps);
  auto* gbm = gst_caps_from_string("video/x-raw(memory:GBM),format=(string)NV12");
  gst_caps_append(input, gbm);
  gst_caps_append(input, gst_caps_new_empty_simple(kMixedCaps));
  auto* output = gst_caps_from_string(kTensorCaps);
  gst_element_class_add_pad_template(element, gst_pad_template_new("sink", GST_PAD_SINK, GST_PAD_ALWAYS, input));
  gst_element_class_add_pad_template(element, gst_pad_template_new("src", GST_PAD_SRC, GST_PAD_ALWAYS, output));
  gst_caps_unref(input);
  gst_caps_unref(output);

  auto* transform = GST_BASE_TRANSFORM_CLASS(klass);
  transform->start = Start;
  transform->stop = Stop;
  transform->transform_caps = TransformCaps;
  transform->set_caps = SetCaps;
  transform->prepare_output_buffer = PrepareOutput;
  transform->transform = Transform;
  transform->query = Query;
}

void aibox_mot17_converter_init(AiboxMot17Converter* self) {
  self->converter = nullptr;
  gst_base_transform_set_in_place(GST_BASE_TRANSFORM(self), FALSE);
  gst_base_transform_set_gap_aware(GST_BASE_TRANSFORM(self), TRUE);
}

gboolean Register(GstPlugin* plugin) {
  GST_DEBUG_CATEGORY_INIT(mot17_debug, "aiboxmot17converter", 0, "MOT17 converter");
  return gst_element_register(plugin, "aiboxmot17converter", GST_RANK_NONE,
                              aibox_mot17_converter_get_type());
}
}  // namespace

GST_PLUGIN_DEFINE(GST_VERSION_MAJOR, GST_VERSION_MINOR, aiboxmot17converter,
                  "AIBox MOT17 GPU converter", Register, "1.0.0", "BSD",
                  "AIBox", "https://github.com/kikiFrank/IoT_pipeline0918_main")
