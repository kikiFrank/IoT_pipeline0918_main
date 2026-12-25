#pragma once
// One queue per camera, never run on the inference or RTSP publish thread.
// The existing, leaky q_face_in decouples the copy from upstream.
#define CL_TARGET_OPENCL_VERSION 200
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <CL/cl_ext_qcom.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace aibox::pipeline {
class OverlayCopyCL {
  struct Import {
    int fd = -1;
    struct stat id{};
    void* addr = MAP_FAILED;
    size_t size = 0;
    cl_mem cl = nullptr;
    cl_context owner = nullptr;
    ~Import() {
      if (cl) clReleaseMemObject(cl);
      if (addr != MAP_FAILED) munmap(addr, size);
      if (fd >= 0) close(fd);
    }
  };
  cl_context ctx_ = nullptr;
  cl_command_queue q_ = nullptr;
  static void Check(cl_int rc) {
    if (rc != CL_SUCCESS)
      throw std::runtime_error("OpenCL overlay copy error " + std::to_string(rc));
  }
  void Init() {
    cl_platform_id platform{};
    cl_device_id device{};
    Check(clGetPlatformIDs(1, &platform, nullptr));
    Check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
    cl_int rc;
    ctx_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &rc);
    Check(rc);
    q_ = clCreateCommandQueue(ctx_, device, 0, &rc);
    Check(rc);
  }

  // GstMemory owns the binding. A reference to the buffer is held by the
  // pad for both planes until completion. Never look up an import by fd.
  cl_mem Buffer(GstMemory* mem) {
    static auto key = g_quark_from_static_string("aibox-overlay-copy-cl");
    auto* obj = GST_MINI_OBJECT(mem);
    if (!gst_is_fd_memory(mem)) throw std::runtime_error("non-DMA render input");
    int fd = gst_fd_memory_get_fd(mem);
    struct stat id{};
    if (fstat(fd, &id)) throw std::runtime_error("DMA identity unavailable");
    auto* cached = static_cast<Import*>(gst_mini_object_get_qdata(obj, key));
    if (cached && cached->owner == ctx_ && cached->id.st_dev == id.st_dev &&
        cached->id.st_ino == id.st_ino && cached->size == mem->maxsize) return cached->cl;
    auto m = std::make_unique<Import>();
    m->owner = ctx_;
    m->fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    m->id = id;
    m->size = mem->maxsize;
    if (m->fd < 0 || !m->size || (id.st_size > 0 && size_t(id.st_size) < m->size))
      throw std::runtime_error("invalid copy import");
    m->addr = mmap(nullptr, m->size, PROT_READ | PROT_WRITE, MAP_SHARED, m->fd, 0);
    if (m->addr == MAP_FAILED) throw std::runtime_error("cannot map copy import");
    cl_mem_dmabuf_host_ptr desc{};
    desc.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
    desc.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
    desc.dmabuf_filedesc = m->fd;
    desc.dmabuf_hostptr = m->addr;
    cl_int rc;
    m->cl = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR |
                          CL_MEM_EXT_HOST_PTR_QCOM, m->size, &desc, &rc);
    Check(rc);
    const auto result = m->cl;
    gst_mini_object_set_qdata(obj, key, m.release(), [](gpointer p) { delete static_cast<Import*>(p); });
    return result;
  }

 public:
  OverlayCopyCL() = default;
  OverlayCopyCL(const OverlayCopyCL&) = delete;
  OverlayCopyCL& operator=(const OverlayCopyCL&) = delete;
  ~OverlayCopyCL() {
    if (q_) clReleaseCommandQueue(q_);
    if (ctx_) clReleaseContext(ctx_);
  }
  void Run(GstBuffer* src, GstBuffer* dst, const GstVideoInfo& fmt, guint pitch, gsize uv) {
    if (!q_) Init();
    const auto* meta = gst_buffer_get_video_meta(src);
    const size_t width = fmt.width, height = fmt.height;
    if (meta && (meta->n_planes != 2 || meta->format != GST_VIDEO_FORMAT_NV12 ||
                 meta->width != width || meta->height != height))
      throw std::runtime_error("bad copy input layout");
    const auto out = Buffer(gst_buffer_peek_memory(dst, 0));
    cl_event done = nullptr;
    try {
      for (unsigned p = 0; p < 2; ++p) {
        const auto stride = meta ? meta->stride[p] : fmt.stride[p];
        const auto off = meta ? meta->offset[p] : fmt.offset[p];
        guint index, n;
        gsize skip;
        const size_t rows = p ? height/2 : height;
        if (stride < int(width) || !gst_buffer_find_memory(src, off, (rows-1)*stride+width,
                                                           &index, &n, &skip) || n != 1)
          throw std::runtime_error("invalid copy plane");
        auto* mem = gst_buffer_peek_memory(src, index);
        const size_t base = mem->offset + skip;
        const size_t from[] = {base % stride, base / stride, 0};
        const size_t to[] = {0, p ? uv / pitch : 0, 0};
        const size_t region[] = {width, rows, 1};
        if (from[0]+width > size_t(stride)) throw std::runtime_error("unsupported sub-plane");
        Check(clEnqueueCopyBufferRect(q_, Buffer(mem), out, from, to, region,
                                      stride, 0, pitch, 0, 0, nullptr, p ? &done : nullptr));
      }
      // Only on q_face_in's worker. Both DMA buffers remain alive until
      // the last write is complete, before handing off to another CL context.
      Check(clWaitForEvents(1, &done));
      clReleaseEvent(done);
    } catch (...) {
      clFinish(q_);
      if (done) clReleaseEvent(done);
      throw;
    }
  }
};
}  // namespace aibox::pipeline
