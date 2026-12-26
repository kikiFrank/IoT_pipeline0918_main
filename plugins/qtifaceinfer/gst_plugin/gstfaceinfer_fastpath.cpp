#include "../async/atlas_scheduler.hpp"
#include <unordered_map>
/// @file gstfaceinfer_fastpath.cpp
/// @brief qtifaceinfer FAST path: transform_ip + worker fn + copy + attach + hb.
///
/// transform_ip NEVER blocks on inference:
///   read (camera_id, frame_id, PTS) -> acquire face-owned pool slot
///   -> bounded row-by-row DMA copy (decoder fd: CPU READ sync, slot fd:
///      CPU WRITE sync; BOTH guards surround the memcpy only, never vendor
///      calls) -> commit into the per-camera capacity-1 mailbox (re-checks
///      the five-flag accepting state + generations + slot state under the
///      state lock) -> attach the LATEST valid result (GstFaceResultStateMeta
///      + GstFaceDetectionMeta for VALID_FACES) -> return immediately.
///
/// Fail-closed: STALE/UNAVAILABLE results make the overlay probe paint a
/// full-frame white mask. Worker inference failures NEVER raise fatal errors
/// (WARNING + UNAVAILABLE only); only genuine main-chain errors (exceptions
/// inside transform_ip itself) go GST_ELEMENT_ERROR + GST_FLOW_ERROR.

#include "gstfaceinfer.h"
#include "../async/measured_masks.hpp"
#include "gstfaceinfer_priv.h"
#include "gstfacedetectionmeta.h"
#include "gstfaceresultstatemeta.h"
#include "gstaiboxframemeta.h"

#include "../async/frame_layout.hpp"
#include "../mem_management/dma_sync_guard.hpp"
#include "aibox/face/DetectedFrameView.hpp"
#include "FacePrecheck.hpp"
#include "aibox/util/TimingStats.hpp"
#include "PersonRoi.hpp"

#include <gst/allocators/gstfdmemory.h>
#include <gst/video/video.h>

#include <linux/dma-buf.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Optional test-only geometry trace. Join by camera and original frame id,
// never by arrival time. No video, facial features or crops are logged.
static bool audit_enabled ()
{
    static const bool enabled = g_strcmp0 (g_getenv ("AIBOX_FACE_ATLAS_AUDIT"), "1") == 0;
    return enabled;
}

template<class Boxes>
static void
audit_boxes (const char *kind, const std::string &camera, guint64 frame,
             const Boxes &boxes)
{
    if (!audit_enabled ()) return;
    std::string line;
    for (const auto &b : boxes)
        line += " " + std::to_string (int (b.x1)) + "," + std::to_string (int (b.y1)) +
                "," + std::to_string (int (std::ceil (b.x2))) + "," +
                std::to_string (int (std::ceil (b.y2)));
    g_printerr ("[FACE_AUDIT] %s %s %" G_GUINT64_FORMAT "%s\n",
                kind, camera.c_str (), frame, line.c_str ());
}

#define FACE_HB_INTERVAL_US (5 * G_TIME_SPAN_SECOND)

namespace {
bool borrow_enabled () {
    static const bool enabled = g_strcmp0 (g_getenv ("AIBOX_SCRFD_BORROW"), "1") == 0;
    return enabled;
}

// The upstream probe has already made an independent render surface.
// Holding a GstBuffer ref alone would NOT protect against in-place blur.
bool immutable_layout (GstFaceInfer *self, GstBuffer *source, GstBuffer *render,
                       const std::string& camera, guint64 id,
                       face_infer::FramePlaneInfo& plane) {
    auto *backend = self->priv->backend.get ();
    const char* socket = g_getenv ("AIBOX_ADAFACE_SOCKET");
    if (!source || self->priv->borrow_disabled.load () ||
        backend->processor->HasArcFace () || backend->adaface_inline ||
        (socket && *socket) ||
        g_signal_has_handler_pending (self, g_signal_lookup ("detected-frame",
            G_OBJECT_TYPE (self)), 0, TRUE)) return false;
    auto *fm = gst_buffer_get_aibox_frame_meta (source);
    if (!fm || !fm->camera_id || camera != fm->camera_id || id != fm->frame_id ||
        GST_BUFFER_PTS (source) != GST_BUFFER_PTS (render) ||
        gst_buffer_n_memory (source) != 1 || gst_buffer_n_memory (render) != 1)
        return false;
    auto *src = gst_buffer_peek_memory (source, 0);
    auto *dst = gst_buffer_peek_memory (render, 0);
    if (!gst_is_fd_memory (src) || !gst_is_fd_memory (dst)) return false;
    const int fd = gst_fd_memory_get_fd (src);
    struct stat in{}, out{};
    if (fstat (fd, &in) || fstat (gst_fd_memory_get_fd (dst), &out) ||
        (in.st_dev == out.st_dev && in.st_ino == out.st_ino)) return false;
    gsize base = 0;
    const gsize bytes = gst_memory_get_sizes (src, &base, nullptr);
    if (!bytes || base > G_MAXUINT32 || bytes > G_MAXUINT32 - base ||
        (in.st_size > 0 && base + bytes > static_cast<guint64> (in.st_size))) return false;
    const auto& info = self->priv->vinfo;
    const auto *meta = gst_buffer_get_video_meta (source);
    const auto width = static_cast<guint> (GST_VIDEO_INFO_WIDTH (&info));
    const auto height = static_cast<guint> (GST_VIDEO_INFO_HEIGHT (&info));
    if (GST_VIDEO_INFO_FORMAT (&info) != GST_VIDEO_FORMAT_NV12 || (width | height) % 2 ||
        (meta && (meta->format != GST_VIDEO_FORMAT_NV12 || meta->n_planes != 2 ||
                  meta->width != width || meta->height != height))) return false;
    const auto *offsets = meta ? meta->offset : info.offset;
    const auto *strides = meta ? meta->stride : info.stride;
    if (strides[0] <= 0 || strides[1] <= 0 || offsets[0] >= bytes || offsets[1] >= bytes ||
        offsets[1] < offsets[0] + guint64(strides[0]) * height) return false;
    const face_async::FrameLayout layout{width, height, offsets[0], guint(strides[0]),
                                         offsets[1], guint(strides[1]), bytes};
    if (!face_async::validate_frame_layout (layout, bytes)) return false;
    plane.fd = fd;
    plane.frame_len = guint32(base + bytes);
    plane.y_offset = guint32(base + offsets[0]);
    plane.uv_offset = guint32(base + offsets[1]);
    plane.y_stride = guint32(strides[0]);
    plane.uv_stride = guint32(strides[1]);
    plane.width = width;
    plane.height = height;
    return true;
}

// One read-only import per backing GstMemory. The lease owns no references
// to the GstMemory, decoder, or pipeline. Its private fd (not the fd number
// as an identity) keeps mmap valid even during the allocator's teardown.
struct ReadOnlyImport {
    std::shared_ptr<face_infer::OpenClLoader> api;
    std::shared_ptr<std::atomic<guint64>> live;
    cl_context context = nullptr;
    dev_t device{};
    ino_t inode{};
    int fd = -1;
    void *address = MAP_FAILED;
    size_t bytes = 0;
    cl_mem mem = nullptr;

    ReadOnlyImport () = default;
    ReadOnlyImport (const ReadOnlyImport&) = delete;
    ReadOnlyImport& operator= (const ReadOnlyImport&) = delete;
    ~ReadOnlyImport () {
        if (mem) api->ReleaseMemObject (mem);
        if (address != MAP_FAILED) munmap (address, bytes);
        if (fd >= 0) close (fd);
        if (live) --*live;
    }
    bool matches (cl_context ctx, const struct stat& st, size_t length) const {
        return context == ctx && device == st.st_dev && inode == st.st_ino &&
               bytes == length;
    }
    bool open (cl_context ctx, const face_infer::FramePlaneInfo& plane,
               const struct stat& st) {
        context = ctx;
        device = st.st_dev;
        inode = st.st_ino;
        api = face_infer::OpenClLoader::Get ();
        if (!api || !context) return false;
        bytes = plane.frame_len;
        fd = fcntl (plane.fd, F_DUPFD_CLOEXEC, 0);
        struct stat check{};
        if (fd < 0 || fstat (fd, &check) || !matches (ctx, check, bytes)) return false;
        address = mmap (nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (address == MAP_FAILED) return false;
        cl_mem_ion_host_ptr ion{};
        ion.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
        ion.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
        ion.ion_hostptr = address;
        ion.ion_filedesc = fd;
        cl_int rc = CL_SUCCESS;
        mem = api->CreateBuffer (context, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR |
            CL_MEM_EXT_HOST_PTR_QCOM, bytes, &ion, &rc);
        return mem && rc == CL_SUCCESS;
    }
};

using ImportLease = std::shared_ptr<ReadOnlyImport>;
void destroy_import (gpointer data) {
    delete static_cast<ImportLease*> (data);
}

// A decoder memory's qdata finalizer can run after the plugin is unloaded.
// Keep the callback code mapped on Linux. No pipeline, pool or CL objects
// are attached to this module handle.
bool keep_finalizer_mapped () {
    Dl_info info{};
    if (!dladdr (reinterpret_cast<void*> (&destroy_import), &info) || !info.dli_fname)
        return false;
    void* handle = dlopen (info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
    if (!handle) return false;
    dlclose (handle);
    return true;
}

ImportLease borrow_import (FaceBackend *backend, GstBuffer *source,
                           const face_infer::FramePlaneInfo& plane) {
    static const bool safe = keep_finalizer_mapped ();
    static const GQuark key = g_quark_from_static_string ("aibox-scrfd-dma-import-v1");
    static std::mutex lookup;
    if (!safe || gst_buffer_n_memory (source) != 1) return {};
    auto *owner = gst_buffer_peek_memory (source, 0);
    while (owner->parent) owner = owner->parent;
    struct stat st{};
    if (fstat (plane.fd, &st)) return {};
    auto *ctx = backend->processor->GetContext ();
    auto *object = GST_MINI_OBJECT (owner);
    {
        std::lock_guard<std::mutex> lock (lookup);
        auto *old = static_cast<ImportLease*> (gst_mini_object_get_qdata (object, key));
        if (old && (*old)->matches (ctx, st, plane.frame_len)) {
            ++backend->borrow_cache_hits;
            return *old;
        }
    }
    ++backend->borrow_cache_misses;
    auto fresh = std::make_shared<ReadOnlyImport> ();
    if (!fresh->open (ctx, plane, st)) return {};
    fresh->live = backend->borrow_cache_live;
    ++*fresh->live;
    // Concurrent context switches may replace one entry. Keep the previous
    // lease until unlock and let any in-flight invocation retain its own ref.
    // No vendor call runs under the lookup mutex.
    ImportLease previous;
    {
        std::lock_guard<std::mutex> lock (lookup);
        auto *old = static_cast<ImportLease*> (gst_mini_object_get_qdata (object, key));
        if (old) {
            previous = *old;
            if (previous->matches (ctx, st, plane.frame_len)) return previous;
            ++backend->borrow_cache_replaced;
        }
        gst_mini_object_set_qdata (object, key, new ImportLease (fresh), destroy_import);
    }
    return fresh;
}
} // namespace

/* ------------------------------------------------------------------ */
/* Main-chain fail-closed (transform_ip internal errors ONLY)          */
/* ------------------------------------------------------------------ */
GstFlowReturn
gst_face_infer_fail_closed (GstFaceInfer *self, const char *why)
{
    auto *priv = self->priv->backend.get ();
    if (priv) priv->n_err++;
    GST_ELEMENT_ERROR (self, STREAM, FAILED, ("%s", why),
        ("qtifaceinfer fail-closed"));
    fprintf (stderr, "[faceinfer] FAIL_CLOSED %s\n", why);
    return GST_FLOW_ERROR;
}

/* ------------------------------------------------------------------ */
/* Worker: the ONLY place blocking vendor calls run                    */
/* ------------------------------------------------------------------ */
static void
emit_face_sample (GObject* source, const face_async::TaskRecord& task,
    const GstFaceDetectionEntry& face, const aibox::adaface::InlineAdaFace::ScoredResult& result,
    guint track_id, guint64 track_epoch, double geometry)
{
    if (!result.aligned_bgr || !std::isfinite (result.quality)) return;
    const guint signal = g_signal_lookup ("face-sample", G_OBJECT_TYPE (source));
    if (!signal || !g_signal_has_handler_pending (source, signal, 0, FALSE)) return;

    constexpr gsize bytes = aibox::adaface::kTensorBytes / sizeof (uint16_t);
    auto* pixels = static_cast<guint8*> (g_malloc (bytes));
    std::transform (result.aligned_bgr, result.aligned_bgr + bytes, pixels, aibox::adaface::BgrPixel);
    GBytes* crop = g_bytes_new_take (pixels, bytes);
    GBytes* embedding = g_bytes_new (result.embedding.data (), result.embedding.size () * sizeof (float));
    GstStructure* sample = gst_structure_new ("face-sample",
        "camera_id", G_TYPE_STRING, task.camera_id.c_str (),
        "frame_id", G_TYPE_UINT64, static_cast<guint64> (task.det_frame_id),
        "pts_ns", G_TYPE_UINT64, static_cast<guint64> (task.pts_ns),
        "caps_gen", G_TYPE_UINT64, static_cast<guint64> (task.caps_gen),
        "stream_gen", G_TYPE_UINT64, static_cast<guint64> (task.stream_gen),
        "frame_width", G_TYPE_UINT, task.width, "frame_height", G_TYPE_UINT, task.height,
        "track_id", G_TYPE_UINT, track_id,
        "track_epoch", G_TYPE_UINT64, track_epoch,
        "face_index", G_TYPE_UINT, result.request.face_index,
        "x1", G_TYPE_DOUBLE, static_cast<double> (face.x1),
        "y1", G_TYPE_DOUBLE, static_cast<double> (face.y1),
        "x2", G_TYPE_DOUBLE, static_cast<double> (face.x2),
        "y2", G_TYPE_DOUBLE, static_cast<double> (face.y2),
        "score", G_TYPE_DOUBLE, static_cast<double> (face.score),
        "quality", G_TYPE_DOUBLE, static_cast<double> (result.quality),
        "geometry", G_TYPE_DOUBLE, geometry,
        "aligned_bgr", G_TYPE_BYTES, crop, "embedding", G_TYPE_BYTES, embedding, nullptr);
    g_bytes_unref (crop);
    g_bytes_unref (embedding);
    if (sample) {
        g_signal_emit (source, signal, 0, sample);
        gst_structure_free (sample);
    }
}

static std::vector<face_infer::FaceResult>
detect_person_roi (GstFaceInfer* self, FaceBackend* backend, const face_async::TaskRecord& task, cl_mem nv12,
    const face_infer::FramePlaneInfo& plane, guint& track_id, guint64& track_epoch, bool& face_only)
{
    const guint signal = g_signal_lookup ("person-roi", G_OBJECT_TYPE (self));
    if (!signal || !g_signal_has_handler_pending (self, signal, 0, FALSE)) return {};
    const std::unique_ptr<GstStructure, decltype(&gst_structure_free)> request (
        gst_structure_new ("person-roi", "camera_id", G_TYPE_STRING, task.camera_id.c_str (),
            "frame_id", G_TYPE_UINT64, static_cast<guint64> (task.det_frame_id),
            "pts_ns", G_TYPE_UINT64, static_cast<guint64> (task.pts_ns),
            "frame_width", G_TYPE_UINT, task.width, "frame_height", G_TYPE_UINT, task.height, nullptr),
        gst_structure_free);
    if (!request) return {};
    g_signal_emit (self, signal, 0, request.get ());
    gboolean unassociated = FALSE;
    if (gst_structure_get_boolean (request.get (), "face_only", &unassociated) && unassociated) {
        face_only = gst_structure_get_uint64 (request.get (), "track_epoch", &track_epoch);
        return {};
    }
    aibox::adaface::PersonRoi roi;
    if (!gst_structure_get_uint (request.get (), "track_id", &roi.track_id) ||
        !gst_structure_get_uint64 (request.get (), "track_epoch", &track_epoch) ||
        !gst_structure_get_uint (request.get (), "x", &roi.x) ||
        !gst_structure_get_uint (request.get (), "y", &roi.y) ||
        !gst_structure_get_uint (request.get (), "width", &roi.width) ||
        !gst_structure_get_uint (request.get (), "height", &roi.height)) return {};
    const auto view = roi.View (plane);
    if (!view) return {};
    auto faces = backend->processor->ProcessFrame (nv12, *view);
    // Two faces inside one person region have no unambiguous owner.
    if (faces.size () != 1) return {};
    roi.Restore (faces.front ().det);
    track_id = roi.track_id;
    return faces;
}

static void
emit_adaface_metadata (GObject* source, const face_async::TaskRecord& task,
    GstFaceDetectionEntry face, const aibox::adaface::Result& result)
{
    const std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> buffer(
        gst_buffer_new (), gst_buffer_unref);
    if (!buffer) return;
    GST_BUFFER_PTS (buffer.get ()) = task.pts_ns;
    // The payload carries one face. Its index in SCRFD's original face list
    // travels in OFFSET so it stays available even when no video is retained.
    GST_BUFFER_OFFSET (buffer.get ()) = result.request.face_index;
    if (!gst_buffer_add_aibox_frame_meta (buffer.get (), task.camera_id.c_str (),
        task.det_frame_id, "", "", 0, task.pts_ns)) return;
    auto* state = gst_buffer_add_face_result_state_meta (buffer.get ());
    auto* detections = gst_buffer_add_face_detection_meta (buffer.get ());
    if (!state || !detections) return;
    state->abi_version = FACE_RESULT_STATE_META_ABI_VERSION;
    state->struct_size = sizeof (*state);
    state->result_status = FACE_RESULT_STATE_VALID_FACES;
    state->detection_frame_id = task.det_frame_id;
    state->applied_video_frame_id = task.det_frame_id;
    state->caps_gen = task.caps_gen;
    state->stream_gen = task.stream_gen;
    state->frame_width = task.width;
    state->frame_height = task.height;
    state->result_age_ms = static_cast<guint32> (
        std::max<gint64> (0, g_get_monotonic_time () - task.sample_mono_us) / 1000);
    face.has_embedding = TRUE;
    std::copy (result.embedding.begin (), result.embedding.end (), face.embedding);
    detections->n_faces = 1;
    detections->faces[0] = face;
    g_signal_emit_by_name (source, "adaface-metadata", buffer.get ());
}

static std::vector<face_async::FaceBox>
face_infer_fn (const face_async::TaskRecord &task, void *user_data)
{
    auto *priv = static_cast<FaceBackend*> (user_data);
    std::vector<face_async::FaceBox> out;
    if (!priv || !priv->processor || !priv->processor_initialized)
        throw std::runtime_error ("Face processor is unavailable");
    if (task.slot_idx >= priv->slots.size ())
        throw std::runtime_error ("Face input slot is unavailable");

    const auto weak_source = priv->slot_sources[task.slot_idx];
    const std::unique_ptr<void, decltype(&g_object_unref)> source_ref (
        g_weak_ref_get (weak_source.get ()), g_object_unref);
    if (!source_ref || !task.current ()) return {};
    auto *self = GST_FACE_INFER (source_ref.get ());
    face_infer::DmaBuffer &slot = *priv->slots[task.slot_idx];
    const face_infer::FramePlaneInfo &plane = priv->slot_planes[task.slot_idx];
    ImportLease input;
    if (task.immutable_input) {
        const auto started = g_get_monotonic_time ();
        input = borrow_import (priv, static_cast<GstBuffer*> (task.immutable_input.get ()), plane);
        if (!input) {
            ++priv->borrow_failed;
            if (!self->priv->borrow_disabled.exchange (true))
                GST_WARNING_OBJECT (self, "SCRFD DMA import failed for %s; using owned inputs next frame",
                                    task.camera_id.c_str ());
            throw std::runtime_error ("SCRFD read-only DMA import failed");
        }
        priv->borrow_import_us += g_get_monotonic_time () - started;
        if (++priv->borrow_imported == 1) {
            struct stat st{};
            fstat (plane.fd, &st);
            g_printerr ("[SCRFD_BORROW] group=%s camera=%s frame=%" G_GUINT64_FORMAT
                        " pts=%" G_GUINT64_FORMAT " fd=%d inode=%" G_GUINT64_FORMAT
                        " y=%u/%u uv=%u/%u size=%u\n", priv->shared_group.c_str (),
                        task.camera_id.c_str (), guint64(task.det_frame_id), guint64(task.pts_ns),
                        plane.fd, guint64(st.st_ino), plane.y_offset, plane.y_stride,
                        plane.uv_offset, plane.uv_stride, plane.frame_len);
        }
    }
    const cl_mem nv12_cl = input ? input->mem : slot.cl_mem_handle ();
    if (!nv12_cl)
        throw std::runtime_error ("Face input has no OpenCL buffer");

    const gint64 t0 = g_get_monotonic_time ();
    /* clFinish / graphExecute / DmaSync+memcpy / SCRFD decode all run here */
    // The legacy non-atlas mode is explicitly full-frame. Atlas mode never
    // treats missing people as a reason to run an additional detector.
    const bool atlas = aibox::face::privacy::Enabled ();
    if (atlas && task.people.empty ()) return {};
    struct LocalState {
        face_async::AtlasScheduler scheduler;
        gint64 refresh = 0;
        bool lost = false;
    };
    static thread_local std::unordered_map<std::string, LocalState> cameras;
    static const auto number = [](const char* name) {
        const char* value = g_getenv (name);
        return value ? std::atoi (value) : 0;
    };
    static const int fallback = number ("AIBOX_FACE_FULL_MS");
    LocalState* history = nullptr;
    bool full = !atlas;
    if (atlas && (audit_enabled () || fallback)) {
        if (cameras.size () >= face_async::kMaxCameras && !cameras.count (task.camera_id))
            cameras.clear ();
        history = &cameras[task.camera_id];
        if (history->scheduler.begin (task)) {
            history->refresh = 0;
            history->lost = false;
        }
        const auto elapsed = task.sample_mono_us - history->refresh;
        full = (fallback > 0 && elapsed >= 1000LL * fallback) ||
               (fallback == -1 && history->lost && elapsed >= 300000);
    }
    auto faces = full ? priv->processor->ProcessFrame (nv12_cl, plane)
                      : priv->processor->ProcessAtlas (nv12_cl, plane, task.people);
    if (full && history) history->refresh = task.sample_mono_us;
    {
        std::lock_guard<std::mutex> lk (priv->rings_mtx);
        priv->infer_ring.add (g_get_monotonic_time () - t0);
        priv->n_iframes++;
    }

    // Detector results below always feed privacy masking. Identification
    // uses a separate view of the same slot and never substitutes its ROI result.
    const bool tracked = g_strcmp0 (g_getenv ("AIBOX_TRACKS_ENABLED"), "1") == 0;
    std::vector<face_infer::FaceResult> roi_faces;
    guint track_id = 0;
    guint64 track_epoch = 0;
    bool face_only = false;
    if (tracked && priv->adaface_inline) {
        try {
            roi_faces = detect_person_roi (self, priv, task, nv12_cl, plane, track_id, track_epoch, face_only);
            if (face_only && faces.size () == 1) roi_faces.push_back (faces.front ());
        } catch (const std::exception& error) {
            GST_WARNING_OBJECT (self, "ROI detection failed: %s", error.what ());
        }
    }
    const bool local = tracked && (g_strcmp0 (g_getenv ("AIBOX_LOCAL_SAMPLE_OUTPUT"), "1") == 0 ||
                                   g_strcmp0 (g_getenv ("AIBOX_TRACK_WIRE"), "1") == 0);
    struct GeometryTiming {
        aibox::TimingStats timing;
        ~GeometryTiming () { timing.Report ("face_geometry"); }
    };
    static thread_local GeometryTiming geometry_timing;
    double geometry = 0;
    if (local && !roi_faces.empty ()) {
        const auto started = g_get_monotonic_time ();
        const auto& box = roi_faces.front ().det;
        const auto number = [] (const char* key, double fallback, double max) {
            const auto* text = g_getenv (key);
            if (!text) return fallback;
            char* end = nullptr;
            const double value = g_ascii_strtod (text, &end);
            return end != text && !*end && value >= 0 && value <= max ? value : fallback;
        };
        static const double height = number ("AIBOX_TRACK_FACE_MIN_HEIGHT", 40, 4096);
        static const double confidence = number ("AIBOX_TRACK_FACE_MIN_CONFIDENCE", .50, 1);
        static const double side = number ("AIBOX_TRACK_FACE_SIDE_EYE_RATIO", .10, 1);
        static const double front = number ("AIBOX_TRACK_FACE_FRONT_EYE_RATIO", .18, 1);
        if (aibox::adaface::MeetsFaceCropHeight (box.y1, box.y2, height))
            geometry = aibox::adaface::GeometryFaceScore (box.x2 - box.x1, box.score, box.landmarks,
                                                         confidence, side, front);
        if (geometry <= 0) roi_faces.clear ();
        geometry_timing.timing.Add (g_get_monotonic_time () - started);
    }
    const auto& identity_faces = tracked ? roi_faces : faces;
    if (!task.immutable_input && !identity_faces.empty () &&
        (priv->adaface_inline || aibox::adaface::Producer::Enabled ())) {
        const aibox::adaface::FrameView frame{
            nv12_cl, plane.y_offset, plane.uv_offset, plane.y_stride, plane.uv_stride,
            plane.width, plane.height, task.camera_id, task.det_frame_id, task.pts_ns, task.sample_mono_us};
        const auto queue = priv->processor->GetCommandQueue ();
        if (priv->adaface_inline) {
            std::vector<aibox::adaface::InlineAdaFace::Candidate> candidates;
            std::vector<GstFaceDetectionEntry> entries;
            candidates.reserve (identity_faces.size ());
            entries.reserve (identity_faces.size ());
            for (const auto& detection : identity_faces) {
                const auto& box = detection.det;
                aibox::adaface::InlineAdaFace::Candidate candidate{
                    box.x1, box.y1, box.x2, box.y2, {}, static_cast<uint32_t> (entries.size ())};
                GstFaceDetectionEntry face{};
                face.x1 = box.x1;
                face.y1 = box.y1;
                face.x2 = box.x2;
                face.y2 = box.y2;
                face.score = box.score;
                std::memcpy (candidate.landmarks, box.landmarks, sizeof (candidate.landmarks));
                std::memcpy (face.landmarks, box.landmarks, sizeof (face.landmarks));
                candidates.push_back (candidate);
                entries.push_back (face);
            }
            auto entries_ref = std::make_shared<const std::vector<GstFaceDetectionEntry>> (std::move (entries));
            std::function<bool(const aibox::adaface::InlineAdaFace::ScoredResult&)> admit;
            if (local) {
                auto check = [weak = weak_source, task, track_id, track_epoch, geometry,
                              entries_ref](size_t index, const double* quality) {
                    if (!task.current () || index >= entries_ref->size ()) return false;
                    const auto& face = (*entries_ref)[index];
                    auto* source = G_OBJECT (g_weak_ref_get (weak.get ()));
                    if (!source) return false;
                    auto* candidate = gst_structure_new ("face-candidate",
                        "camera_id", G_TYPE_STRING, task.camera_id.c_str (),
                        "frame_id", G_TYPE_UINT64, static_cast<guint64> (task.det_frame_id),
                        "pts_ns", G_TYPE_UINT64, static_cast<guint64> (task.pts_ns),
                        "frame_width", G_TYPE_UINT, task.width,
                        "frame_height", G_TYPE_UINT, task.height,
                        "track_id", G_TYPE_UINT, track_id,
                        "track_epoch", G_TYPE_UINT64, track_epoch,
                        "x1", G_TYPE_DOUBLE, static_cast<double> (face.x1),
                        "y1", G_TYPE_DOUBLE, static_cast<double> (face.y1),
                        "x2", G_TYPE_DOUBLE, static_cast<double> (face.x2),
                        "y2", G_TYPE_DOUBLE, static_cast<double> (face.y2),
                        "score", G_TYPE_DOUBLE, static_cast<double> (face.score),
                        "geometry", G_TYPE_DOUBLE, geometry, nullptr);
                    gboolean accepted = FALSE;
                    if (candidate) {
                        if (quality) gst_structure_set (candidate, "quality", G_TYPE_DOUBLE, *quality, nullptr);
                        g_signal_emit_by_name (source, "face-candidate", candidate);
                        gst_structure_get_boolean (candidate, "accepted", &accepted);
                        gst_structure_free (candidate);
                    }
                    g_object_unref (source);
                    return accepted != FALSE;
                };
                // First validate ownership. Repeat it after asynchronous FIQA
                // with the score, before spending another HTP invocation.
                if (!check (0, nullptr)) candidates.clear ();
                admit = [check](const auto& result) {
                    const double score = result.quality;
                    return check (result.request.face_index, &score);
                };
            }
            priv->adaface_inline->Submit (priv->adaface_producer, queue, frame, candidates,
                [store = priv->result_store, task] {
                    return task.current () && store->current_epoch (task.caps_gen, task.stream_gen);
                },
                [weak = weak_source, store = priv->result_store, task, track_id, track_epoch,
                 entries_ref, geometry, face_only](
                    const aibox::adaface::InlineAdaFace::ScoredResult& result) {
                    const auto index = result.request.face_index;
                    if (!task.current () || index >= entries_ref->size () ||
                        !store->current_epoch (task.caps_gen, task.stream_gen)) return;
                    auto* source = G_OBJECT (g_weak_ref_get (weak.get ()));
                    if (!source) return;
                    if (track_id || face_only)
                        emit_face_sample (source, task, (*entries_ref)[index], result, track_id, track_epoch, geometry);
                    else
                        emit_adaface_metadata (source, task, (*entries_ref)[index], result);
                    g_object_unref (source);
                }, std::move (admit));
        } else {
            const auto highest = std::max_element (faces.begin (), faces.end (),
                [](const auto& a, const auto& b) { return a.det.score < b.det.score; });
            const auto index = static_cast<uint32_t> (highest - faces.begin ());
            priv->adaface_producer.Submit (queue, frame, highest->det.landmarks, index,
              [weak = weak_source, task](const aibox::adaface::Result& result) {
                if (!task.current ()) return;
                auto* source = g_weak_ref_get(weak.get());
                if (!source) return;
                g_signal_emit_by_name(source, "adaface-embedding", &result);
                g_object_unref(source);
              });
        }
    }

    out.reserve (faces.size ());
    for (const auto &fr : faces) {
        face_async::FaceBox b;
        b.x1 = fr.det.x1;
        b.y1 = fr.det.y1;
        b.x2 = fr.det.x2;
        b.y2 = fr.det.y2;
        b.score = fr.det.score;
        for (int k = 0; k < face_infer::kFaceNumLandmarks; ++k) {
            b.landmarks[k * 2]     = fr.det.landmarks[k][0];
            b.landmarks[k * 2 + 1] = fr.det.landmarks[k][1];
        }
        if (priv->processor->HasArcFace ()) {
            b.embedding.assign (fr.embedding,
                fr.embedding + face_infer::kFaceEmbeddingDim);
        }
        out.push_back (std::move (b));
    }
    if (history) {
        static const bool high = g_strcmp0 (g_getenv ("AIBOX_FACE_ATLAS_HIGH"), "1") == 0;
        auto updates = history->scheduler.complete (out, high);
        history->lost = false;
        std::string line;
        for (const auto& u : updates) {
            if (u.state == 1 && u.age_us >= 0 && u.age_us <= 600000) history->lost = true;
            if (audit_enabled ()) {
                char item[128];
                snprintf (item,sizeof(item)," %u,%lu,%d,%ld,%ld,%u",u.track_id,
                          (unsigned long)u.key,u.state,(long)u.gap_us,(long)u.age_us,u.misses);
                line += item;
            }
        }
        if (audit_enabled ())
            g_printerr ("[ATDONE] %s %lu %ld %ld %ld %d %d %zu %zu%s\n",
                       task.camera_id.c_str (), (unsigned long)task.det_frame_id,
                       (long)task.sample_mono_us, (long)t0, (long)g_get_monotonic_time (),
                       1, int(full), task.people.size (), out.size (), line.c_str ());
    }
    audit_boxes ("det", task.camera_id, task.det_frame_id, out);
    if (!task.immutable_input && task.current () && !out.empty ()) {
        const guint signal = g_signal_lookup ("detected-frame", G_OBJECT_TYPE (self));
        if (g_signal_has_handler_pending (self, signal, 0, FALSE)) {
            aibox::face::RawBox boxes[FACE_META_MAX_FACES];
            const auto count = std::min<std::size_t> (out.size (), FACE_META_MAX_FACES);
            for (std::size_t i = 0; i < count; ++i) {
                const auto &box = out[i];
                boxes[i] = {box.x1, box.y1, box.x2, box.y2};
            }
            const auto *pixels = static_cast<const guint8 *> (slot.data ());
            const auto captured_us = g_get_real_time () -
                (g_get_monotonic_time () - task.sample_mono_us);
            aibox::face::DetectedFrameView view{
                task.camera_id.c_str (), task.det_frame_id, captured_us,
                plane.width, plane.height, pixels + plane.y_offset,
                pixels + plane.uv_offset, plane.y_stride, plane.uv_stride,
                boxes, static_cast<guint32> (count)};
            face_infer::DmaSyncGuard read_slot (slot.fd (), DMA_BUF_SYNC_READ);
            g_signal_emit (self, signal, 0, &view);
        }
    }
    return out;
}

void
gst_face_infer_worker_loop (gpointer user_data)
{
    auto *priv = static_cast<FaceBackend*> (user_data);
    if (!priv->worker)
        return;
    priv->worker->worker_loop (face_infer_fn, priv);
}

/* ------------------------------------------------------------------ */
/* Result attach: latest per-camera snapshot (best-effort, TTL-gated)  */
/* ------------------------------------------------------------------ */
// Copy just the public human/gesture geometry before display limits apply.
// A missing track ID (e.g. first sighting) never excludes a person.
static std::vector<face_async::PersonBox>
atlas_people (GstBuffer *buffer, guint width, guint height,
              const std::string &cam, guint64 frame)
{
    static const auto human = g_quark_from_static_string ("human");
    static const auto gesture = g_quark_from_static_string ("gesture");
    std::vector<face_async::PersonBox> people;
    std::vector<aibox::face::privacy::Rect> gestures;
    gpointer cursor = nullptr;
    while (auto *m = gst_buffer_iterate_meta_filtered (
               buffer, &cursor, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
        auto *roi = reinterpret_cast<GstVideoRegionOfInterestMeta*> (m);
        if ((roi->roi_type != human && roi->roi_type != gesture) ||
            !roi->w || !roi->h || roi->x >= width || roi->y >= height) continue;
        guint track = 0;
        if (auto* t = gst_video_region_of_interest_meta_get_param (roi, "AiboxPersonTracking"))
            gst_structure_get_uint (t, "tracking-id", &track);
        people.push_back ({roi->x, roi->y, std::min (roi->w, width - roi->x),
                           std::min (roi->h, height - roi->y), track});
        if (audit_enabled () && roi->roi_type == gesture) {
            const auto &p = people.back ();
            gestures.push_back ({float(p.x), float(p.y), float(p.x + p.w), float(p.y + p.h)});
        }
    }
    if (!gestures.empty ()) audit_boxes ("gesture", cam, frame, gestures);
    return people;
}

gboolean
gst_face_infer_attach_result_state (GstFaceInfer *self, GstBuffer *buffer,
    const std::string &cam, guint64 video_frame_id)
{
    /* Expert isolation ladder (2026-09-06 §5): AIBOX_FACE_META_MODE selects
     * which metas get attached while inference + DMA copy still run:
     *   0 = attach NOTHING (no state meta, no detection meta)
     *   1 = attach only the small GstFaceResultStateMeta
     *   2 = attach both (default, production behavior)
     * Read once per process; combine with AIBOX_FACE_MASKS_OFF=1 in the
     * Builder probe to also skip the overlay masks setter. */
    static const int meta_mode = [] {
        const char *m = g_getenv ("AIBOX_FACE_META_MODE");
        return (m && m[0] >= '0' && m[0] <= '2') ? (m[0] - '0') : 2;
    } ();
    if (meta_mode == 0 && !aibox::face::privacy::Enabled ())
        return TRUE;

    auto *priv = self->priv->backend.get ();

    gint64 age_us = -1;
    auto entry = priv->worker
        ? priv->worker->latest_result (cam, &age_us)
        : std::shared_ptr<const face_async::FaceResultEntry> ();

    if (aibox::face::privacy::Enabled ()) {
        const guint width = GST_VIDEO_INFO_WIDTH (&self->priv->vinfo);
        const guint height = GST_VIDEO_INFO_HEIGHT (&self->priv->vinfo);
        auto rects = face_async::MeasuredMasks (entry.get (), video_frame_id, width, height);
        if (!aibox::face::privacy::Write (buffer, width, height, rects)) return FALSE;
        if (auto* meta = gst_buffer_get_custom_meta (buffer, aibox::face::privacy::kName)) {
            gst_structure_set (gst_custom_meta_get_structure (meta),
                "flow-cam", G_TYPE_STRING, cam.c_str (),
                "flow-frame", G_TYPE_UINT64, video_frame_id,
                "flow-epoch", G_TYPE_UINT64, guint64(priv->result_store ? priv->result_store->stream_epoch () : 0),
                "flow-src", G_TYPE_UINT64, entry ? guint64(entry->det_frame_id) : G_MAXUINT64,
                "flow-age", G_TYPE_INT64, age_us, nullptr);
        }
        audit_boxes ("mask", cam, video_frame_id, rects);
        if (audit_enabled ())
            g_printerr ("[ATLAS_SOURCE] %s %" G_GUINT64_FORMAT " %" G_GUINT64_FORMAT
                        " %" G_GINT64_FORMAT "\n", cam.c_str (), video_frame_id,
                        entry ? guint64(entry->det_frame_id) : G_MAXUINT64, age_us);
    }
    if (meta_mode == 0) return TRUE;

    GstFaceResultStateMeta *sm =
        gst_buffer_add_face_result_state_meta (buffer);
    if (!sm) {
        GST_ERROR_OBJECT (self, "failed to attach GstFaceResultStateMeta");
        return FALSE;
    }
    sm->abi_version = FACE_RESULT_STATE_META_ABI_VERSION;
    sm->struct_size = sizeof (GstFaceResultStateMeta);
    sm->applied_video_frame_id = video_frame_id;
    sm->frame_width  = GST_VIDEO_INFO_WIDTH (&self->priv->vinfo);
    sm->frame_height = GST_VIDEO_INFO_HEIGHT (&self->priv->vinfo);
    sm->result_age_ms = (entry && age_us >= 0)
        ? static_cast<guint32> (age_us / 1000) : 0;

    if (!entry ||
        entry->status == face_async::ResultStatus::UNAVAILABLE) {
        sm->result_status = FACE_RESULT_STATE_UNAVAILABLE;
        return TRUE;
    }

    sm->detection_frame_id = entry->det_frame_id;
    sm->caps_gen   = entry->caps_gen;
    sm->stream_gen = entry->stream_gen;

    if (entry->status == face_async::ResultStatus::VALID_EMPTY ||
        entry->faces.empty ()) {
        sm->result_status = FACE_RESULT_STATE_VALID_EMPTY;
        return TRUE;
    }

    sm->result_status = FACE_RESULT_STATE_VALID_FACES;
    if (meta_mode == 1)
        return TRUE;   /* isolation ladder: state meta only */
    GstFaceDetectionMeta *dm = gst_buffer_add_face_detection_meta (buffer);
    if (!dm) {
        GST_ERROR_OBJECT (self, "failed to attach GstFaceDetectionMeta");
        return FALSE;
    }
    const guint n = static_cast<guint> (std::min<size_t> (
        entry->faces.size (), FACE_META_MAX_FACES));
    dm->n_faces = n;
    const gboolean has_arc =
        (priv->processor && priv->processor->HasArcFace ()) ? TRUE : FALSE;
    for (guint i = 0; i < n; ++i) {
        const face_async::FaceBox &f = entry->faces[i];
        GstFaceDetectionEntry *e = &dm->faces[i];
        e->x1 = f.x1;
        e->y1 = f.y1;
        e->x2 = f.x2;
        e->y2 = f.y2;
        e->score = f.score;
        std::memcpy (e->landmarks, f.landmarks.data (), sizeof (e->landmarks));
        if (has_arc && f.embedding.size () == FACE_META_EMBEDDING_DIM) {
            std::memcpy (e->embedding, f.embedding.data (),
                sizeof (e->embedding));
        } else {
            std::memset (e->embedding, 0, sizeof (e->embedding));
        }
        e->has_embedding = has_arc;
    }
    return TRUE;
}

/* ------------------------------------------------------------------ */
/* Bounded row-by-row copy into the face-owned slot (no locks held)    */
/* ------------------------------------------------------------------ */
static gboolean
copy_nv12_to_slot (GstFaceInfer *self, GstBuffer *buffer, guint32 slot_idx)
{
    auto *priv = self->priv->backend.get ();
    if (slot_idx >= priv->slots.size ())
        return FALSE;

    /* rate-limited diagnostics for copy rejections (every ~2s) */
    auto reject = [&](const char *why) {
        const gint64 now = g_get_monotonic_time ();
        if (now - self->priv->copy_err_last_us > 2 * G_TIME_SPAN_SECOND) {
            self->priv->copy_err_last_us = now;
            fprintf (stderr, "[faceinfer] copy reject: %s\n", why);
        }
    };

    /* this round: single memory, FD/DMA-BUF backed, both planes inside it */
    if (gst_buffer_n_memory (buffer) != 1) {
        reject ("n_memory != 1");
        return FALSE;
    }
    GstMemory *mem = gst_buffer_peek_memory (buffer, 0);
    if (!mem || !gst_is_fd_memory (mem)) {
        reject ("memory not FD-backed");
        return FALSE;
    }

    GstVideoFrame vframe;
    if (!gst_video_frame_map (&vframe, &self->priv->vinfo, buffer, GST_MAP_READ)) {
        reject ("gst_video_frame_map failed");
        return FALSE;
    }

    face_async::FrameLayout lay {};
    lay.width  = GST_VIDEO_FRAME_WIDTH (&vframe);
    lay.height = GST_VIDEO_FRAME_HEIGHT (&vframe);
    lay.y_offset  = GST_VIDEO_FRAME_PLANE_OFFSET (&vframe, 0);
    lay.y_stride  = GST_VIDEO_FRAME_PLANE_STRIDE (&vframe, 0);
    lay.uv_offset = GST_VIDEO_FRAME_PLANE_OFFSET (&vframe, 1);
    lay.uv_stride = GST_VIDEO_FRAME_PLANE_STRIDE (&vframe, 1);
    lay.buffer_size = gst_buffer_get_size (buffer);

    std::string err;
    // Only this producer owns the acquired COPYING slot. Grow just this slot
    // when a larger camera lands on it, never invalidate another in-flight slot.
    auto& slot = priv->slots[slot_idx];
    const guint64 required = guint64(lay.y_stride) * lay.height +
                             guint64(lay.uv_stride) * (lay.height / 2);
    const auto slot_capacity = priv->shared_group.empty () ? slot->size () :
        std::max<guint64> (required, slot->size ());
    if (slot_capacity > G_MAXUINT32 ||
        !face_async::validate_frame_layout (lay, slot_capacity, &err)) {
        char diag[256];
        snprintf (diag, sizeof (diag),
            "%s (w=%u h=%u y_off=%llu y_stride=%u uv_off=%llu uv_stride=%u "
            "buf=%llu cap=%llu)",
            err.c_str (), lay.width, lay.height,
            (unsigned long long)lay.y_offset, lay.y_stride,
            (unsigned long long)lay.uv_offset, lay.uv_stride,
            (unsigned long long)lay.buffer_size,
            (unsigned long long)slot_capacity);
        reject (diag);
        gst_video_frame_unmap (&vframe);
        return FALSE;
    }

    if (slot_capacity > slot->size ()) {
        auto next = std::make_unique<face_infer::DmaBuffer> ();
        if (!next->Init (slot_capacity) ||
            !next->BindOpenCl (priv->processor->GetContext (), face_infer::OpenClLoader::Get ())) {
            reject ("failed to grow shared input slot");
            gst_video_frame_unmap (&vframe);
            return FALSE;
        }
        slot = std::move (next);
    }
    priv->slot_sources[slot_idx] = self->priv->adaface_result_source;

    /* independent TARGET slot layout (never reuse source offsets verbatim) */
    face_infer::FramePlaneInfo dst_plane {};
    dst_plane.fd = priv->slots[slot_idx]->fd ();
    dst_plane.frame_len = static_cast<uint32_t> (slot_capacity);
    dst_plane.y_offset = 0;
    dst_plane.y_stride = lay.y_stride;
    dst_plane.uv_offset = static_cast<uint32_t> (
        static_cast<guint64> (lay.y_stride) * lay.height);
    dst_plane.uv_stride = lay.uv_stride;
    dst_plane.width  = lay.width;
    dst_plane.height = lay.height;

    const guint8 *src_y =
        static_cast<const guint8 *> (GST_VIDEO_FRAME_PLANE_DATA (&vframe, 0));
    const guint8 *src_uv =
        static_cast<const guint8 *> (GST_VIDEO_FRAME_PLANE_DATA (&vframe, 1));
    guint8 *dst = static_cast<guint8 *> (priv->slots[slot_idx]->data ());

    if (priv->stage_reporter) {
        priv->stage_reporter->enter (face_async::FaceStage::COPY_INPUT);
        priv->stage_reporter->enter (face_async::FaceStage::DMA_SYNC);
    }
    const gint64 t0 = g_get_monotonic_time ();
    {
        /* BOTH guards START before the first memcpy and END after ALL rows.
         * decoder fd: CPU READ; slot fd: CPU WRITE. Never spans vendor calls. */
        face_infer::DmaSyncGuard dec_guard (gst_fd_memory_get_fd (mem),
            DMA_BUF_SYNC_READ);
        face_infer::DmaSyncGuard slot_guard (priv->slots[slot_idx]->fd (),
            DMA_BUF_SYNC_WRITE);
        for (guint r = 0; r < lay.height; ++r) {
            std::memcpy (dst + static_cast<gsize> (r) * lay.y_stride,
                src_y + static_cast<gsize> (r) * lay.y_stride, lay.y_stride);
        }
        const guint uv_rows = lay.height / 2;
        for (guint r = 0; r < uv_rows; ++r) {
            std::memcpy (dst + dst_plane.uv_offset +
                             static_cast<gsize> (r) * lay.uv_stride,
                src_uv + static_cast<gsize> (r) * lay.uv_stride, lay.uv_stride);
        }
    }
    {
        std::lock_guard<std::mutex> lk (priv->rings_mtx);
        priv->copy_ring.add (g_get_monotonic_time () - t0);
    }
    if (priv->stage_reporter) {
        priv->stage_reporter->leave (face_async::FaceStage::DMA_SYNC);
        priv->stage_reporter->leave (face_async::FaceStage::COPY_INPUT);
    }

    priv->slot_planes[slot_idx] = dst_plane;
    gst_video_frame_unmap (&vframe);
    return TRUE;
}

/* ------------------------------------------------------------------ */
/* Heartbeat (diagnostic only — no watchdog, no auto-recovery)         */
/* ------------------------------------------------------------------ */
void
gst_face_infer_heartbeat (GstFaceInfer *self, gint64 now_us)
{
    auto *priv = self->priv->backend.get ();
    std::lock_guard<std::mutex> heartbeat (priv->heartbeat_mutex);
    priv->n_vframes++;
    if (priv->last_hb_us == 0)
        priv->last_hb_us = now_us;
    if (now_us - priv->last_hb_us < FACE_HB_INTERVAL_US)
        return;

    const double dt = (now_us - priv->last_hb_us) / 1000000.0;
    const guint64 dv = priv->n_vframes - priv->hb_vframes;
    const guint64 di = priv->n_iframes - priv->hb_iframes;

    const face_async::SlotCounters pc = priv->worker->pool_counters ();
    const face_async::MailboxCounters mc = priv->worker->mailbox_counters ();
    const face_async::WorkerCounters wc = priv->worker->counters ();

    gint64 copy_p50 = 0, copy_p95 = 0, copy_p99 = 0;
    gint64 tip_p50 = 0, tip_p95 = 0, tip_p99 = 0;
    gint64 inf_p50 = 0, inf_p95 = 0, inf_p99 = 0;
    {
        std::lock_guard<std::mutex> lk (priv->rings_mtx);
        copy_p50 = priv->copy_ring.pct (50);
        copy_p95 = priv->copy_ring.pct (95);
        copy_p99 = priv->copy_ring.pct (99);
        tip_p50 = priv->tip_ring.pct (50);
        tip_p95 = priv->tip_ring.pct (95);
        tip_p99 = priv->tip_ring.pct (99);
        inf_p50 = priv->infer_ring.pct (50);
        inf_p95 = priv->infer_ring.pct (95);
        inf_p99 = priv->infer_ring.pct (99);
    }

    const face_async::FaceStage stage = priv->stage_reporter
        ? priv->stage_reporter->current () : face_async::FaceStage::IDLE;
    gint64 stuck_ms = 0;
    if (priv->stage_reporter &&
        stage != face_async::FaceStage::IDLE) {
        const gint64 entered = priv->stage_reporter->current_enter_us ();
        if (entered > 0 && now_us > entered)
            stuck_ms = (now_us - entered) / 1000;
    }

    std::string results;
    for (const auto &cam : priv->worker->known_cameras ()) {
        gint64 age = -1;
        auto e = priv->worker->latest_result (cam, &age);
        if (!results.empty ()) results += " | ";
        results += cam + ":";
        if (!e)
            results += "UNAVAILABLE";
        else if (e->status == face_async::ResultStatus::UNAVAILABLE)
            results += "UNAVAILABLE";
        else if (e->status == face_async::ResultStatus::VALID_EMPTY)
            results += "VALID_EMPTY";
        else
            results += "VALID";
        if (e && age >= 0) {
            results += "(age=" + std::to_string (age / 1000) + "ms,seq=" +
                std::to_string (e->seq) + ",faces=" + std::to_string (e->faces.size ()) + ")";
        }
    }
    if (results.empty ()) results = "-";

    fprintf (stderr,
        "[faceinfer] hb vfps=%.1f ifps=%.1f pool=%u[f%llu,q%llu,i%llu] "
        "queue=%zu evict=%llu noslot=%llu err=%llu worker=%u stuck_ms=%lld "
        "results=%s copy_p50/95/99=%lld/%lld/%lldus "
        "tip_p50/95/99=%lld/%lld/%lldus infer_p50/95/99=%lld/%lld/%lldus\n",
        dt > 0.0 ? dv / dt : 0.0,
        dt > 0.0 ? di / dt : 0.0,
        priv->pool_size,
        (unsigned long long)pc.free_n, (unsigned long long)pc.queued,
        (unsigned long long)pc.inferencing,
        priv->worker->total_queue_depth (),
        (unsigned long long)mc.evicted, (unsigned long long)pc.noslot,
        (unsigned long long)priv->n_err + wc.errors,
        static_cast<unsigned>(stage), (long long)stuck_ms,
        results.c_str (),
        (long long)copy_p50, (long long)copy_p95, (long long)copy_p99,
        (long long)tip_p50, (long long)tip_p95, (long long)tip_p99,
        (long long)inf_p50, (long long)inf_p95, (long long)inf_p99);

    if (borrow_enabled ())
        g_printerr ("[SCRFD_BORROW] group=%s accepted=%" G_GUINT64_FORMAT
                    " imported=%" G_GUINT64_FORMAT " import_us=%" G_GUINT64_FORMAT
                    " fallback=%" G_GUINT64_FORMAT " import_errors=%" G_GUINT64_FORMAT
                    " cache_hits=%" G_GUINT64_FORMAT " cache_misses=%" G_GUINT64_FORMAT
                    " cache_live=%" G_GUINT64_FORMAT " replaced=%" G_GUINT64_FORMAT "\n",
                    priv->shared_group.c_str (), priv->borrowed.load (),
                    priv->borrow_imported.load (), priv->borrow_import_us.load (),
                    priv->borrow_fallback.load (), priv->borrow_failed.load (),
                    priv->borrow_cache_hits.load (), priv->borrow_cache_misses.load (),
                    priv->borrow_cache_live->load (), priv->borrow_cache_replaced.load ());
    priv->last_hb_us = now_us;
    priv->hb_vframes = priv->n_vframes;
    priv->hb_iframes = priv->n_iframes;
}

/* ------------------------------------------------------------------ */
/* transform_ip FAST PATH: bounded copy + latest-result attach         */
/* ------------------------------------------------------------------ */
GstFlowReturn
gst_face_infer_transform_ip_impl (GstBaseTransform *base, GstBuffer *buffer)
{
    GstFaceInfer *self = GST_FACE_INFER (base);
    auto *priv = self->priv->backend.get ();

    try {
        const gint64 tip_t0 = g_get_monotonic_time ();
        static const auto source_key = g_quark_from_static_string ("aibox-face-immutable-input");
        std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> source (
            static_cast<GstBuffer*> (gst_mini_object_steal_qdata (
                GST_MINI_OBJECT (buffer), source_key)), gst_buffer_unref);

        if (!priv->processor_initialized || !priv->processor ||
            !priv->worker) {
            /* not ready: fail-closed state meta (probe paints full white) */
            if (!gst_face_infer_attach_result_state (self, buffer,
                    std::string (), 0))
                return gst_face_infer_fail_closed (self,
                    "state meta attach failed (not initialized)");
            return GST_FLOW_OK;
        }

        const gint64 sample_us = g_get_monotonic_time ();

        std::string camera_id;
        guint64 frame_id = 0;
        GstAiboxFrameMeta *fm = gst_buffer_get_aibox_frame_meta (buffer);
        if (fm && fm->camera_id && fm->camera_id[0]) {
            camera_id = fm->camera_id;
            frame_id = fm->frame_id;
        } else {
            if (!self->priv->warned_no_cam) {
                self->priv->warned_no_cam = TRUE;
                GST_WARNING_OBJECT (self,
                    "buffer without camera_id: full-mask, no inference");
            }
            if (!gst_face_infer_attach_result_state (self, buffer,
                    camera_id, frame_id))
                return gst_face_infer_fail_closed (self,
                    "state meta attach failed (no camera)");
            return GST_FLOW_OK;
        }

        std::vector<face_async::PersonBox> people;
        if (aibox::face::privacy::Enabled ()) {
            people = atlas_people (buffer, GST_VIDEO_INFO_WIDTH (&self->priv->vinfo),
                                   GST_VIDEO_INFO_HEIGHT (&self->priv->vinfo), camera_id, frame_id);
            if (people.empty ()) {
                // No slot, DMA import, or mailbox update. Attach the existing
                // timestamped result so the flow tracker can age out normally.
                if (!gst_face_infer_attach_result_state (self, buffer, camera_id, frame_id))
                    return gst_face_infer_fail_closed (self, "empty atlas meta attach failed");
                if (audit_enabled ())
                    g_printerr ("[ATLAS_SKIP] %s %" G_GUINT64_FORMAT " no_people\n",
                                camera_id.c_str (), frame_id);
                gst_face_infer_heartbeat (self, sample_us);
                return GST_FLOW_OK;
            }
        }

        /* ① acquire slot: validates camera + five-flag accepting,
         *    FREE→COPYING, and captures the current EPOCH (generations live
         *    inside the worker's state mutex — commit compares against it).
         *    On refusal (no slot / not accepting / camera over cap) the video
         *    frame passes through with the latest (or UNAVAILABLE) result —
         *    never a wait. */
        if (audit_enabled ())
            g_printerr ("[ATIN] %s %lu %ld %zu\n",camera_id.c_str (), (unsigned long)frame_id,
                         (long)sample_us, people.size ());
        guint32 slot_idx = 0;
        face_async::Epoch epoch;
        const auto active = std::atomic_load (&self->priv->active);
        if ((!priv->shared_group.empty () && (!active || self->priv->flushing)) ||
            !priv->worker->try_acquire_slot (slot_idx, camera_id, &epoch)) {
            if (!gst_face_infer_attach_result_state (self, buffer,
                    camera_id, frame_id))
                return gst_face_infer_fail_closed (self,
                    "state meta attach failed (no slot)");
            {
                std::lock_guard<std::mutex> lk (priv->rings_mtx);
                priv->tip_ring.add (g_get_monotonic_time () - tip_t0);
            }
            gst_face_infer_heartbeat (self, sample_us);
            return GST_FLOW_OK;
        }

        /* ② An independent render surface allows the worker to read the
         * original without racing FaceBlur. No CL work in this callback. */
        const bool borrow = borrow_enabled () && immutable_layout (
            self, source.get (), buffer, camera_id, frame_id, priv->slot_planes[slot_idx]);
        if (borrow) {
            priv->slot_sources[slot_idx] = self->priv->adaface_result_source;
            ++priv->borrowed;
        } else if (borrow_enabled () && ++priv->borrow_fallback == 1) {
            g_printerr ("[SCRFD_BORROW] group=%s camera=%s fallback=owned-copy original=%d\n",
                        priv->shared_group.c_str (), camera_id.c_str (), source ? 1 : 0);
        }
        if (!borrow && !copy_nv12_to_slot (self, buffer, slot_idx)) {
            priv->worker->cancel_copy (slot_idx);
            priv->n_err++;
            if (!gst_face_infer_attach_result_state (self, buffer,
                    camera_id, frame_id))
                return gst_face_infer_fail_closed (self,
                    "state meta attach failed (copy error)");
            {
                std::lock_guard<std::mutex> lk (priv->rings_mtx);
                priv->tip_ring.add (g_get_monotonic_time () - tip_t0);
            }
            gst_face_infer_heartbeat (self, sample_us);
            return GST_FLOW_OK;
        }

        /* ③ commit: re-checks accepting + the task's CAPTURED epoch vs the
         *    lock-internal current epoch + slot state under the state lock.
         *    A FLUSH that completes fully inside the copy window bumps
         *    stream_gen => epoch mismatch => slot cancelled, task abandoned. */
        face_async::TaskRecord task;
        if (borrow) task.immutable_input = std::move (source);
        task.people = std::move (people);
        task.active = active;
        task.slot_idx = slot_idx;
        task.camera_id = camera_id;
        task.det_frame_id = frame_id;
        task.pts_ns = static_cast<guint64> (GST_BUFFER_PTS (buffer));
        task.caps_gen = epoch.caps_gen;
        task.stream_gen = epoch.stream_gen;
        task.sample_mono_us = sample_us;
        task.width  = GST_VIDEO_INFO_WIDTH (&self->priv->vinfo);
        task.height = GST_VIDEO_INFO_HEIGHT (&self->priv->vinfo);
        priv->worker->commit_task (std::move (task));

        /* ④ attach latest result (best-effort; STALE => UNAVAILABLE meta) */
        if (!gst_face_infer_attach_result_state (self, buffer,
                camera_id, frame_id))
            return gst_face_infer_fail_closed (self,
                "state meta attach failed");

        /* ⑤ diagnostics */
        {
            std::lock_guard<std::mutex> lk (priv->rings_mtx);
            priv->tip_ring.add (g_get_monotonic_time () - tip_t0);
        }
        gst_face_infer_heartbeat (self, sample_us);
        return GST_FLOW_OK;
    } catch (const std::bad_alloc &) {
        return gst_face_infer_fail_closed (self,
            "std::bad_alloc in transform_ip");
    } catch (const std::exception &e) {
        char why[256];
        snprintf (why, sizeof (why), "std::exception in transform_ip: %s",
            e.what ());
        return gst_face_infer_fail_closed (self, why);
    } catch (...) {
        return gst_face_infer_fail_closed (self,
            "unknown exception in transform_ip");
    }
}
