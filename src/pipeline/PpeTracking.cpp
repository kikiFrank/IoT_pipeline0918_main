#include "aibox/pipeline/PpeTracking.hpp"
#include "aibox/util/TimingStats.hpp"
#include <cinttypes>

#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <utility>

#ifdef AIBOX_OSNET_PRODUCER
#include "OsNetProducer.hpp"
#endif

#include "../../plugins/aiboxframemeta_common/gstaiboxframemeta.h"
#include "../../plugins/mlpostprocess_roi/modules/ppe-tracker-roi.h"

namespace aibox::pipeline {
namespace {

constexpr char kTrackerFactory[] = "aiboxppetracker";
constexpr char kOfficialTrackerFactory[] = "qtiobjtracker";
constexpr char kDetectionParam[] = "ObjectDetection";
constexpr unsigned kBoundaryLogLimit = 16;
constexpr GstClockTime kSourcePtsRewind = GST_SECOND;

struct ObjectUnref {
  void operator()(gpointer object) const { gst_object_unref(object); }
};

template <typename T>
using ObjectPtr = std::unique_ptr<T, ObjectUnref>;
using BufferPtr = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;
using StringPtr = std::unique_ptr<gchar, decltype(&g_free)>;

bool Fail(std::string* error, const std::string& message) {
  if (error) *error = message;
  return false;
}

std::string TrackerPluginPath() {
  const gchar* configured = g_getenv("AIBOX_PPE_TRACKER_PLUGIN");
  if (configured && *configured) {
    return StringPtr(g_canonicalize_filename(configured, nullptr), g_free).get();
  }
  const StringPtr executable(g_file_read_link("/proc/self/exe", nullptr), g_free);
  if (!executable) return {};
  return (std::filesystem::path(executable.get()).parent_path() /
          "aiboxppetracker" / "libgstaiboxppetracker.so").string();
}

ObjectPtr<GstElementFactory> LoadTracker(std::string* error) {
  const std::string path = TrackerPluginPath();
  if (path.empty() || !g_file_test(path.c_str(), G_FILE_TEST_IS_REGULAR)) {
    Fail(error, "PPE tracker plugin missing at " + path);
    return {};
  }

  // Load the selected file explicitly. Never fall back to another tracker
  // from the registry when the requested plugin fails to load.
  GError* load_error = nullptr;
  const ObjectPtr<GstPlugin> plugin(gst_plugin_load_file(path.c_str(), &load_error));
  if (!plugin) {
    Fail(error, "cannot load " + path + ": " +
                    (load_error ? load_error->message : "unknown error"));
    g_clear_error(&load_error);
    return {};
  }
  const char* name = gst_plugin_get_name(plugin.get());
  if (g_strcmp0(name, kTrackerFactory) && g_strcmp0(name, kOfficialTrackerFactory)) {
    Fail(error, "unsupported PPE tracker plugin at " + path);
    return {};
  }
  ObjectPtr<GstElementFactory> factory(gst_element_factory_find(name));
  const ObjectPtr<GstPlugin> factory_plugin(
      factory ? gst_plugin_feature_get_plugin(GST_PLUGIN_FEATURE(factory.get())) : nullptr);
  if (!factory_plugin ||
      g_strcmp0(gst_plugin_get_filename(factory_plugin.get()), path.c_str()) != 0) {
    Fail(error, "PPE tracker factory did not load from " + path);
    return {};
  }
  return factory;
}

// The tracker may reorder, smooth, or remove its input ROIs. Drive it with
// an isolated video buffer containing only ROI metadata. Both pads run in the
// source streaming thread, so the reply is available when gst_pad_push returns.
class Tracker {
 public:
  Tracker() = default;
  Tracker(const Tracker&) = delete;
  Tracker& operator=(const Tracker&) = delete;

  ~Tracker() {
    if (element_) gst_element_set_state(element_.get(), GST_STATE_NULL);
    if (input_) gst_pad_set_active(input_.get(), FALSE);
    if (output_) gst_pad_set_active(output_.get(), FALSE);
  }

  bool Start(GstElementFactory* factory, GstCaps* caps, const char* camera,
             unsigned tracker_fps) {
    if (!caps || gst_caps_is_empty(caps) ||
        !gst_structure_has_name(gst_caps_get_structure(caps, 0), "video/x-raw")) {
      return false;
    }

    element_.reset(gst_element_factory_create(factory, nullptr));
    if (!element_) return false;
    if (tracker_fps) {
      // QTI takes one-element arrays. BYTETracker scales the buffer from
      // 30 Hz to the actual detection rate, so 90 means 24 misses at 8 Hz.
      // First-pass match cost is 0.8 in BYTETracker.cpp. Both high-score
      // association and new-track admission start at 0.5.
      const auto parameters = "bytetrack,frame-rate=<(int)" + std::to_string(tracker_fps) +
          ">,track-buffer=<(int)90>,wh-smooth-factor=<(double)0.9>,"
          "track-thresh=<(double)0.5>,high-thresh=<(double)0.5>;";
      g_object_set(element_.get(), "parameters", parameters.c_str(), nullptr);
      gchar* parsed = nullptr;
      g_object_get(element_.get(), "parameters", &parsed, nullptr);
      if (!parsed) return false;
      g_free(parsed);
    }
    const ObjectPtr<GstPad> sink(gst_element_get_static_pad(element_.get(), "sink"));
    const ObjectPtr<GstPad> source(gst_element_get_static_pad(element_.get(), "src"));
    input_.reset(gst_pad_new("ppe-tracker-input", GST_PAD_SRC));
    output_.reset(gst_pad_new("ppe-tracker-output", GST_PAD_SINK));
    if (!sink || !source || !input_ || !output_) return false;

    gst_pad_set_element_private(output_.get(), this);
    gst_pad_set_chain_function(output_.get(), CollectBuffer);
    gst_pad_set_event_function(output_.get(), AcceptEvent);
    if (!gst_pad_set_active(input_.get(), TRUE) ||
        !gst_pad_set_active(output_.get(), TRUE) ||
        gst_pad_link(input_.get(), sink.get()) != GST_PAD_LINK_OK ||
        gst_pad_link(source.get(), output_.get()) != GST_PAD_LINK_OK ||
        gst_element_set_state(element_.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_SUCCESS) {
      return false;
    }

    GstSegment segment;
    gst_segment_init(&segment, GST_FORMAT_TIME);
    return gst_pad_push_event(input_.get(), gst_event_new_stream_start(camera)) &&
           gst_pad_push_event(input_.get(), gst_event_new_caps(caps)) &&
           gst_pad_push_event(input_.get(), gst_event_new_segment(&segment));
  }

  GstFlowReturn Track(BufferPtr input, BufferPtr& output) {
    const GstFlowReturn flow = gst_pad_push(input_.get(), input.release());
    output = std::move(result_);
    return flow;
  }

 private:
  static GstFlowReturn CollectBuffer(GstPad* pad, GstObject*, GstBuffer* buffer) {
    auto* self = static_cast<Tracker*>(gst_pad_get_element_private(pad));
    self->result_.reset(buffer);
    return GST_FLOW_OK;
  }

  static gboolean AcceptEvent(GstPad*, GstObject*, GstEvent* event) {
    gst_event_unref(event);
    return TRUE;
  }

  ObjectPtr<GstElement> element_;
  ObjectPtr<GstPad> input_;
  ObjectPtr<GstPad> output_;
  BufferPtr result_{nullptr, gst_buffer_unref};
};

struct CameraSession {
  std::unique_ptr<Tracker> tracker;
  guint64 last_frame = 0;
  GstClockTime last_pts = GST_CLOCK_TIME_NONE;
  guint64 next_token = 1;
  bool failed = false;
  uint64_t reid_epoch = 0;
};

struct TrackingProbe {
  ObjectPtr<GstElementFactory> factory;
  std::unordered_map<std::string, CameraSession> cameras;
  PpeFrameCallback callback;
  unsigned tracker_fps = 0;
  bool diagnostics = false;
  bool route_error_logged = false;
  bool write_error_logged = false;
  unsigned reset_logs = 0;
  unsigned gap_logs = 0;
  uint64_t private_candidates = 0;
  uint64_t private_matches = 0;
  TimingStats callback_timing;
  std::unordered_map<std::string, TimingStats> tracker_timing;
  int width = 0;
  int height = 0;
#ifdef AIBOX_OSNET_PRODUCER
  std::unique_ptr<reid::OsNetProducer> reid_producer;
#endif
  ~TrackingProbe() {
    callback_timing.Report("ppe_probe");
    for (const auto& [camera, timing] : tracker_timing) timing.Report("bytetrack", camera.c_str());
    if (callback)
      std::fprintf(stderr, "[PPE_TRACK_SUMMARY] low_candidates=%" PRIu64 " low_matches=%" PRIu64 "\n",
                   private_candidates, private_matches);
#ifdef AIBOX_OSNET_PRODUCER
    if (reid_producer)
      for (const auto& entry : cameras) reid_producer->Forget(entry.first, entry.second.reid_epoch);
#endif
  }
};

struct Detection {
  GQuark label;
  guint x, y, w, h;
  std::size_t roi_index;
  gdouble confidence;
  guint tracking_id = 0;
};

GstVideoRegionOfInterestMeta* NextRoi(GstBuffer* buffer, gpointer* state) {
  return reinterpret_cast<GstVideoRegionOfInterestMeta*>(
      gst_buffer_iterate_meta_filtered(buffer, state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE));
}

GQuark TrackerOnlyLabel() {
  static const GQuark label = g_quark_from_static_string(kPpeTrackerOnlyRoi);
  return label;
}

gboolean RemoveTrackerOnlyRois(GstBuffer*, GstMeta** meta, gpointer) {
  if ((*meta)->info->api == GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE &&
      reinterpret_cast<GstVideoRegionOfInterestMeta*>(*meta)->roi_type == TrackerOnlyLabel()) {
    *meta = nullptr;
  }
  return TRUE;
}

void AttachHeadBoxes(GstBuffer* buffer, guint width, guint height,
                     std::vector<PpeTrackedPerson>& people) {
  static const auto head = g_quark_from_static_string("head");
  gpointer iterator = nullptr;
  while (auto* roi = NextRoi(buffer, &iterator)) {
    if (roi->roi_type != head || roi->x >= width || roi->y >= height || !roi->w || !roi->h)
      continue;
    const auto* params = gst_video_region_of_interest_meta_get_param(roi, kDetectionParam);
    if (!params) continue;
    double confidence = 0;
    if (!gst_structure_get_double(params, "confidence", &confidence)) {
      const auto* value = gst_structure_get_value(params, "confidence");
      if (!value || !G_VALUE_HOLDS_FLOAT(value)) continue;
      confidence = g_value_get_float(value);
    }
    if (!std::isfinite(confidence) || confidence < 0 || confidence > 100) continue;
    PpeTrackedPerson* owner = nullptr;
    bool ambiguous = false;
    for (auto& person : people) {
      if (roi->x < person.x || roi->y < person.y ||
          double(roi->x) + roi->w > double(person.x) + person.width ||
          double(roi->y) + roi->h > person.y + .65 * person.height)
        continue;
      if (owner) { ambiguous = true; break; }
      owner = &person;
    }
    if (owner && !ambiguous && (!owner->head || confidence / 100. > owner->head->confidence)) {
      owner->head = PpeTrackedHead{roi->x, roi->y, std::min(roi->w, width-roi->x),
                                   std::min(roi->h, height-roi->y),
                                   static_cast<float>(confidence / 100.)};
    }
  }
}

void MarkOccludedFeet(std::vector<PpeTrackedPerson>& people) {
  for (auto& person : people) {
    const double x = person.x + .5 * person.width;
    const double y = double(person.y) + person.height;
    person.foot_occluded = std::any_of(people.begin(), people.end(), [&](const auto& other) {
      return other.track_id != person.track_id && x >= other.x &&
          x <= double(other.x) + other.width && y >= other.y &&
          y < double(other.y) + other.height;
    });
  }
}

std::vector<Detection> FindDetections(GstBuffer* buffer, bool include_private,
                                      bool& has_private) {
  static const GQuark human = g_quark_from_static_string("human");
  static const GQuark gesture = g_quark_from_static_string("gesture");
  std::vector<Detection> detections;
  gpointer state = nullptr;
  std::size_t index = 0;
  while (auto* roi = NextRoi(buffer, &state)) {
    const bool tracker_only = roi->roi_type == TrackerOnlyLabel();
    has_private |= tracker_only;
    // The private ROIs will be removed before writing back public IDs.
    const std::size_t roi_index = index;
    if (!tracker_only) ++index;
    if (tracker_only ? !include_private : (roi->roi_type != human && roi->roi_type != gesture))
      continue;
    if (roi->w == 0 || roi->h == 0) continue;
    const GstStructure* params = gst_video_region_of_interest_meta_get_param(roi, kDetectionParam);
    if (!params) continue;
    gdouble confidence = 0.0;
    if (!gst_structure_get_double(params, "confidence", &confidence)) {
      const GValue* value = gst_structure_get_value(params, "confidence");
      if (!value || !G_VALUE_HOLDS_FLOAT(value)) continue;
      confidence = g_value_get_float(value);
    }
    if (std::isfinite(confidence) && confidence >= (include_private ? 10.0 : 0.0) &&
        confidence <= 100.0) {
      detections.push_back({roi->roi_type, roi->x, roi->y, roi->w, roi->h, roi_index, confidence});
    }
  }
  return detections;
}

bool AddSidecarRois(GstBuffer* sidecar, const std::vector<Detection>& detections,
                    guint64 first_token) {
  for (const auto& detection : detections) {
    auto* roi = gst_buffer_add_video_region_of_interest_meta(
        sidecar, "person", detection.x, detection.y, detection.w, detection.h);
    if (!roi) return false;
    // Tokens remain unique across frames because a predicted/lost track can
    // still carry a token from an earlier detection.
    roi->id = static_cast<gint>(first_token++);
    gst_video_region_of_interest_meta_add_param(
        roi, gst_structure_new(kDetectionParam, "confidence", G_TYPE_DOUBLE,
                               detection.confidence, nullptr));
  }
  return true;
}

std::size_t ReadTrackIds(GstBuffer* sidecar, guint64 first_token,
                        std::vector<Detection>& detections) {
  std::size_t matched = 0;
  gpointer state = nullptr;
  while (auto* roi = NextRoi(sidecar, &state)) {
    if (roi->id < 1 || static_cast<guint64>(roi->id) < first_token) continue;
    const guint64 index = static_cast<guint64>(roi->id) - first_token;
    if (index >= detections.size()) continue;
    const GstStructure* params = gst_video_region_of_interest_meta_get_param(roi, kDetectionParam);
    guint tracking_id = 0;
    if (params && gst_structure_get_uint(params, kPpeTrackIdField, &tracking_id) &&
        tracking_id != 0 && detections[index].tracking_id == 0) {
      detections[index].tracking_id = tracking_id;
      ++matched;
    }
  }
  return matched;
}

bool WriteTrackIds(GstBuffer* buffer, const std::vector<Detection>& detections,
                   BufferPtr& copy) {
  if (!gst_buffer_is_writable(buffer)) {
    for (guint i = 0; i < gst_buffer_n_memory(buffer); ++i) {
      if (GST_MEMORY_IS_NO_SHARE(gst_buffer_peek_memory(buffer, i))) return false;
    }
    // Copy the metadata header and share the same video memory.
    copy.reset(gst_buffer_copy(buffer));
    if (!copy) return false;
  }

  gpointer state = nullptr;
  std::size_t index = 0;
  auto it = detections.begin();
  while (it != detections.end()) {
    if (it->label == TrackerOnlyLabel()) {
      ++it;
      continue;
    }
    auto* roi = NextRoi(copy ? copy.get() : buffer, &state);
    if (!roi) break;
    if (index++ != it->roi_index) continue;
    if (it->tracking_id != 0) {
      gst_video_region_of_interest_meta_add_param(
          roi, gst_structure_new(kPpeTrackRoiParam, kPpeTrackIdField, G_TYPE_UINT,
                                 it->tracking_id, nullptr));
    }
    ++it;
  }

  return true;
}

void PrintDiagnostics(const char* camera, guint64 frame,
                      const std::vector<Detection>& detections, std::size_t matched) {
  std::fprintf(stderr, "[PPE_TRACK_FRAME] camera=%s frame=%" G_GUINT64_FORMAT
                       " candidates=%zu tracked=%zu\n",
               camera, frame, detections.size(), matched);
  for (const auto& detection : detections) {
    const std::string id = (matched && detection.tracking_id)
                                ? std::to_string(detection.tracking_id) : "-";
    std::fprintf(stderr, "[PPE_TRACK] camera=%s frame=%" G_GUINT64_FORMAT
                         " label=%s box=%u,%u,%u,%u track_id=%s\n",
                 camera, frame, g_quark_to_string(detection.label),
                 detection.x, detection.y, detection.w, detection.h, id.c_str());
  }
}

void LogFrameBoundary(TrackingProbe& probe, const char* camera, const char* reset_reason,
                      const CameraSession& session, guint64 frame, GstClockTime pts) {
  unsigned& count = reset_reason ? probe.reset_logs : probe.gap_logs;
  if (!probe.diagnostics || count >= kBoundaryLogLimit) return;
  ++count;
  std::fprintf(stderr, "[PPE_TRACK_%s] camera=%s reason=%s frame=%" G_GUINT64_FORMAT
                       " previous_frame=%" G_GUINT64_FORMAT " pts=%" GST_TIME_FORMAT
                       " previous_pts=%" GST_TIME_FORMAT "\n",
               reset_reason ? "RESET" : "GAP", camera, reset_reason ? reset_reason : "discont",
               frame, session.last_frame, GST_TIME_ARGS(pts), GST_TIME_ARGS(session.last_pts));
}

void ResetCamera(TrackingProbe& probe, const std::string& camera, CameraSession& session) {
#ifdef AIBOX_OSNET_PRODUCER
  if (probe.reid_producer) probe.reid_producer->Forget(camera, session.reid_epoch);
#else
  (void)probe;
  (void)camera;
#endif
  session = {};
}

void ObserveStreamEvent(TrackingProbe& probe, GstEvent* event) {
  const char* reason = nullptr;
  switch (GST_EVENT_TYPE(event)) {
    case GST_EVENT_STREAM_START:
      reason = "stream-start";
      break;
    case GST_EVENT_FLUSH_STOP:
      reason = "flush-stop";
      break;
    case GST_EVENT_CAPS: {
      GstCaps* caps = nullptr;
      gst_event_parse_caps(event, &caps);
      const GstStructure* structure = gst_caps_get_structure(caps, 0);
      int width = 0;
      int height = 0;
      if (gst_structure_get_int(structure, "width", &width) &&
          gst_structure_get_int(structure, "height", &height)) {
        if (probe.width && (width != probe.width || height != probe.height)) {
          reason = "geometry-change";
        }
        probe.width = width;
        probe.height = height;
      }
      break;
    }
    default:
      break;
  }
  if (!reason) return;
  for (auto& entry : probe.cameras) {
    if (entry.second.last_frame != 0) {
      LogFrameBoundary(probe, entry.first.c_str(), reason, entry.second, 0, GST_CLOCK_TIME_NONE);
    }
    ResetCamera(probe, entry.first, entry.second);
  }
}

GstPadProbeReturn TrackFrame(GstPad* pad, GstPadProbeInfo* info, TrackingProbe& probe) {
  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buffer) return GST_PAD_PROBE_OK;

  bool has_private = false;
  auto detections = FindDetections(buffer, bool(probe.callback), has_private);
  if (has_private) {
    // Sanitize before every exit, including unknown cameras, duplicates and
    // tracker errors. Detection stores values, not pointers into removed ROIs.
    buffer = gst_buffer_make_writable(buffer);
    GST_PAD_PROBE_INFO_DATA(info) = buffer;
    if (!buffer) return GST_PAD_PROBE_DROP;
    gst_buffer_foreach_meta(buffer, RemoveTrackerOnlyRois, nullptr);
  }
  if (GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_GAP)) return GST_PAD_PROBE_OK;

  const GType frame_api = g_type_from_name("GstAiboxFrameMetaAPI");
  const auto* meta = frame_api == G_TYPE_INVALID ? nullptr :
      reinterpret_cast<const GstAiboxFrameMeta*>(gst_buffer_get_meta(buffer, frame_api));
  const auto camera = (meta && meta->camera_id) ? probe.cameras.find(meta->camera_id)
                                                : probe.cameras.end();
  if (camera == probe.cameras.end() || meta->frame_id == 0) {
    if (!probe.route_error_logged) {
      std::fprintf(stderr, "[PPE_TRACK_ERROR] missing or unknown camera/frame metadata\n");
      probe.route_error_logged = true;
    }
    return GST_PAD_PROBE_OK;
  }

  auto& session = camera->second;
  const char* camera_id = camera->first.c_str();
  const guint64 frame_id = meta->frame_id;
  const GstClockTime pts = GST_CLOCK_TIME_IS_VALID(meta->pts) ? meta->pts : GST_BUFFER_PTS(buffer);
  const bool discont = GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DISCONT);
  const char* reset_reason = nullptr;
  if (frame_id < session.last_frame) {
    reset_reason = "frame-rewind";
  } else if (discont && GST_CLOCK_TIME_IS_VALID(pts) &&
             GST_CLOCK_TIME_IS_VALID(session.last_pts) && pts < session.last_pts &&
             session.last_pts - pts >= kSourcePtsRewind) {
    reset_reason = "pts-rewind";
  }
  if (reset_reason) {
    LogFrameBoundary(probe, camera_id, reset_reason, session, frame_id, pts);
    ResetCamera(probe, camera->first, session);
  } else if (discont && session.last_frame != 0) {
    // Leaky queues mark a discontinuity on the next frame after a drop.
    // A camera's tracker should retain its identity state through those gaps.
    LogFrameBoundary(probe, camera_id, nullptr, session, frame_id, pts);
  }
  if (frame_id == session.last_frame) return GST_PAD_PROBE_OK;

  if (session.next_token + detections.size() > static_cast<guint64>(G_MAXINT) + 1) {
    ResetCamera(probe, camera->first, session);
  }
  session.last_frame = frame_id;
  session.last_pts = pts;

  if (!session.tracker && !session.failed) {
    auto tracker = std::make_unique<Tracker>();
    const std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> caps(
        gst_pad_get_current_caps(pad), gst_caps_unref);
    if (tracker->Start(probe.factory.get(), caps.get(), camera_id, probe.tracker_fps)) {
      session.tracker = std::move(tracker);
    } else {
      std::fprintf(stderr, "[PPE_TRACK_ERROR] camera=%s cannot start tracker\n",
                   camera_id);
      session.failed = true;
    }
  }

  std::size_t matched = 0;
  if (session.tracker) {
    BufferPtr sidecar(gst_buffer_new(), gst_buffer_unref);
    const guint64 first_token = session.next_token;
    if (sidecar && AddSidecarRois(sidecar.get(), detections, first_token)) {
      session.next_token += detections.size();
      GST_BUFFER_PTS(sidecar.get()) = GST_BUFFER_PTS(buffer);
      GST_BUFFER_DURATION(sidecar.get()) = GST_BUFFER_DURATION(buffer);
      BufferPtr result(nullptr, gst_buffer_unref);
      const auto begin = g_get_monotonic_time();
      const GstFlowReturn flow = session.tracker->Track(std::move(sidecar), result);
      probe.tracker_timing[camera->first].Add(g_get_monotonic_time() - begin);
      if (flow == GST_FLOW_OK && result) {
        matched = ReadTrackIds(result.get(), first_token, detections);
      } else {
        std::fprintf(stderr, "[PPE_TRACK_ERROR] camera=%s tracker flow=%s\n",
                     camera_id, gst_flow_get_name(flow));
        session.tracker.reset();
        session.failed = true;
      }
    }
  }

  BufferPtr copy(nullptr, gst_buffer_unref);
  if (matched != 0 && !WriteTrackIds(buffer, detections, copy)) {
    if (!probe.callback) matched = 0;
    if (!probe.write_error_logged) {
      std::fprintf(stderr, "[PPE_TRACK_ERROR] camera=%s cannot update ROI metadata on the shared buffer\n",
                   camera_id);
      probe.write_error_logged = true;
    }
  }
  if (probe.diagnostics) PrintDiagnostics(camera_id, frame_id, detections, matched);
  if (!session.reid_epoch) {
    static std::atomic<uint64_t> next_epoch{1};
    session.reid_epoch = next_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  if (probe.callback) {
    const auto* video = gst_buffer_get_video_meta(buffer);
    const guint width = video ? video->width : probe.width;
    const guint height = video ? video->height : probe.height;
    std::vector<PpeTrackedPerson> people;
    people.reserve(matched);
    for (const auto& d : detections) {
      if (d.label == TrackerOnlyLabel()) {
        ++probe.private_candidates;
        if (d.tracking_id) ++probe.private_matches;
      }
      if (!d.tracking_id || d.x >= width || d.y >= height) continue;
      people.push_back({d.tracking_id, d.x, d.y, std::min(d.w, width - d.x),
                        std::min(d.h, height - d.y), static_cast<float>(d.confidence / 100.0)});
    }
    AttachHeadBoxes(buffer, width, height, people);
    MarkOccludedFeet(people);
    try {
      probe.callback(camera->first, frame_id, pts, width, height, people,
                     copy ? copy.get() : buffer, session.reid_epoch);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[PPE_TRACK_ERROR] camera=%s frame callback failed: %s\n",
                   camera_id, e.what());
    }
  }
#ifdef AIBOX_OSNET_PRODUCER
  if (probe.reid_producer) {
    std::vector<reid::Person> people;
    if (matched) {
      people.reserve(matched);
      for (const auto& detection : detections) {
        if (detection.tracking_id)
          people.push_back({detection.tracking_id, detection.x, detection.y, detection.w, detection.h});
      }
    }
    const std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> caps(
        gst_pad_get_current_caps(pad), gst_caps_unref);
    if (!probe.reid_producer->Process(buffer, caps.get(), camera->first, session.reid_epoch,
                                     frame_id, GST_BUFFER_PTS(buffer), people)) {
      return GST_PAD_PROBE_DROP;
    }
    if (matched) {
      gpointer state = nullptr;
      while (auto* roi = NextRoi(copy ? copy.get() : buffer, &state)) {
        auto* tracking = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
        guint local = 0;
        if (!tracking || !gst_structure_get_uint(tracking, kPpeTrackIdField, &local)) continue;
        for (const auto& person : people) {
          if (person.local_id == local && person.global_id) {
            gst_structure_set(tracking, "global-person-id", G_TYPE_UINT64, person.global_id, nullptr);
            break;
          }
        }
      }
    }
  }
#endif
  if (copy) {
    GST_PAD_PROBE_INFO_DATA(info) = copy.release();
    gst_buffer_unref(buffer);
  }
  return GST_PAD_PROBE_OK;
}

GstPadProbeReturn OnPpeFrame(GstPad* pad, GstPadProbeInfo* info, gpointer data) {
  auto& probe = *static_cast<TrackingProbe*>(data);
  if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) {
    try {
      const auto begin = g_get_monotonic_time();
      const auto result = TrackFrame(pad, info, probe);
      probe.callback_timing.Add(g_get_monotonic_time() - begin);
      return result;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[PPE_TRACK_ERROR] %s\n", e.what());
    }
  } else {
    ObserveStreamEvent(probe, GST_PAD_PROBE_INFO_EVENT(info));
  }
  return GST_PAD_PROBE_OK;
}

}  // namespace

bool AttachPpeTracking(GstElement* ppe_metamux,
                       const std::vector<std::string>& cameras, std::string* error,
                       PpeFrameCallback callback, unsigned tracker_fps) {
  if (!ppe_metamux || cameras.empty()) return Fail(error, "missing PPE metamux or cameras");
  if (callback && (!tracker_fps || tracker_fps > G_MAXINT / 3))
    return Fail(error, "invalid PPE detection frame rate");
  const ObjectPtr<GstPad> pad(gst_element_get_static_pad(ppe_metamux, "src"));
  if (!pad) return Fail(error, "PPE metamux has no source pad");
  auto probe = std::make_unique<TrackingProbe>();
  probe->tracker_fps = callback ? tracker_fps : 0;
  probe->callback = std::move(callback);
  probe->factory = LoadTracker(error);
  if (!probe->factory) return false;
  probe->diagnostics = g_strcmp0(g_getenv("AIBOX_TRACK_DIAGNOSTICS"), "1") == 0;
#ifdef AIBOX_OSNET_PRODUCER
  probe->reid_producer = reid::OsNetProducer::Create();
#endif
  for (const auto& camera : cameras) {
    if (camera.empty()) return Fail(error, "empty PPE camera ID");
    probe->cameras.try_emplace(camera);
  }
  const auto mask = static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
                                                GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM |
                                                GST_PAD_PROBE_TYPE_EVENT_FLUSH);
  if (!gst_pad_add_probe(pad.get(), mask, OnPpeFrame, probe.get(),
                         [](gpointer data) { delete static_cast<TrackingProbe*>(data); })) {
    return Fail(error, "could not install PPE tracking probe");
  }
  probe.release();
  return true;
}

}  // namespace aibox::pipeline
