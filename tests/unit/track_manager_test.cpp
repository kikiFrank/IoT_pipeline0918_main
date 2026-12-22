#include "aibox/adapter/NatsAdapter.hpp"
#include "aibox/detection/CaptureTimestampTracker.hpp"
#include "aibox/pipeline/TrackManager.hpp"

#include <json-glib/json-glib.h>
#include <gst/video/gstvideometa.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include "aibox/media/TrackSampleWriter.hpp"
#include <fstream>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {
using namespace aibox::pipeline;
using namespace std::chrono_literals;
using aibox::detection::CaptureTimestampTracker;
constexpr uint64_t kBase = 1'800'000'000'000;
constexpr guint kWidth = 640, kHeight = 360;
constexpr char kTracks[] = "aibox.pipeline.tracks";
constexpr char kFaces[] = "aibox.pipeline.best_face";

// A single publisher writes here. Assertions inspect the final queue after Stop().
std::vector<std::pair<std::string, std::string>> published;
std::mutex recorder;
std::condition_variable changed;
bool rejoined_ended = false;
unsigned flushes = 0;
bool face_seen = false;

void Check(bool ok, const char* message) {
  if (ok) return;
  std::fprintf(stderr, "TrackManager test failed: %s\n", message);
  std::exit(1);
}

// Mirror the face-inference element's synchronous, mutable ROI request and
// boxed sample signal without loading a camera, QNN or the GPU plugins.
struct TestFace { GstElement parent; };
struct TestFaceClass { GstElementClass parent; };
G_DEFINE_TYPE(TestFace, test_face, GST_TYPE_ELEMENT)
void test_face_init(TestFace*) {}
void test_face_class_init(TestFaceClass* klass) {
  g_signal_new("person-roi", G_TYPE_FROM_CLASS(klass), G_SIGNAL_RUN_LAST, 0, nullptr, nullptr,
               g_cclosure_marshal_VOID__POINTER, G_TYPE_NONE, 1, G_TYPE_POINTER);
  g_signal_new("face-candidate", G_TYPE_FROM_CLASS(klass), G_SIGNAL_RUN_LAST, 0, nullptr, nullptr,
               g_cclosure_marshal_VOID__POINTER, G_TYPE_NONE, 1, G_TYPE_POINTER);
  g_signal_new("face-sample", G_TYPE_FROM_CLASS(klass), G_SIGNAL_RUN_LAST, 0, nullptr, nullptr,
               g_cclosure_marshal_VOID__BOXED, G_TYPE_NONE, 1, GST_TYPE_STRUCTURE);
}

guint Roi(GstElement* element, const char* camera, guint64 frame, guint width = kWidth,
          guint offset = 0) {
  auto* request = gst_structure_new("person-roi", "camera_id", G_TYPE_STRING, camera,
      "pts_ns", G_TYPE_UINT64, frame * GST_SECOND / 8,
      "frame_id", G_TYPE_UINT64, frame, "frame_width", G_TYPE_UINT, width,
      "frame_height", G_TYPE_UINT, kHeight, nullptr);
  g_signal_emit_by_name(element, "person-roi", request);
  guint id = 0;
  if (gst_structure_get_uint(request, "track_id", &id)) {
    guint x, y, w, h;
    Check(gst_structure_get_uint(request, "x", &x) && gst_structure_get_uint(request, "y", &y) &&
          gst_structure_get_uint(request, "width", &w) && gst_structure_get_uint(request, "height", &h) &&
          !((x | y | w | h) & 1u) && x <= 110 + offset && y <= 60 && x + w >= 150 + offset && y + h >= 100 &&
          x + w <= width && y + h <= kHeight, "ROI must be NV12-aligned and cover this face");
  }
  gst_structure_free(request);
  return id;
}

void Face(GstElement* element, const char* camera, guint64 frame, guint id, double quality,
          unsigned component, guint64 epoch = 1, guint64 pts_offset = 0, guint offset = 0) {
  std::array<guint8, 112 * 112 * 3> pixels{};
  std::array<float, aibox::adaface::kFeatureSize> embedding{};
  embedding.at(component) = 3;
  auto* crop = g_bytes_new(pixels.data(), sizeof(pixels));
  auto* feature = g_bytes_new(embedding.data(), sizeof(embedding));
  auto* sample = gst_structure_new("face-sample", "camera_id", G_TYPE_STRING, camera,
      "track_epoch", G_TYPE_UINT64, epoch, "pts_ns", G_TYPE_UINT64, frame * GST_SECOND / 8 + pts_offset,
      "frame_id", G_TYPE_UINT64, frame, "frame_width", G_TYPE_UINT, kWidth,
      "frame_height", G_TYPE_UINT, kHeight, "track_id", G_TYPE_UINT, id,
      "x1", G_TYPE_DOUBLE, 110. + offset, "y1", G_TYPE_DOUBLE, 60.,
      "x2", G_TYPE_DOUBLE, 150. + offset, "y2", G_TYPE_DOUBLE, 100.,
      "quality", G_TYPE_DOUBLE, quality, "score", G_TYPE_DOUBLE, .94,
      "aligned_bgr", G_TYPE_BYTES, crop, "embedding", G_TYPE_BYTES, feature, nullptr);
  gboolean accepted = TRUE;
  gst_structure_set(sample, "geometry", G_TYPE_DOUBLE, .85, nullptr);
  if (LocalTrackSamplesEnabled() && !TrackWireEnabled()) {
    gst_structure_remove_field(sample, "quality");
    g_signal_emit_by_name(element, "face-candidate", sample);
    accepted = FALSE;
    gst_structure_get_boolean(sample, "accepted", &accepted);
    if (std::string(camera) == "overlap") {
      Check(!accepted, "ambiguous owner before FIQA");
      gst_structure_free(sample);
      g_bytes_unref(crop);
      g_bytes_unref(feature);
      return;
    }
    Check(accepted, "unambiguous owner before FIQA");
    gst_structure_remove_field(sample, "accepted");
    gst_structure_set(sample, "quality", G_TYPE_DOUBLE, quality, nullptr);
    g_signal_emit_by_name(element, "face-candidate", sample);
    accepted = FALSE;
    gst_structure_get_boolean(sample, "accepted", &accepted);
    Check(accepted == (frame == 5 || !face_seen), "skip inferior FIQA before AdaFace");
    face_seen = true;
  }
  if (accepted) g_signal_emit_by_name(element, "face-sample", sample);
  gst_structure_free(sample);
  g_bytes_unref(crop);
  g_bytes_unref(feature);
}

void Body(const char* camera, uint64_t epoch, guint frame, guint id, unsigned component = 0) {
  aibox::adaface::Result r{};
  r.request.face_index = id;
  r.request.frame_id = frame;
  g_strlcpy(r.request.camera_id, camera, sizeof(r.request.camera_id));
  r.embedding.at(component) = 2;
  AcceptBody(camera, epoch, r);
}

void Exercise(GstElement* element, CaptureTimestampTracker& stamps) {
  const auto callback = TrackFrames();
  Check(bool(callback), "enabled callback");
  const PpeTrackedPerson person{1, 100, 50, 80, 200, .92f};
  auto next = person;
  next.track_id = 2;
  next.x += 4;
  const auto frame = [&](const char* name, uint64_t id, const std::vector<PpeTrackedPerson>& boxes,
                         uint64_t epoch = 1) {
    stamps.Record(name, id, kBase + id * 125);
    stamps.Take(name, id);  // Detection may consume the timestamp before tracking.
    callback(name, id, id * GST_SECOND / 8, kWidth, kHeight, boxes, nullptr, epoch);
  };
  for (unsigned i = 1; i <= 5; ++i) {
    frame("A", i, {person});  // short interruption, then a new local ID
    frame("C", i, {person});  // simultaneous people must stay separate
    frame("F", i, {person});
    frame("overlap", i, {person, next});
    frame("late", i, {person});
    frame("epoch", i, {person});
    frame("short", std::min(i, 4u), {person, person});
    if (i == 1) {
      for (auto* name : {"A", "C", "epoch", "late"})
        Check(SelectBody(name, 1, i) == 1, "select body on an enabled camera");
      Check(!SelectBody("F", 1, i) && !Roi(element, "A", i), "independent camera roles");
      Check(!Roi(element, "F", 99) && !Roi(element, "F", i, 1280) &&
            Roi(element, "F", i) == 1 && !Roi(element, "F", i), "same-frame ROI and no duplicate");
      Face(element, "F", i, 1, .45, 1);
      const auto owner = Roi(element, "overlap", i);
      Check(owner != 0, "select an overlapping person");
      Face(element, "overlap", i, owner, .99, 1);
      Body("C", 1, 1, 1);
    }
    if (i == 4) {
      Body("A", 1, 2, 1, 1);  // not the requested frame
      Body("A", 1, 1, 1);     // delayed but still valid
      Body("A", 1, 1, 1, 1);  // duplicate
      Face(element, "F", 2, 1, .99, 1);  // no ROI selected for this frame
    }
  }
  std::this_thread::sleep_for(400ms);  // camera-level OSNet and ROI rate limits
  frame("A", 6, {});
  frame("B", 7, {next});
  frame("A", 7, {next});
  frame("C", 7, {person, next});
  for (auto* name : {"B", "A", "C"}) {
    Check(SelectBody(name, 1, 7) == 2, "select a new fragment before a refresh");
    Body(name, 1, 7, 2);
  }
  for (unsigned i = 8; i <= 11; ++i) {
    frame("A", i, {next});
    frame("B", i, {next});
    frame("C", i, {person, next});
  }
  Check(Roi(element, "F", 5) == 1, "request the best face frame");
  frame("F", 6, {person});
  Face(element, "F", 5, 2, .98, 1);  // wrong owner
  Face(element, "F", 5, 1, .98, 1, 2);     // another tracker epoch
  Face(element, "F", 5, 1, .98, 1, 1, 1);  // another buffer with the same frame number
  Face(element, "F", 5, 1, .87, 3);
  Face(element, "F", 1, 1, .60, 2);  // older, poorer result returns last
  for (unsigned i = 1; i <= 5; ++i) {
    frame("epoch", i, {person}, 2);
    if (i == 1) {
      Check(SelectBody("epoch", 2, 1) == 1, "new session can sample again");
      Body("epoch", 1, 1, 1, 1);
      Body("epoch", 2, 1, 1);
    }
  }
  std::this_thread::sleep_for(400ms);  // ensure the reconnected ID publishes a periodic update
  frame("A", 12, {next});
  std::this_thread::sleep_for(1400ms);  // same epoch, over two seconds since request
  Body("late", 1, 1, 1);
  std::unique_lock lock(recorder);
  Check(changed.wait_for(lock, 5s, [] { return rejoined_ended; }),
        "idle camera must end the rejoined track before Stop()");
}

void Replay(GstElement* element, CaptureTimestampTracker& stamps,
            aibox::adapter::NatsAdapter& bus, const char* keep) {
  namespace fs = std::filesystem;
  std::string path = ((keep ? fs::path(keep) : fs::temp_directory_path()) / "replay-XXXXXX").string();
  Check(mkdtemp(path.data()), "private replay output");
  TrackingRun run(bus, path);
  auto callback = TrackFrames();
  auto image = std::make_shared<aibox::media::SampleImage>();
  image->width = 80;
  image->height = 200;
  image->rgb.resize(80*200*3, 128);
  const auto frame = [&](const char* camera, unsigned number, guint id, unsigned epoch) {
    stamps.Record(camera, number, kBase + number*125);
    std::vector<PpeTrackedPerson> people{{id, 100, 50, 80, 200, .92f}};
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> buffer(gst_buffer_new(), gst_buffer_unref);
    GST_BUFFER_PTS(buffer.get()) = number * GST_SECOND/8;
    auto* roi = gst_buffer_add_video_region_of_interest_meta(buffer.get(), "human", 100, 50, 80, 200);
    auto* tracking = gst_structure_new(kPpeTrackRoiParam, kPpeTrackIdField, G_TYPE_UINT, id,
                                      "global-person-id", G_TYPE_UINT64, guint64{999}, nullptr);
    gst_video_region_of_interest_meta_add_param(roi, tracking);
    Check(!DisplayPersonId(tracking), "never display tracker or legacy association IDs");
    callback(camera, number, number * GST_SECOND/8, kWidth, kHeight, people, buffer.get(), epoch);
    if (number == 1) Check(!DisplayPersonId(tracking), "new session starts with no label");
    return DisplayPersonId(tracking);
  };
  const auto confirmed = [&](const char* camera, guint id, unsigned epoch) {
    for (unsigned n = 7; n < 107; ++n) {
      if (auto value = frame(camera, n, id, epoch)) return value;
      std::this_thread::sleep_for(10ms);
    }
    Check(false, "missing confirmed identity on the public ROI");
    return guint64{0};
  };
  const auto body = [&](const char* camera, unsigned number, guint id, unsigned epoch, unsigned axis) {
    const auto pts = number * GST_SECOND/8;
    uint64_t token = 0;
    Check(SelectBody(camera, epoch, number, pts, &token) == id && token, "bind replay request");
    aibox::adaface::Result r{};
    r.request.face_index = id;
    r.request.frame_id = number;
    g_strlcpy(r.request.camera_id, camera, sizeof(r.request.camera_id));
    r.embedding[7] = 1;
    r.request.pts_ns = pts + 1;
    AcceptBody(camera, epoch, r, token, image);
    r.request.pts_ns = pts;
    AcceptBody(camera, epoch, r, token + 1, image);
    r.embedding[7] = 0;
    r.embedding[axis] = 1;
    AcceptBody(camera, epoch, r, token, image);
    AcceptBody(camera, epoch, r, token, image);
  };
  for (unsigned i = 1; i <= 5; ++i) {
    for (const auto name : {"A", "B", "F"}) frame(name, i, 1, 1);
    if (i < 4) frame("C", i, 1, 1);
    if (i == 1) {
      stamps.Record("overlap", i, kBase + 125);
      callback("overlap", i, GST_SECOND/8, kWidth, kHeight,
               {{1, 100, 50, 80, 200, .92f}, {2, 101, 50, 80, 200, .92f}}, nullptr, 1);
      const auto selected = Roi(element, "overlap", i);
      Check(selected, "ambiguous ROI selected");
      Face(element, "overlap", i, selected, .99, 1);
      Check(Roi(element, "F", i) == 1, "first face ROI");
      Face(element, "F", i, 1, -.5, 3);
      body("A", i, 1, 1, 0);
      body("B", i, 1, 1, 0);
      body("C", i, 1, 1, 1);
    }
  }
  std::this_thread::sleep_for(650ms);
  for (auto name : {"A", "B"}) {
    frame(name, 6, 1, 1);
    body(name, 6, 1, 1, 0);
  }
  frame("C", 4, 1, 1);
  body("C", 4, 1, 1, 1);
  std::this_thread::sleep_for(100ms);
  frame("C", 5, 1, 1);  // first decision at the fifth observation
  std::this_thread::sleep_for(650ms);
  body("C", 5, 1, 1, 1);  // new identities require a third sample
  for (const auto name : {"A", "B"}) {
    frame(name, 7, 1, 1);
    body(name, 7, 1, 1, 0);
  }
  Check(Roi(element, "F", 5) == 1, "second face ROI");
  Face(element, "F", 5, 1, -.1, 4);
  Face(element, "F", 1, 1, -.5, 3);
  const auto first = confirmed("A", 1, 1);
  Check(first == confirmed("B", 1, 1), "same gallery label across cameras");
  Check(first != confirmed("C", 1, 1), "independent labels for different embeddings");
  // Keep the gallery but close local tracks. Reuse the frame counter and
  // simulate a new tracker session on a looping source.
  std::unique_lock lock(recorder);
  Check(changed.wait_for(lock, 6s, [] { return rejoined_ended; }), "first loop ended");
  lock.unlock();
  for (unsigned i = 1; i <= 5; ++i) {
    frame("A", i, 23, 2);
    if (i == 1) body("A", i, 23, 2, 0);
  }
  std::this_thread::sleep_for(650ms);
  frame("A", 6, 23, 2);
  body("A", 6, 23, 2, 0);
  Check(first == confirmed("A", 23, 2) && first != 23, "reuse label across tracker IDs");
  lock.lock();
  Check(changed.wait_for(lock, 6s, [] {
    return std::count_if(published.begin(), published.end(), [](const auto& entry) {
      return entry.second.find("\"camera_id\":\"A\"") != std::string::npos &&
             entry.second.find("\"event\":\"end\"") != std::string::npos;
    }) == 2;
  }), "second loop ended");
  lock.unlock();
  run.Stop();
  Check(!published.empty(), "continue position messages");
  for (const auto& [subject, payload] : published)
    Check(subject == kTracks && payload.find("embedding") == std::string::npos &&
          payload.find("crop") == std::string::npos, "local samples stay off NATS");
  std::set<std::string> sessions, tracks, same, other;
  unsigned faces = 0, bodies = 0;
  for (const auto& file : fs::recursive_directory_iterator(path)) {
    if (file.path().filename() != "sample.json") continue;
    auto dir = file.path().parent_path();
    std::ifstream json(file.path());
    const std::string text((std::istreambuf_iterator<char>(json)), {});
    std::unique_ptr<JsonNode, decltype(&json_node_free)> node(
        json_from_string(text.c_str(), nullptr), json_node_free);
    Check(node && JSON_NODE_HOLDS_OBJECT(node.get()), "valid committed JSON");
    auto* row = json_node_get_object(node.get());
    const std::string camera = json_object_get_string_member(row, "camera_id");
    bool face = camera == "F";
    Check(fs::file_size(dir/"sample.jpg") > 100 && fs::file_size(dir/"sample.npy") >= 2048,
          "committed group complete");
    std::ifstream npy(dir/"sample.npy", std::ios::binary);
    npy.seekg(-2048, std::ios::end);
    std::array<float, 512> data{};
    npy.read(reinterpret_cast<char*>(data.data()), sizeof(data));
    Check(data[face ? 4 : camera == "C" ? 1 : 0] == 1 &&
          json_object_get_int_member(row, "frame_id") == (face ? 5 : 1), "winning same-frame vector");
    if (face) { ++faces; continue; }
    ++bodies;
    Check(!json_object_get_null_member(row, "box_person_id"), "two observations bind an identity");
    (camera == "C" ? other : same).insert(json_object_get_string_member(row, "box_person_id"));
    if (camera == "A") {
      sessions.insert(json_object_get_string_member(row, "session_id"));
      tracks.insert(json_object_get_string_member(row, "track_id"));
    }
  }
  Check(faces == 1 && bodies == 4 && sessions.size() == 2 && tracks.size() == 2 &&
        same.size() == 1 && other.size() == 1 && same != other, "replay and cross-camera identity");
  if (keep) std::printf("replay_path=%s\n", path.c_str());
  else fs::remove_all(path);
}

void ProvisionalAndCorrection(CaptureTimestampTracker& stamps, aibox::adapter::NatsAdapter& bus) {
  stamps.Record("clock", 1, kBase);
  stamps.Record("clock", 2, kBase - 500);
  const auto before = stamps.LookupTime("clock", 1);
  const auto after = stamps.LookupTime("clock", 2);
  Check(before.monotonic_ms && after.monotonic_ms >= before.monotonic_ms &&
        before.unix_ms == kBase && after.unix_ms == kBase - 500, "wall correction independent of ReID clock");
  g_setenv("AIBOX_BODY_CAMERAS", "A,B,C", TRUE);
  g_setenv("AIBOX_OSNET_CAMERA_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_PENDING_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_BOUND_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_UNCERTAIN_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_PENDING_TIMEOUT_MS", "100", TRUE);
  TrackingRun run(bus);
  auto callback = TrackFrames();
  auto image = std::make_shared<aibox::media::SampleImage>();
  image->width = 80;
  image->height = 200;
  image->rgb.resize(80*200*3, 128);
  std::map<std::string, unsigned> frames;
  const auto push = [&](const char* camera, const std::array<float, 512>* embedding = nullptr,
                        guint local_id = 1, bool include_previous = false) {
    using Buffer = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;
    const unsigned number = ++frames[camera];
    const auto pts = number * GST_SECOND/8;
    stamps.Record(camera, number, kBase + number*125);
    Buffer buffer(gst_buffer_new(), gst_buffer_unref);
    GST_BUFFER_PTS(buffer.get()) = pts;
    auto* roi = gst_buffer_add_video_region_of_interest_meta(buffer.get(), "human", 100, 50, 80, 200);
    auto* tracking = gst_structure_new(kPpeTrackRoiParam, kPpeTrackIdField, G_TYPE_UINT, local_id, nullptr);
    gst_video_region_of_interest_meta_add_param(roi, tracking);
    std::vector<PpeTrackedPerson> people{{local_id, 100, 50, 80, 200, .92f}};
    if (include_previous) people.push_back({2, 300, 50, 80, 200, .92f});
    callback(camera, number, pts, kWidth, kHeight, people, buffer.get(), 8);
    if (embedding) {
      uint64_t token = 0;
      for (unsigned attempt = 0; attempt < 20 && !token; ++attempt) {
        if (SelectBody(camera, 8, number, pts, &token)) break;
        std::this_thread::sleep_for(5ms);
      }
      Check(token != 0, "obtain provisional-test sample slot");
      aibox::adaface::Result result{};
      result.request.face_index = local_id;
      result.request.frame_id = number;
      result.request.pts_ns = pts;
      g_strlcpy(result.request.camera_id, camera, sizeof(result.request.camera_id));
      result.embedding = *embedding;
      AcceptBody(camera, 8, result, token, image);
      std::this_thread::sleep_for(8ms);
    }
    return std::pair(DisplayPersonId(tracking), DisplayTemporaryId(tracking));
  };
  const auto identify = [&](const char* camera, const std::array<float, 512>& feature) {
    for (unsigned i = 0; i < 5; ++i) push(camera);
    for (unsigned i = 0; i < 3; ++i) push(camera, &feature);
    return push(camera);
  };
  std::array<float, 512> first{}, second{}, ambiguous{};
  first[0] = 1;
  second[1] = 1;
  ambiguous[0] = .66f;
  ambiguous[2] = std::sqrt(1.f - .66f*.66f);
  const auto a = identify("A", first), b = identify("B", second);
  Check(a.first && b.first && a.first != b.first, "two distinct confirmed identities");
  const auto c = identify("C", ambiguous);
  Check(!c.first && c.second, "uncertain track displays only a provisional ReID label");
  push("C", &first);
  push("C", &first);
  Check(push("C").first == a.first && !push("C").second, "consistent recent evidence confirms provisional");
  push("C", &second);
  push("C", &second);
  Check(push("C").first == a.first, "two conflicting samples cannot change a confirmed identity");
  push("C", &second);
  Check(push("C").first == b.first, "three coherent contradictions correct the binding");
  run.Stop();
  g_setenv("AIBOX_OSNET_EVIDENCE_POLICY", "1", TRUE);
  g_setenv("AIBOX_OSNET_MAX_PENDING_EMBEDDINGS", "2", TRUE);
  TrackingRun fragments(bus);
  callback = TrackFrames();
  const auto origin = identify("A", first);
  Check(origin.first, "seed fragment");
  for (unsigned i = 0; i < 5; ++i) push("A", nullptr, 2);
  push("A", &first, 2);
  Check(!push("A", nullptr, 2).first, "one sample cannot take a reserved identity");
  push("A", &first, 2);
  Check(push("A", nullptr, 2).first == origin.first, "late samples repair a published fragment");
  push("A", nullptr, 3, true);
  for (unsigned i = 0; i < 5; ++i) push("A", nullptr, 3);
  push("A", &first, 3);
  push("A", &first, 3);
  Check(push("A", nullptr, 3).first != origin.first, "coframe blocks even a perfect appearance match");
  fragments.Stop();
}

#include "../face_reid/20261220_actor_slots/actor_replay.inc"

struct Life {
  std::set<std::string> starts, ends, sessions;
  unsigned updates = 0, embeddings = 0;
};

void Validate() {
  std::map<std::string, Life> life;
  std::string face_track, face_session;
  unsigned faces = 0;
  for (const auto& [subject, payload] : published) {
    std::unique_ptr<JsonNode, decltype(&json_node_free)> node(
        json_from_string(payload.c_str(), nullptr), json_node_free);
    Check(node && JSON_NODE_HOLDS_OBJECT(node.get()), "each payload is JSON");
    auto* root = json_node_get_object(node.get());
    const std::string name = json_object_get_string_member(root, "camera_id");
    auto* rows = json_object_get_array_member(root, "objects");
    const auto count = json_array_get_length(rows);
    if (subject == kFaces) {
      Check(name == "F" && count == 1 && ++faces == 1, "only one unambiguous best face");
      auto* row = json_array_get_object_element(rows, 0);
      face_track = json_object_get_string_member(row, "track_id");
      auto* attr = json_object_get_object_member(row, "attributes");
      face_session = json_object_get_string_member(attr, "session_id");
      auto* face = json_object_get_object_member(row, "face");
      auto* feature = json_object_get_object_member(face, "embedding");
      auto* vector = json_object_get_array_member(feature, "vector");
      Check(json_object_get_int_member(attr, "frame_id") == 5 &&
            json_object_get_int_member(attr, "timestamp_ms") == gint64(kBase + 625) &&
            std::abs(json_object_get_double_member(face, "quality") - .87) < 1e-6 &&
            json_array_get_length(vector) == 512 && json_array_get_double_element(vector, 3) == 1,
            "quality, embedding and timestamp must come from the winning face");
      auto* crop = json_object_get_object_member(row, "crop");
      gsize length = 0;
      auto* jpeg = g_base64_decode(json_object_get_string_member(crop, "data"), &length);
      Check(length > 4 && jpeg[0] == 0xff && jpeg[1] == 0xd8 && jpeg[length - 1] == 0xd9,
            "best face carries a JPEG crop");
      g_free(jpeg);
      continue;
    }
    Check(subject == kTracks, "expected tracks topic");
    auto& state = life[name];
    const std::string session = json_object_get_string_member(root, "session_id");
    Check(!session.empty() && !state.sessions.count(session), "no rows after session_end");
    if (!count) {
      Check(std::string(json_object_get_string_member(root, "event")) == "session_end",
            "empty rows close the session");
      state.sessions.insert(session);
      continue;
    }
    const auto frame = json_object_get_int_member(root, "frame_id");
    for (guint i = 0; i < count; ++i) {
      auto* row = json_array_get_object_element(rows, i);
      const std::string id = json_object_get_string_member(row, "id");
      const std::string event = json_object_get_string_member(row, "event");
      if (event == "start") {
        Check((frame == 5 || frame == 11) && state.starts.insert(id).second,
              "exactly one start after five distinct frames");
      } else {
        Check(state.starts.count(id) && !state.ends.count(id), "event outside its lifetime");
        if (event == "end") state.ends.insert(id);
        else { Check(event == "update", "unknown event"); ++state.updates; }
      }
      Check(json_object_get_null_member(row, "foot_point") == (name == "F" || name == "overlap"),
            "half-body cameras cannot supply a reliable foot point");
      if (json_object_has_member(row, "embedding")) {
        ++state.embeddings;
        auto* vector = json_object_get_array_member(row, "embedding");
        const auto sample = json_object_get_int_member(row, "sample_frame_id");
        Check(json_array_get_length(vector) == 512 && json_array_get_double_element(vector, 0) == 1 &&
              json_object_get_int_member(row, "sample_timestamp_ms") == gint64(kBase) + 125 * sample &&
              sample == (name == "B" || frame > 5 ? 7 : 1),
              "only the requested normalized body vector with original sample time");
      }
    }
  }
  for (auto* name : {"A", "B", "C", "F", "overlap", "epoch", "late", "short"}) {
    const auto& s = life.at(name);
    const std::string key = name;
    const bool two = key == "epoch" || key == "C" || key == "overlap";
    const unsigned expected = key == "short" ? 0 : (two ? 2 : 1);
    Check(s.starts.size() == expected && s.ends == s.starts &&
          s.sessions.size() == (key == "epoch" ? 2 : 1), "balanced lifetimes and sessions");
  }
  Check(life.at("A").updates && life.at("A").embeddings == 2 &&
        life.at("B").embeddings == 1 && life.at("C").embeddings == 2 &&
        life.at("A").starts != life.at("B").starts, "rejoin only inside one camera without overlap");
  Check(life.at("late").embeddings == 0 && life.at("epoch").embeddings == 1,
        "discard old-session and expired results");
  Check(faces == 1 && life.at("F").starts.count(face_track) && life.at("F").sessions.count(face_session),
        "best face belongs to its track and session");
}
void Uplink(GstElement* element, CaptureTimestampTracker& stamps, aibox::adapter::NatsAdapter& bus) {
  TrackingRun run(bus);
  auto callback = TrackFrames();
  PpeTrackedPerson person{1, 100, 40, 80, 220, .96f,
                          PpeTrackedHead{110, 45, 40, 55, .91f}};
  const auto frame = [&](const char* camera, uint64_t id, std::vector<PpeTrackedPerson> people,
                         uint64_t epoch = 1) {
    stamps.Record(camera, id, kBase + id * 125);
    callback(camera, id, id * GST_SECOND / 8, kWidth, kHeight, people, nullptr, epoch);
  };
  const auto body = [&](uint64_t id, bool expected) {
    uint64_t request = 0;
    const auto pts = id * GST_SECOND / 8;
    const auto selected = SelectBody("F", 1, id, pts, &request);
    const auto track = static_cast<uint32_t>(selected);
    Check((track == 1 && request != 0) == expected, "first / every tenth processed frame");
    if (!expected) return;
    auto image = std::make_shared<aibox::media::SampleImage>();
    image->width = 80;
    image->height = 220;
    image->rgb.resize(80 * 220 * 3);
    for (unsigned i=0; i<80*220; ++i)
      for (unsigned channel=0; channel<3; ++channel)
        image->rgb[i*3+channel] = ((i/80+i%80)&1) ? 255 : 0;
    aibox::adaface::Result r{};
    r.request.face_index = track;
    r.request.frame_id = id;
    r.request.pts_ns = pts;
    g_strlcpy(r.request.camera_id, "F", sizeof(r.request.camera_id));
    r.embedding[1] = 2;
    AcceptBody("F", 1, r, request, image);
  };
  frame("F", 1, {person});
  body(1, true);
  Check(Roi(element, "F", 1) == 1, "first face ROI");
  Face(element, "F", 1, 1, .72, 0);
  for (uint64_t id = 2; id <= 11; ++id) {
    if (id == 3 || id == 7 || id == 11) std::this_thread::sleep_for(505ms);
    auto peer = person;
    peer.track_id = 2;
    peer.x = 300;
    frame("F", id, id == 3 ? std::vector<PpeTrackedPerson>{person,peer} :
                             std::vector<PpeTrackedPerson>{person});
    if (id == 10 || id == 11) body(id, id == 11);
    if (id == 7 || id == 11) {
      Check(Roi(element, "F", id) == 1, "later face ROI");
      Face(element, "F", id, 1, id == 7 ? .80 : .96, static_cast<unsigned>(id));
    }
  }
  std::this_thread::sleep_for(100ms);
  frame("F", 12, {person});
  for (uint64_t id = 13; id <= 45; ++id) frame("F", id, {});
  {
    std::lock_guard lock(recorder);
    Check(std::none_of(published.begin(), published.end(), [](const auto& packet) {
      return packet.second.find("\"frame_id\":12,") != std::string::npos &&
             packet.second.find("\"event\":\"end\"") != std::string::npos;
    }), "track cannot end on the 33rd miss");
  }
  frame("F", 46, {});
  Check(Roi(element, "F", 46) == 0, "no body ROI after misses");
  // A new frame permits an unassociated face request after the camera throttle.
  std::this_thread::sleep_for(215ms);
  frame("F", 47, {});
  auto* request = gst_structure_new("person-roi", "camera_id", G_TYPE_STRING, "F",
      "frame_id", G_TYPE_UINT64, guint64(47), "pts_ns", G_TYPE_UINT64, 47 * GST_SECOND / 8,
      "frame_width", G_TYPE_UINT, kWidth, "frame_height", G_TYPE_UINT, kHeight, nullptr);
  g_signal_emit_by_name(element, "person-roi", request);
  gboolean solo = FALSE;
  Check(gst_structure_get_boolean(request, "face_only", &solo) && solo, "unassociated face route");
  gst_structure_free(request);
  Face(element, "F", 47, 0, .81, 3);
  frame("M", 1, {person});
  std::this_thread::sleep_for(1100ms);
  frame("M", 5, {});
  std::this_thread::sleep_for(350ms);
  run.Stop();
  auto parser = std::unique_ptr<JsonParser,decltype(&g_object_unref)>(json_parser_new(), g_object_unref);
  std::string first_id;
  std::set<gint64> faces, bodies;
  unsigned person_ends = 0, solo_starts = 0, solo_ends = 0, session_ends = 0;
  bool reused = false, feet = false, co_visible = false, occupancy = false, empty = false;
  for (const auto& [subject, packet] : published) {
    Check(subject != kFaces && packet.size() <= 120*1024, "only contract uplink subjects and size");
    Check(json_parser_load_from_data(parser.get(), packet.c_str(), -1, nullptr), "valid uplink JSON");
    auto* top = json_node_get_object(json_parser_get_root(parser.get()));
    if (subject == "aibox.pipeline.status") {
      auto* cameras = json_object_get_array_member(top, "cameras");
      for (guint i=0; i<json_array_get_length(cameras); ++i) {
        auto* camera = json_array_get_object_element(cameras, i);
        if (std::string(json_object_get_string_member(camera, "camera_id")) != "M" ||
            json_object_get_null_member(camera, "occupied")) continue;
        if (json_object_get_boolean_member(camera, "occupied")) occupancy = true;
        else empty = true;
      }
      continue;
    }
    Check(subject == kTracks && std::string(json_object_get_string_member(top,"camera_id")) == "F",
          "M1 only sends local status");
    auto* rows = json_object_get_array_member(top,"objects");
    if (!json_array_get_length(rows)) { ++session_ends; continue; }
    for (guint i=0; i<json_array_get_length(rows); ++i) {
      auto* row = json_array_get_object_element(rows,i);
      const std::string event = json_object_get_string_member(row,"event");
      const auto id = json_object_get_string_member(row,"id");
      auto* face = json_object_has_member(row,"face") ? json_object_get_object_member(row,"face") : nullptr;
      if (std::string(json_object_get_string_member(row,"type")) == "face") {
        Check(json_object_get_null_member(row,"bbox") && !json_object_has_member(row,"embedding"),
              "face-only has no body geometry");
        if (event=="start") ++solo_starts;
        if (event=="end") ++solo_ends;
        continue;
      }
      if (event=="start" && json_object_get_int_member(top,"frame_id")==1) {
        first_id=id;
        feet=json_object_get_boolean_member(row,"foot_point_valid") &&
             !json_object_get_null_member(row,"head_bbox");
      }
      if (first_id!=id) continue;
      co_visible = co_visible || json_array_get_length(json_object_get_array_member(row,"covisible_track_ids"))>0;
      if (json_object_has_member(row,"embedding")) {
        const auto sample = json_object_get_int_member(row,"embedding_frame_id");
        Check(sample==1 || sample==11, "body capture is the selected source frame");
        Check(json_array_get_length(json_object_get_array_member(row,"embedding"))==512, "512-D OSNet");
        bodies.insert(json_object_get_int_member(row,"sample_index"));
      }
      if (event=="end") {
        ++person_ends;
        Check(json_object_get_int_member(top,"frame_id")==12 &&
              json_object_get_int_member(top,"timestamp_ms")==gint64(kBase+12*125),
              "end retains the original last observation after miss 34");
        Check(face && json_object_has_member(face,"crop_jpeg"), "closing JPEG inline");
        reused = faces.count(json_object_get_int_member(face,"sample_index")) == 1 &&
                 json_object_get_int_member(face,"frame_id")==11;
      } else if (face) {
        Check(!json_object_has_member(face,"crop_jpeg"), "JPEG only on end");
        faces.insert(json_object_get_int_member(face,"sample_index"));
      }
    }
  }
  Check(TrackingInputFps("M") == 2 && TrackingInputFps("F") == 8, "camera analysis cadence");
  Check(feet && co_visible && person_ends==1 && faces.size()==3 && bodies.size()==2 && reused &&
        solo_starts==1 && solo_ends==1 && session_ends==1 && occupancy && empty,
        "complete wire contract across body, face, closeup and M1");
}

}  // namespace

namespace aibox::adapter {
NatsAdapter::NatsAdapter() = default;
NatsAdapter::~NatsAdapter() = default;
bool NatsAdapter::IsAvailable() const { return true; }
bool NatsAdapter::Flush(int64_t) { ++flushes; return true; }
bool NatsAdapter::Publish(const std::string& subject, const std::string& payload) {
  std::lock_guard lock(recorder);
  published.emplace_back(subject, payload);
  if (subject == kTracks && payload.find("\"camera_id\":\"A\"") != std::string::npos &&
      payload.find("\"event\":\"end\"") != std::string::npos) {
    rejoined_ended = true;
    changed.notify_one();
  }
  return true;
}
}  // namespace aibox::adapter

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  g_unsetenv("AIBOX_ACTOR_GALLERY");
  g_setenv("AIBOX_TRACKS_ENABLED", "0", TRUE);
  Check(!TrackFrames(), "disabled by configuration");
  g_setenv("AIBOX_TRACKS_ENABLED", "1", TRUE);
  g_setenv("AIBOX_FACE_CAMERAS", "F,overlap", TRUE);
  g_setenv("AIBOX_BODY_CAMERAS", "A,B,C,epoch,late", TRUE);
  const bool actors = argc >= 2 && std::string(argv[1]) == "--actors";
  const bool local = actors || (argc >= 2 && std::string(argv[1]) == "--replay");
  g_setenv("AIBOX_LOCAL_SAMPLE_OUTPUT", local ? "1" : "0", TRUE);
  const bool uplink = argc >= 2 && std::string(argv[1]) == "--uplink";
  g_setenv("AIBOX_TRACK_WIRE", uplink ? "1" : "0", TRUE);
  if (actors) {
    g_setenv("AIBOX_FACE_CAMERAS", "F,B,C,D", TRUE);
    g_setenv("AIBOX_BODY_CAMERAS", "F,B,C,D", TRUE);
  }
  if (uplink) {
    g_setenv("AIBOX_FACE_CAMERAS", "F", TRUE);
    g_setenv("AIBOX_BODY_CAMERAS", "F", TRUE);
    g_setenv("AIBOX_TRACK_FACE_ONLY_CAMERAS", "F", TRUE);
    g_setenv("AIBOX_TRACK_OCCUPANCY_CAMERAS", "M", TRUE);
    g_setenv("AIBOX_TRACK_FACE_CROP", "1", TRUE);
  }
  auto* element = GST_ELEMENT(g_object_new(test_face_get_type(), nullptr));
  Check(AttachTrackSignals(element), "attach ROI and face signals");
  aibox::adapter::NatsAdapter bus;
  CaptureTimestampTracker stamps;
  CaptureTimestampTracker::SetProcessInstance(&stamps);
  if (actors) {
    ActorReplay(element, stamps, bus);
    CaptureTimestampTracker::SetProcessInstance(nullptr);
    gst_object_unref(element);
    return 0;
  }
  if (uplink) {
    Uplink(element, stamps, bus);
    CaptureTimestampTracker::SetProcessInstance(nullptr);
    gst_object_unref(element);
    return 0;
  }
  if (local) {
    Replay(element, stamps, bus, argc == 3 ? argv[2] : nullptr);
    ProvisionalAndCorrection(stamps, bus);
    CaptureTimestampTracker::SetProcessInstance(nullptr);
    gst_object_unref(element);
    return 0;
  }
  TrackingRun run(bus);
  Exercise(element, stamps);
  run.Stop();
  run.Stop();
  Body("A", 1, 7, 2);
  Check(!SelectBody("A", 1, 7) && !Roi(element, "F", 5) && flushes == 1, "idempotent stop");
  CaptureTimestampTracker::SetProcessInstance(nullptr);
  gst_object_unref(element);
  Validate();
}
