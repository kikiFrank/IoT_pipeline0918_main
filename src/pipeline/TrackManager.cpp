#include "aibox/pipeline/TrackManager.hpp"

#include "aibox/adapter/NatsAdapter.hpp"
#include "aibox/detection/CaptureTimestampTracker.hpp"
#include "aibox/media/TrackSampleWriter.hpp"
#include "aibox/reid/ActorGallery.hpp"
#include "aibox/reid/GroundAssociation.hpp"

#include <atomic>
#include <optional>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <string_view>
#include <tuple>
#include <jpeglib.h>
#include <gst/video/gstvideometa.h>
#include <json-glib/json-glib.h>

namespace aibox::pipeline {
namespace {
using Person = PpeTrackedPerson;
using Feature = std::array<float, adaface::kFeatureSize>;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using namespace std::chrono_literals;
constexpr size_t kTrackLimit = 128;
constexpr size_t kCropBytes = 112 * 112 * 3;
constexpr size_t kTrackPayloadLimit = 120 * 1024;
constexpr unsigned kPersonMissLimit = 34;
constexpr unsigned kBodyFrameInterval = 10;
constexpr auto kFaceAbsence = 3s;
constexpr double kMinBodyQuality = .55;
constexpr double kMinFaceQuality = .65;
constexpr unsigned kPendingBodySamples = 4;
constexpr size_t kCrowdedTracks = 10;

uint64_t UnixMillis() {
  return static_cast<uint64_t>(g_get_real_time() / 1000);
}

std::string Owned(gchar* s) {
  std::unique_ptr<gchar, decltype(&g_free)> free(s, g_free);
  return s ? s : "";
}

std::string Quote(const std::string& value) {
  auto* node = json_node_new(JSON_NODE_VALUE);
  json_node_set_string(node, value.c_str());
  auto json = Owned(json_to_string(node, FALSE));
  json_node_free(node);
  return json;
}

std::set<std::string> Cameras(const char* name) {
  const auto* env = g_getenv(name);
  std::istringstream input(env ? env : "");
  std::set<std::string> result;
  for (std::string id; std::getline(input, id, ',');)
    if (!id.empty()) result.insert(id);
  return result;
}

struct Frame {
  uint64_t id = 0, ms = 0;
  guint w = 0, h = 0;
  GstClockTime pts = GST_CLOCK_TIME_NONE;
  uint64_t monotonic_ms = 0;
};

struct Sample {
  Frame frame;
  guint selected = 0;
  std::vector<Person> people;
  bool face_only = false;
};

using Point = std::array<double, 2>;

bool BottomTruncated(const Person& box, guint height) {
  return double(box.y) + box.height >= .95 * height;
}

bool FullBody(const Person& box, guint height) {
  return box.width && box.height >= 1.5 * box.width && !BottomTruncated(box, height);
}

std::optional<Point> Foot(const Person& box, guint height) {
  if (!FullBody(box, height) || box.foot_occluded) return {};
  return Point{box.x + .5 * box.width, double(box.y) + box.height};
}

struct Face {
  Frame frame;
  std::optional<Person> person_box;
  std::optional<Point> foot;
  double quality, score, x1, y1, x2, y2;
  double geometry = 0;
  Feature vector;
  std::array<guint8, kCropBytes> bgr;
};

struct Body {
  Feature vector;
  Frame frame;
  Person box{};
  std::optional<Point> foot;
  double quality = 0;
  uint64_t index = 0;
};

struct Track {
  std::string id = Owned(g_uuid_string_random());
  Person box{};
  Frame frame{}, requested{};
  Time seen{}, first_seen{}, last_attempt{}, last_body{}, last_face{};
  Time enrollment_since{};
  Time previous_attempt{};
  uint64_t body_request = 0;
  GstClockTime body_pts = GST_CLOCK_TIME_NONE;
  double body_overlap = 0;
  Person body_box{};
  reid::BodySamples quality_samples;
  reid::GroundPath ground;
  std::shared_ptr<media::TrackSample> best_body;
  uint64_t person = 0, temporary = 0;
  // The detector's track ID is independent of the authority for the shared ID.
  bool face_locked = false, face_duplicate = false;
  bool last_body_clean = false, needs_actor_body = false;
  uint64_t face_frame = 0;  // Last accepted match, not the last detection attempt.
  reid::IdentityDecision decision;
  unsigned awaiting_quality = 0;
  bool appearance_changed = false;
  uint64_t review_frame = 0;
  uint64_t crossing_start = 0, crossing_until_ms = 0, switched_frame = 0;
  std::shared_ptr<const Body> before_crossing;
  bool Crossing() const { return crossing_start && frame.monotonic_ms <= crossing_until_ms; }
  bool timeout_checked = false;
  bool age_checked = false;
  bool ground_paused = false;
  Time last_ground_review{};
  reid::GroundReview ground_review;
  std::optional<Feature> confirmed_view;
  std::set<uint64_t> excluded_persons;
  // The local evidence graph is independent of the bounded uplink UUID list.
  uint64_t serial = 0;
  std::set<uint64_t> simultaneous;
  Person first_box{};
  std::set<uint64_t> spatial_veto;
  Time spatial_at{};
  uint64_t first = 0;
  unsigned hits = 0;
  bool started = false, dirty = false;
  std::deque<std::shared_ptr<const Body>> samples;
  std::shared_ptr<const Face> best;
  // Metadata for the external contract is independent of the local gallery.
  uint64_t first_capture_ms = 0, last_body_attempt_frame = 0, previous_attempt_frame = 0;
  uint64_t next_body_index = 0, next_face_index = 0, last_face_capture_ms = 0;
  unsigned misses = 0;
  std::optional<Point> foot, body_foot;
  std::optional<double> speed;
  std::deque<std::string> covisible;
  std::deque<std::shared_ptr<const Body>> body_uplink;
  std::optional<uint64_t> best_face_index;
  std::shared_ptr<const Face> last_face_box;
  std::deque<std::pair<uint64_t, std::shared_ptr<const Face>>> face_uplink;
};

// Face-only tracks use the same lifecycle data and their own UUID.
using FaceTrack = Track;

struct Camera {
  std::string session = Owned(g_uuid_string_random());
  uint64_t epoch = 0;
  Frame frame{};
  std::map<guint, Track> tracks;
  std::deque<Sample> history;
  Time last_report{}, last_body{}, last_face{};
  bool face = false, body = false;
  uint64_t processed_frames = 0;
  uint64_t ground_resume_ms = 0;
  std::map<std::string, FaceTrack> face_tracks;
  bool occupancy_only = false;
  std::optional<bool> occupied;
  Time last_frame_at{};
  bool input_stale = false;
};

struct ClosingTrack {
  Track track;
  std::string camera, session;
  std::set<uint64_t> excluded;
  bool pending_peer = false;
};

struct BodyJob {
  std::string camera, session, track;
  guint local_id = 0;
  Frame frame;
  Person box{};
  Feature vector;
  double overlap = 0;
  std::shared_ptr<const media::SampleImage> image;
  Time queued = Clock::now();
  bool ground_only = false;
  std::optional<Point> foot;
};

struct Visit {
  uint64_t person = 0;
  Time last{};
  Person box{};
  std::shared_ptr<const Body> sample;
  std::string session;
};

struct Timing {
  unsigned long long count = 0, sum = 0, maximum = 0;
  std::array<unsigned long long, 23> buckets{};
  void Add(Clock::duration duration) {
    const auto us = static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::microseconds>(duration).count());
    ++count;
    sum += us;
    maximum = std::max(maximum, us);
    size_t index = 0;
    while (index + 1 < buckets.size() && us >= (1ull << index)) ++index;
    ++buckets[index];
  }
  void Report(const char* stage) const {
    const auto percentile = [&](unsigned p) {
      unsigned long long n = 0;
      for (size_t i = 0; i < buckets.size(); ++i) {
        n += buckets[i];
        if (n * 100 >= count * p) return i + 1 == buckets.size() ? maximum : std::min(maximum, (1ull << i) - 1);
      }
      return maximum;
    };
    if (count) std::fprintf(stderr, "[TRACK_TIMING] stage=%s n=%llu p50_us=%llu p95_us=%llu "
                                   "p99_us=%llu max_us=%llu mean_us=%llu\n",
        stage, count, percentile(50), percentile(95), percentile(99), maximum, sum / count);
  }
};

std::atomic_uint64_t request_sequence{0};

double Overlap(const Person& a, const Person& b) {
  const auto w = std::max(0., double(std::min(a.x+a.width, b.x+b.width)) - std::max(a.x,b.x));
  const auto h = std::max(0., double(std::min(a.y+a.height, b.y+b.height)) - std::max(a.y,b.y));
  const double area = double(a.width)*a.height + double(b.width)*b.height - w*h;
  return area > 0 ? w*h / area : 0;
}

struct Observation {
  std::string id;
  Person box;
  const char* event;
  std::shared_ptr<const Body> body;
  uint64_t first_capture_ms = 0, last_capture_ms = 0;
  std::optional<Point> foot;
  std::optional<double> speed;
  std::vector<std::string> covisible;
  std::shared_ptr<const Face> face;
  uint64_t face_index = 0;
  bool face_only = false, best_jpeg = false;
};

struct Message {
  std::string camera, session;
  Frame frame;
  bool unreliable_feet = false;
  std::vector<Observation> rows;
  std::shared_ptr<const Face> face;
  std::string object_id, track_id;
  Time created = Clock::now();
};

bool Unit(Feature& vector) {
  const double norm = std::sqrt(std::inner_product(vector.begin(), vector.end(),
                                                  vector.begin(), 0.0));
  if (!std::isfinite(norm) || norm < 1e-8) return false;
  for (auto& v : vector) v /= norm;
  return true;
}

double WireHalf(float value) {
  if (value == 0) return 0;
  int exponent = 0;
  std::frexp(value, &exponent);
  const auto scale = std::max(exponent - 11, -24);
  return std::ldexp(std::nearbyint(std::ldexp(double(value), -scale)), scale);
}

void Vector(std::ostream& out, const Feature& vector, bool half = false) {
  out << '[';
  for (size_t i = 0; i < vector.size(); ++i)
    out << (i ? "," : "") << (half ? WireHalf(vector[i]) : vector[i]);
  out << ']';
}

// JPEG encoding runs on the publisher, never on the streaming or QNN thread.
std::string Jpeg(const Face& face, int quality = 92, size_t limit = 0) {
  jpeg_compress_struct jpeg{};
  jpeg_error_mgr error{};
  jpeg.err = jpeg_std_error(&error);
  jpeg_create_compress(&jpeg);
  unsigned char* encoded = nullptr;
  unsigned long length = 0;
  jpeg_mem_dest(&jpeg, &encoded, &length);
  jpeg.image_width = jpeg.image_height = 112;
  jpeg.input_components = 3;
  jpeg.in_color_space = JCS_RGB;
  jpeg_set_defaults(&jpeg);
  jpeg_set_quality(&jpeg, quality, TRUE);
  jpeg_start_compress(&jpeg, TRUE);
  JSAMPLE row[112 * 3];
  while (jpeg.next_scanline < 112) {
    auto* src = face.bgr.data() + jpeg.next_scanline * sizeof(row);
    for (size_t i = 0; i < sizeof(row); i += 3) {
      row[i] = src[i + 2];
      row[i + 1] = src[i + 1];
      row[i + 2] = src[i];
    }
    JSAMPROW rows[] = {row};
    jpeg_write_scanlines(&jpeg, rows, 1);
  }
  jpeg_finish_compress(&jpeg);
  jpeg_destroy_compress(&jpeg);
  auto result = !limit || length <= limit ? Owned(g_base64_encode(encoded, length)) : std::string{};
  std::free(encoded);
  return result;
}

void Box(std::ostream& out, const Person& p) {
  out << '[' << p.x << ',' << p.y << ',' << p.x + p.width << ',' << p.y + p.height << ']';
}

void WritePoint(std::ostream& out, const std::optional<Point>& point) {
  if (point) out << '[' << (*point)[0] << ',' << (*point)[1] << ']';
  else out << "null";
}

void WriteStrings(std::ostream& out, const std::vector<std::string>& strings) {
  out << '[';
  bool comma = false;
  for (const auto& value : strings) {
    if (comma) out << ',';
    comma = true;
    out << Quote(value);
  }
  out << ']';
}

std::string EncodeWireRow(const Observation& row, guint height) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(15) << "{\"type\":\"" << (row.face_only ? "face" : "person")
      << "\",\"id\":" << Quote(row.id) << ",\"event\":" << Quote(row.event);
  if (row.face_only) {
    out << ",\"bbox\":null,\"bbox_center\":null,\"confidence\":null";
  } else {
    out << ",\"bbox\":";
    Box(out, row.box);
    out << ",\"bbox_center\":[" << row.box.x + .5 * row.box.width
        << ',' << row.box.y + .5 * row.box.height << "],\"confidence\":"
        << std::clamp(row.box.confidence, 0.f, 1.f);
  }
  out << ",\"foot_point\":";
  WritePoint(out, row.foot);
  out << ",\"foot_point_valid\":" << (row.foot ? "true" : "false")
      << ",\"is_truncated\":" << (!row.face_only && BottomTruncated(row.box, height) ? "true" : "false")
      << ",\"speed\":";
  if (row.speed) out << *row.speed;
  else out << "null";
  if (const auto& head = row.box.head; !row.face_only && head) {
    out << ",\"head_bbox\":[" << head->x << ',' << head->y << ',' << head->x + head->width
        << ',' << head->y + head->height << "],\"head_confidence\":" << head->confidence;
  } else {
    out << ",\"head_bbox\":null,\"head_confidence\":null";
  }
  out << ",\"first_seen_ms\":" << row.first_capture_ms
      << ",\"last_seen_ms\":" << row.last_capture_ms
      << ",\"track_age_ms\":" << (row.last_capture_ms - row.first_capture_ms)
      << ",\"covisible_track_ids\":";
  WriteStrings(out, row.covisible);
  if (row.body) {
    const auto& b = *row.body;
    out << ",\"embedding_model\":\"osnet_x1_0_market1501_w8a16.v1:rgb256x128.v1\""
        << ",\"embedding_quality\":" << b.quality << ",\"embedding_captured_at_ms\":" << b.frame.ms
        << ",\"embedding_frame_id\":" << b.frame.id << ",\"sample_index\":" << b.index
        << ",\"embedding_person_bbox\":";
    Box(out, b.box);
    out << ",\"embedding_foot_point\":";
    WritePoint(out, b.foot);
    out << ",\"embedding\":";
    Vector(out, b.vector, true);
  }
  if (row.face) {
    const auto& a = *row.face;
    out << ",\"face\":{\"model_key\":\"adaface_ir50_w8a16.v1:5pt112_bgr.v2\""
        << ",\"sample_index\":" << row.face_index << ",\"quality\":" << a.quality
        << ",\"captured_at_ms\":" << a.frame.ms << ",\"frame_id\":" << a.frame.id
        << ",\"face_bbox\":[" << a.x1 << ',' << a.y1 << ',' << a.x2 << ',' << a.y2
        << "],\"face_height_px\":" << a.y2 - a.y1 << ",\"person_bbox\":";
    if (a.person_box) Box(out, *a.person_box);
    else out << "null";
    out << ",\"foot_point\":";
    WritePoint(out, a.foot);
    out << ",\"embedding\":";
    Vector(out, a.vector, true);
    if (row.best_jpeg) {
      for (int quality : {92, 82, 68, 50}) {
        const auto jpeg = Jpeg(a, quality, 16384);
        if (jpeg.empty()) continue;
        out << ",\"crop_jpeg\":" << Quote(jpeg);
        break;
      }
    }
    out << '}';
  }
  return out.str() + '}';
}

std::vector<std::string> EncodeWire(const Message& m) {
  const auto& f = m.frame;
  const auto envelope = "{\"camera_id\":" + Quote(m.camera) + ",\"schema_version\":1,\"session_id\":" +
      Quote(m.session) + ",\"timestamp_ms\":" + std::to_string(f.ms);
  if (m.rows.empty()) return {envelope + ",\"event\":\"session_end\",\"objects\":[]}"};
  const auto prefix = envelope + ",\"frame_id\":" + std::to_string(f.id) +
      ",\"frame_width\":" + std::to_string(f.w) + ",\"frame_height\":" + std::to_string(f.h) +
      ",\"objects\":[";
  std::vector<std::string> packets;
  std::string packet = prefix;
  for (const auto& row : m.rows) {
    const auto encoded = EncodeWireRow(row, f.h);
    if (prefix.size() + encoded.size() + 2 > kTrackPayloadLimit) continue;
    const auto separator = packet.size() != prefix.size() ? 1u : 0u;
    if (packet.size() + separator + encoded.size() + 2 > kTrackPayloadLimit) {
      packets.push_back(packet + "]}");
      packet = prefix;
    }
    if (packet.size() != prefix.size()) packet += ',';
    packet += encoded;
  }
  if (packet.size() != prefix.size()) packets.push_back(packet + "]}");
  return packets;
}

std::string Encode(const Message& m) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(7) << "{\"camera_id\":" << Quote(m.camera);
  const auto& f = m.frame;
  if (m.face) {
    const auto& a = *m.face;
    GDateTime* utc = g_date_time_new_from_unix_utc(f.ms / 1000);
    if (!utc) return {};
    const auto time = Owned(g_date_time_format(utc, "%Y-%m-%dT%H:%M:%S"));
    g_date_time_unref(utc);
    std::ostringstream box;
    box.imbue(std::locale::classic());
    box << '[' << a.x1 / f.w << ',' << a.y1 / f.h << ','
        << (a.x2 - a.x1) / f.w << ',' << (a.y2 - a.y1) / f.h << ']';
    out << ",\"frame_size\":[" << f.w << ',' << f.h << "],\"objects\":[{\"kind\":\"face\","
        << "\"class\":\"face\",\"object_id\":" << Quote(m.object_id)
        << ",\"track_id\":" << Quote(m.track_id) << ",\"ts\":\"" << time << '.'
        << std::setfill('0') << std::setw(3) << f.ms % 1000 << "Z\",\"bbox\":" << box.str()
        << ",\"score\":" << std::clamp(a.score, 0., 1.)
        << ",\"attributes\":{\"session_id\":" << Quote(m.session) << ",\"frame_id\":" << f.id
        << ",\"timestamp_ms\":" << f.ms << ",\"fiqa_raw\":" << a.quality << "}"
        << ",\"face\":{\"quality\":" << std::clamp(a.quality, 0., 1.)
        << ",\"bbox\":" << box.str()
        << ",\"embedding\":{\"id\":\"adaface_ir50_w8a16_bgr112_v2\",\"dim\":512,\"vector\":";
    Vector(out, a.vector);
    out << "}},\"crop\":{\"encoding\":\"jpeg_base64\",\"data\":\"" << Jpeg(a) << "\"}}]}";
    return out.str();
  }
  out << ",\"schema_version\":1,\"session_id\":" << Quote(m.session)
      << ",\"timestamp_ms\":" << f.ms;
  if (m.rows.empty()) return out.str() + ",\"event\":\"session_end\",\"objects\":[]}";
  out << ",\"frame_id\":" << f.id << ",\"frame_width\":" << f.w
      << ",\"frame_height\":" << f.h << ",\"objects\":[";
  bool comma = false;
  for (const auto& row : m.rows) {
    const auto& b = row.box;
    if (comma) out << ',';
    comma = true;
    out << "{\"type\":\"person\",\"id\":" << Quote(row.id) << ",\"event\":\"" << row.event
        << "\",\"bbox\":[" << b.x << ',' << b.y << ',' << b.x + b.width << ',' << b.y + b.height
        << "],\"bbox_center\":[" << b.x + b.width * .5 << ',' << b.y + b.height * .5
        << "],\"confidence\":" << b.confidence << ",\"foot_point\":";
    if (m.unreliable_feet || b.y + b.height >= f.h * .95) out << "null";
    else out << '[' << b.x + b.width * .5 << ',' << b.y + b.height << ']';
    out << ",\"info\":{\"frame_size\":[" << f.w << ',' << f.h << "]}";
    if (row.body) {
      out << ",\"embedding_model\":\"osnet_x1_0_w8a16_rgb_v1\",\"sample_frame_id\":"
          << row.body->frame.id << ",\"sample_timestamp_ms\":" << row.body->frame.ms
          << ",\"embedding\":";
      Vector(out, row.body->vector);
    }
    out << '}';
  }
  return out.str() + "]}";
}

class Manager {
 public:
  Manager(adapter::NatsAdapter& bus, std::string media_dir) : bus_(bus) {
    if (local_) {
      if (gallery_policy_.actor_slots) {
        const bool ready = actors_.Load(g_getenv("AIBOX_ACTOR_GALLERY"));
        std::fprintf(stderr, "[ACTOR_GALLERY] ready=%d reserved=%zu score=%.3f margin=%.3f "
                             "history=%u pairs=%d\n", ready, gallery_policy_.actor_slots,
                     actor_score_, actor_margin_, embedding_history_, gallery_policy_.camera_pairs);
        if (!ready) std::fprintf(stderr, "[ACTOR_GALLERY] invalid gallery, keeping slots reserved, body only\n");
      }
      std::fprintf(stderr, "[GROUND_REID] cameras=%zu sync_ms=%u radius_m=%.2f min_cosine=%.2f\n",
          ground_models_.size(), ground_policy_.sync_ms, ground_policy_.radius_m, ground_policy_.min_cosine);
      if (media_dir.empty()) {
        std::fprintf(stderr, "[TRACK_SAMPLE] local output suppressed: no media directory\n");
      } else {
        writer_ = std::make_unique<media::TrackSampleWriter>(std::move(media_dir));
      }
    }
    if (local_ || wire_) identity_worker_ = std::thread(&Manager::ProcessBodies, this);
    try {
      worker_ = std::thread(&Manager::Publish, this);
    } catch (...) {
      {
        std::lock_guard lock(mu_);
        stopped_ = true;
      }
      wake_identity_.notify_one();
      if (identity_worker_.joinable()) identity_worker_.join();
      throw;
    }
  }

  void Stop() {
    {
      std::lock_guard lock(mu_);
      for (auto& [name, camera] : cameras_) Close(name, camera);
      cameras_.clear();
      stopped_ = true;
    }
    wake_.notify_one();
    wake_identity_.notify_one();
    if (identity_worker_.joinable()) identity_worker_.join();
    worker_.join();
    if (writer_) writer_->Stop();
    bus_.Flush(1500);
    observe_wait_.Report("track_lock_wait");
    observe_hold_.Report("track_lock_hold");
    body_queue_time_.Report("body_queue");
    body_compute_.Report("body_sharpness");
    identity_compute_.Report("box_identity");
    if (local_) std::fprintf(stderr, "[BOX_REID] created=%llu matched=%llu pending=%llu "
                        "queue_dropped=%llu queue_peak=%zu\n",
        identities_created_, identities_matched_, identities_pending_, body_dropped_, body_peak_);
    std::fprintf(stderr, "[TRACKS] frames=%llu bodies=%llu joined=%llu roi=%llu candidates=%llu "
                         "tracks_sent=%llu faces_sent=%llu dropped=%llu\n",
                 frames_, bodies_, joins_, rois_, candidates_, tracks_sent_, faces_sent_, drops_);
  }

  void Observe(const std::string& name, Frame frame, const std::vector<Person>& people,
               uint64_t epoch, GstBuffer* buffer) {
    const auto waiting = Clock::now();
    std::lock_guard lock(mu_);
    const auto locked = Clock::now();
    observe_wait_.Add(locked - waiting);
    struct HoldTimer {
      Time start;
      Timing& timing;
      ~HoldTimer() { timing.Add(Clock::now() - start); }
    } elapsed{locked, observe_hold_};
    if (stopped_ || !frame.w || !frame.h || !frame.ms) return;
    auto& c = cameras_[name];
    if (c.epoch && (epoch != c.epoch || frame.id < c.frame.id ||
                    frame.w != c.frame.w || frame.h != c.frame.h || (wire_ && (c.input_stale || frame.ms < c.frame.ms)))) {
      Close(name, c);
      c = Camera{};
    }
    if (c.epoch && c.frame.id == frame.id) return;
    const auto model = ground_models_.find(name);
    if (local_ && model != ground_models_.end() && c.frame.monotonic_ms &&
        c.frame.pts != GST_CLOCK_TIME_NONE && frame.pts != GST_CLOCK_TIME_NONE &&
        reid::GroundTimeGap(c.frame.monotonic_ms, frame.monotonic_ms,
                            c.frame.pts / GST_MSECOND, frame.pts / GST_MSECOND, ground_policy_.sync_ms)) {
      if (frame.monotonic_ms >= c.ground_resume_ms)
        std::fprintf(stderr, "[GROUND_PAUSE] camera=%s frame=%llu reason=time_gap\n",
                     name.c_str(), static_cast<unsigned long long>(frame.id));
      c.ground_resume_ms = frame.monotonic_ms + 1200;
      for (auto& [key, track] : c.tracks) {
        track.ground.clear();
        track.ground_review = {};
        track.spatial_veto.clear();
        track.ground_paused = true;
      }
    }
    c.epoch = epoch;
    c.face = faces_.count(name);
    c.body = bodies_allowed_.count(name);
    c.frame = frame;
    c.last_frame_at = Clock::now();
    ++c.processed_frames;
    ++frames_;
    const auto now = Clock::now();
    if (wire_) {
      if (c.processed_frames == 1) runtime_dirty_ = true;
      c.occupancy_only = occupancy_cameras_.count(name);
      if (c.occupancy_only) {
        const bool occupied = !people.empty();
        runtime_dirty_ = runtime_dirty_ || c.occupied != occupied;
        c.occupied = occupied;
      }
      if (c.occupancy_only) return;
    } else {
      Expire(name, c, now);
    }
    if (c.face || ((local_ || wire_) && c.body)) {
      c.history.push_back({frame, 0, people});
      if (c.history.size() > metadata_history_) c.history.pop_front();
    }
    Message m{name, c.session, frame, c.face};
    const auto cadence = !wire_ ? 330ms : people.size() >= kCrowdedTracks ? 200ms : 500ms;
    const auto tolerance = wire_ ? 5ms : 0ms;
    const bool update = now - c.last_report + tolerance >= cadence;
    if (wire_) CountMisses(name, c, people);
    size_t vectors = 0;
    for (const auto& p : people) {
      if (!p.track_id || !p.width || !p.height || !std::isfinite(p.confidence)) continue;
      if (c.tracks.size() >= kTrackLimit && !c.tracks.count(p.track_id)) continue;
      auto& t = c.tracks[p.track_id];
      if (t.hits && t.frame.id == frame.id) continue;
      if (!t.hits) {
        t.first = frame.id;
        t.serial = next_serial_++;
        t.first_box = p;
        t.first_seen = now;
        t.enrollment_since = now;
        t.first_capture_ms = frame.ms;
      } else if (t.person && model != ground_models_.end() && frame.w == 1920 && frame.h == 1080 &&
                 !t.review_frame && frame.monotonic_ms > t.frame.monotonic_ms) {
        // A tracker can keep its number across an occlusion while switching subjects.
        // Pause propagation until fresh embeddings verify the new box.
        const double height = std::max(t.box.height, p.height);
        const double shift = std::hypot((p.x + .5*p.width) - (t.box.x + .5*t.box.width),
                                        (p.y + .5*p.height) - (t.box.y + .5*t.box.height));
        if ((std::min(t.box.height, p.height) < .64*height && shift > .22*height) ||
            (shift > .34*height && (frame.monotonic_ms - t.frame.monotonic_ms >= 250 || shift > .55*height))) {
          t.review_frame = frame.id;
          t.ground_review = {};
          t.appearance_changed = true;
          t.ground.clear();
        }
      }
      if (wire_) {
        RememberFoot(t, p, frame);
        t.misses = 0;
      }
      t.box = p;
      t.frame = frame;
      t.seen = now;
      ++t.hits;
      t.ground_paused = frame.monotonic_ms < c.ground_resume_ms;
      if (model != ground_models_.end() && !t.ground_paused) {
        if (!t.ground.empty() && (frame.monotonic_ms <= t.ground.back().time_ms ||
                                 frame.monotonic_ms - t.ground.back().time_ms > 500)) t.ground.clear();
        if (frame.w == 1920 && frame.h == 1080 && !p.foot_occluded && p.y + p.height < .98 * frame.h &&
            p.height >= min_body_height_ && p.confidence >= min_body_confidence_) {
          if (auto pt = reid::ProjectFoot(model->second, frame.monotonic_ms, p.x + .5*p.width, p.y + p.height)) {
            t.ground.push_back(*pt);
            if (t.ground.size() > 14) t.ground.pop_front();
          }
        }
      }
      if (!wire_ && t.hits < confirm_observations_) continue;
      const bool timed_out = now - t.enrollment_since >= pending_timeout_;
      // Two agreeing samples can arrive before the minimum observation age.
      // Re-evaluate once at that age instead of waiting for the next slow T refresh.
      const bool settlement_due = gallery_policy_.evidence_policy && !t.person &&
          !t.timeout_checked && (gallery_policy_.actor_slots || !t.ground.empty()) && !t.age_checked &&
          now - t.enrollment_since >= gallery_policy_.independent_min_observed &&
          t.quality_samples.History().size() >= 2;
      const bool classify = !t.started || settlement_due || (timed_out &&
          (gallery_policy_.evidence_policy ? !t.timeout_checked :
                                           t.decision.status == reid::IdentityStatus::Pending));
      if (local_ && classify && !t.face_duplicate && !t.awaiting_quality && !t.quality_samples.History().empty() &&
          !t.person && body_jobs_.size() < kBodyQueue) {
        if (settlement_due) t.age_checked = true;
        body_jobs_.push_back({name, c.session, t.id, p.track_id, t.frame, t.box, {}, 0, {}});
        ++t.awaiting_quality;
        body_peak_ = std::max(body_peak_, body_jobs_.size());
        wake_identity_.notify_one();
      } else if (local_ && t.started && (!t.person || CanReview(t)) &&
                 !t.awaiting_quality && t.ground.size() >= 4 &&
                 !t.quality_samples.History().empty() && t.ground.back().time_ms == frame.monotonic_ms &&
                 now - t.last_ground_review >= (t.person ? 750ms : 500ms) && body_jobs_.size() < kBodyQueue / 3) {
        // A neighbouring camera may have bound this walker since our last OSNet sample.
        // Do not submit another inference or repeat a full gallery search on a miss.
        const auto last = t.quality_samples.History().back().timestamp_ms;
        if (frame.monotonic_ms >= last && frame.monotonic_ms - last <= (t.person ? 5200u : 1600u)) {
          body_jobs_.push_back({name, c.session, t.id, p.track_id, frame, p, {}, 0, {}, now, true});
          t.last_ground_review = now;
          ++t.awaiting_quality;
          body_peak_ = std::max(body_peak_, body_jobs_.size());
          wake_identity_.notify_one();
        }
      }
      if (wire_ || (t.started && !update)) continue;
      if (!local_ && t.dirty && ++vectors > 8) {
        Queue(std::move(m));
        m = Message{name, c.session, frame, c.face};
        vectors = 1;
      }
      m.rows.push_back(Row(t, t.started ? "update" : "start"));
      t.started = true;
    }
    if (wire_) {
      std::vector<Track*> observed;
      observed.reserve(people.size());
      for (const auto& p : people) {
        const auto it = c.tracks.find(p.track_id);
        if (it == c.tracks.end() || it->second.frame.id != frame.id) continue;
        if (std::find(observed.begin(), observed.end(), &it->second) == observed.end())
          observed.push_back(&it->second);
      }
      for (auto* track : observed) {
        for (const auto* peer : observed)
          if (peer != track) RememberPeer(*track, peer->id);
        if (!track->started || update) {
          m.rows.push_back(Row(*track, track->started ? "update" : "start"));
          track->started = true;
        }
      }
    }
    if (local_ && c.body) {
      // Record actual co-observations even before either track has a person ID.
      // Missing tracks do not participate. Serial numbers survive a short rejoin.
      for (auto& [key, t] : c.tracks) {
        if (t.frame.id != frame.id) continue;
        for (const auto& [other_key, other] : c.tracks)
          if (other_key != key && other.frame.id == frame.id) {
            t.simultaneous.insert(other.serial);
            if (!gallery_policy_.actor_slots) continue;
            const auto& a = t.box;
            const auto& b = other.box;
            const auto dx = std::abs((a.x + .5*a.width) - (b.x + .5*b.width));
            if (Overlap(a, b) <= .05 && (dx >= .75*(a.width + b.width) ||
                a.y >= b.y+b.height || b.y >= a.y+a.height)) continue;
            if (!t.Crossing()) {
              t.crossing_start = frame.id;
              t.before_crossing = t.samples.empty() || !t.last_body_clean ? nullptr : t.samples.back();
            }
            t.crossing_until_ms = frame.monotonic_ms + 4000;
          }
      }
      // A missing ByteTrack can return after a second fragment has already
      // borrowed its box identity. Preserve the older binding on co-visibility.
      std::map<uint64_t, Track*> owners;
      for (auto& [id, t] : c.tracks) {
        if (!t.person || t.frame.id != frame.id) continue;
        auto& owner = owners[t.person];
        if (!owner) { owner = &t; continue; }
        auto* release = &t;
        bool prefer_new = owner->first_seen > t.first_seen;
        if (owner->face_locked != t.face_locked) prefer_new = t.face_locked;
        else if (t.person <= gallery_policy_.actor_slots && t.decision.score != owner->decision.score)
          prefer_new = t.decision.score > owner->decision.score;
        if (prefer_new) std::swap(owner, release);
        if (release->face_locked) {
          SuppressDuplicate(name, c, *release, owner->person, release->decision.score);
          continue;
        }
        if (release->person > gallery_policy_.actor_slots)
          release->excluded_persons.insert(release->person);
        revoked_.emplace_back(release->person, Source(name, c.session, release->id));
        ++covisible_revocations_;
        std::fprintf(stderr, "[BOX_REVOKE] camera=%s track=%s id=P%06llu frame=%llu reason=same_camera_conflict\n",
            name.c_str(), release->id.c_str(), static_cast<unsigned long long>(release->person),
            static_cast<unsigned long long>(frame.id));
        release->confirmed_view.reset();
        release->review_frame = 0;
        MakeUncertain(*release, {0, reid::IdentityStatus::Uncertain, -1, 0, "same_camera_conflict"});
        wake_identity_.notify_one();
      }
      // Publish a snapshot after resolving co-visibility. Never hold a borrowed
      // buffer across asynchronous inference or wait for a pending identity.
      if (buffer && gst_buffer_is_writable(buffer)) {
        gpointer state = nullptr;
        while (auto* meta = gst_buffer_iterate_meta_filtered(
                   buffer, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
          auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(meta);
          auto* tracking = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
          guint key = 0;
          if (!tracking || !gst_structure_get_uint(tracking, kPpeTrackIdField, &key)) continue;
          auto it = c.tracks.find(key);
          if (it == c.tracks.end() || it->second.frame.id != frame.id) continue;
          const auto& t = it->second;
          if (t.person) {
            gst_structure_set(tracking, kBoxPersonIdField, G_TYPE_UINT64, t.person, nullptr);
          } else if (t.temporary) {
            gst_structure_set(tracking, kBoxTemporaryIdField, G_TYPE_UINT64, t.temporary, nullptr);
          }
        }
      }
      auto& counts = coverage_[name];
      if (trace_boxes_)
        std::fprintf(stderr, "[BOX_FRAME] %s %llu %llu %llu\n", name.c_str(),
            static_cast<unsigned long long>(frame.id), static_cast<unsigned long long>(frame.ms),
            static_cast<unsigned long long>(frame.pts));
      for (const auto& [id, t] : c.tracks) {
        if (t.frame.id != frame.id) continue;
        if (t.started) ++counts[t.person ? 0 : t.temporary ? 1 : 2];
        if (trace_boxes_)
          std::fprintf(stderr, "[BOX_TRACE] %s %llu %llu %u %u %u %u %llu %llu %s\n",
              name.c_str(), static_cast<unsigned long long>(frame.id), static_cast<unsigned long long>(frame.ms),
              t.box.x, t.box.y, t.box.width, t.box.height, static_cast<unsigned long long>(t.person),
              static_cast<unsigned long long>(t.temporary), t.id.c_str());
      }
    }
    if (update) c.last_report = now;
    if (!m.rows.empty()) Queue(std::move(m));
  }

  guint Select(const std::string& name, uint64_t epoch, uint64_t frame,
               GstClockTime pts, uint64_t* request_id) {
    std::lock_guard lock(mu_);
    auto camera = cameras_.find(name);
    if (camera == cameras_.end()) return 0;
    auto& c = camera->second;
    const auto now = Clock::now();
    if (stopped_ || !c.body || c.epoch != epoch || c.frame.id != frame) return 0;
    if ((local_ || wire_) && pts != GST_CLOCK_TIME_NONE && c.frame.pts != pts) {
      ++pts_mismatches_;
      return 0;
    }
    if ((adaptive_ || wire_) ? body_jobs_.size() >= kBodyQueue / 2 :
        now - c.last_body < camera_sample_) return 0;
    Track* best = nullptr;
    for (auto& [id, t] : c.tracks) {
      const auto interval = t.needs_actor_body || t.Crossing() ? pending_sample_ :
          !t.samples.empty() && (!local_ || (t.person && !t.appearance_changed)) ? bound_sample_ :
          ((t.temporary && (!adaptive_ || t.quality_samples.History().size() != 1)) ||
           (local_ && now - t.enrollment_since >= pending_timeout_)) ?
              uncertain_sample_ : pending_sample_;
      if (t.face_duplicate || t.frame.id != frame || t.box.width < min_body_width_ || t.box.height < min_body_height_ ||
          t.box.confidence < min_body_confidence_) continue;
      if (wire_) {
        if (!t.foot || (t.last_body_attempt_frame &&
            c.processed_frames - t.last_body_attempt_frame < kBodyFrameInterval)) continue;
      } else if (now - t.last_attempt < interval) continue;
      if ((local_ || wire_) && (t.awaiting_quality || (adaptive_ && t.body_request && t.requested.ms &&
                                           now - t.last_attempt <= 2s))) continue;
      if (!best || (wire_ ? t.last_attempt < best->last_attempt :
                    Priority(t, now) > Priority(*best, now))) best = &t;
    }
    if (!best) return 0;
    best->previous_attempt = best->last_attempt;
    best->previous_attempt_frame = best->last_body_attempt_frame;
    best->last_body_attempt_frame = c.processed_frames;
    c.last_body = best->last_attempt = now;
    best->requested = best->frame;
    if (local_ || wire_) {
      best->body_request = ++request_sequence;
      best->body_pts = pts;
      best->body_box = best->box;
      best->body_foot = best->foot;
      best->body_overlap = 0;
      if (!c.history.empty() && c.history.back().frame.id == frame)
        for (const auto& other : c.history.back().people)
          if (other.track_id != best->box.track_id)
            best->body_overlap = std::max(best->body_overlap, Overlap(best->box, other));
      if (request_id) *request_id = best->body_request;
    }
    return best->box.track_id;
  }

  void Cancel(const std::string& name, uint64_t epoch, guint key, uint64_t request_id) {
    std::lock_guard lock(mu_);
    const auto camera = cameras_.find(name);
    if (camera == cameras_.end() || camera->second.epoch != epoch) return;
    auto& c = camera->second;
    const auto track = c.tracks.find(key);
    if (track == c.tracks.end() || track->second.body_request != request_id) return;
    auto& t = track->second;
    t.requested = {};
    if (c.last_body == t.last_attempt) c.last_body = {};
    t.last_attempt = t.previous_attempt;
    t.last_body_attempt_frame = t.previous_attempt_frame;
    ++submit_rejected_;
  }

  void BodyResult(const std::string& name, uint64_t epoch, const adaface::Result& r,
                  uint64_t request_id, std::shared_ptr<const media::SampleImage> image) {
    auto sample = std::make_shared<Body>();
    sample->vector = r.embedding;
    if (r.status || !Unit(sample->vector)) return;
    std::lock_guard lock(mu_);
    auto camera = cameras_.find(name);
    if (stopped_ || camera == cameras_.end() || camera->second.epoch != epoch) {
      if (local_) ++stale_replies_;
      return;
    }
    auto& c = camera->second;
    auto it = c.tracks.find(r.request.face_index);
    if (it == c.tracks.end()) {
      if (local_) ++stale_replies_;
      return;
    }
    auto& t = it->second;
    const auto now = Clock::now();
    if (!t.requested.ms || r.request.frame_id != t.requested.id ||
        now - t.last_attempt > 2s) {
      if (local_) ++stale_replies_;
      return;
    }
    if ((local_ || wire_) && (!request_id || request_id != t.body_request ||
                   r.request.pts_ns != t.body_pts || name != std::string_view(r.request.camera_id,
                         strnlen(r.request.camera_id, sizeof(r.request.camera_id))))) {
      ++stale_replies_;
      return;
    }
    sample->frame = t.requested;
    t.requested = {};
    // Only join an unannounced fragment with a previously observed track
    // that was already missing when this fragment started. Never merge a
    // concurrent person, another camera, a prior epoch, or two published IDs.
    if (!wire_ && !t.started && !t.face_locked && !t.face_duplicate && t.samples.empty())
      Rejoin(name, c, t, *sample);
    t.last_body = now;
    if ((local_ || wire_) && image && image->width && image->height && image->width <= 256 &&
        image->height <= 256 && image->rgb.size() == size_t{image->width} * image->height * 3) {
      if (body_jobs_.size() < kBodyQueue) {
        body_jobs_.push_back({name, c.session, t.id, r.request.face_index, sample->frame,
                              t.body_box, sample->vector, t.body_overlap, std::move(image),
                              now, false, t.body_foot});
        ++t.awaiting_quality;
        body_peak_ = std::max(body_peak_, body_jobs_.size());
        wake_identity_.notify_one();
      } else {
        ++body_dropped_;
      }
    }
    t.samples.push_back(std::move(sample));
    if (t.samples.size() > 3) t.samples.pop_front();
    t.dirty = true;
    ++bodies_;
  }

  void Roi(GstStructure* request) {
    std::lock_guard lock(mu_);
    auto* c = Find(request);
    auto* frame = FindFrame(c, request);
    if (!frame || frame->selected || frame->face_only) return;
    const auto now = Clock::now();
    if (now - c->last_face < face_camera_) return;
    Track* chosen = nullptr;
    const Person* p = nullptr;
    for (const auto& box : frame->people) {
      auto it = c->tracks.find(box.track_id);
      if (it == c->tracks.end() || box.confidence < .5f || !box.width || !box.height) continue;
      auto& t = it->second;
      if (t.first > frame->frame.id || now - t.last_face < (wire_ ? 400ms : face_track_)) continue;
      // First sightings and unresolved tracks get the next available ROI.
      // A finite bonus prevents starvation when several people enter together.
      const auto rank = [&](const Track& track) {
        return track.last_face - (actors_.Ready() && !track.face_locked &&
            (!track.person || track.appearance_changed) ? 300ms : 0ms);
      };
      if (!chosen || std::make_pair(rank(t), t.first) < std::make_pair(rank(*chosen), chosen->first)) {
        chosen = &t;
        p = &box;
      }
    }
    if (!p) {
      if (wire_ && face_only_cameras_.count(gst_structure_get_string(request, "camera_id")) &&
          frame->people.empty()) {
        c->last_face = now;
        gst_structure_set(request, "face_only", G_TYPE_BOOLEAN, TRUE, "track_epoch", G_TYPE_UINT64,
                          static_cast<guint64>(c->epoch), nullptr);
        frame->face_only = true;
      }
      return;
    }
    // Even NV12 coordinates in the original frame, with some room above
    // the detector box. SCRFD returns points in this view for inverse mapping.
    guint x = (p->x - std::min(p->x, p->width / 8)) & ~1u;
    guint y = (p->y - std::min(p->y, p->height / 8)) & ~1u;
    guint right = std::min(frame->frame.w, p->x + p->width + p->width / 8 + 1) & ~1u;
    guint bottom = std::min(frame->frame.h, p->y + (p->height * 2) / 3 + 1) & ~1u;
    if (right <= x || bottom <= y) return;
    frame->selected = p->track_id;
    chosen->last_face = c->last_face = now;
    gst_structure_set(request, "x", G_TYPE_UINT, x, "y", G_TYPE_UINT, y,
                      "width", G_TYPE_UINT, right - x, "height", G_TYPE_UINT, bottom - y,
                      "track_id", G_TYPE_UINT, p->track_id,
                      "track_epoch", G_TYPE_UINT64, static_cast<guint64>(c->epoch), nullptr);
    ++rois_;
  }

  void Candidate(GstStructure* s, bool preview = false) {
    guint id = 0;
    if (!gst_structure_get_uint(s, "track_id", &id) || (!id && !wire_)) return;
    auto a = std::make_shared<Face>();
    const bool ownership_only = preview && !gst_structure_has_field(s, "quality");
    if ((!ownership_only && !Read(s, "quality", a->quality)) || !Read(s, "score", a->score) ||
        !Read(s, "x1", a->x1) || !Read(s, "y1", a->y1) ||
        !Read(s, "x2", a->x2) || !Read(s, "y2", a->y2) ||
        a->x1 < 0 || a->y1 < 0 || a->x2 <= a->x1 || a->y2 <= a->y1 ||
        ((local_ || wire_) && (!Read(s, "geometry", a->geometry) || a->geometry <= 0)) ||
        (!preview && (!Bytes(s, "aligned_bgr", a->bgr) || !Bytes(s, "embedding", a->vector) ||
                      !Unit(a->vector)))) return;
    std::lock_guard lock(mu_);
    if (stopped_) return;
    auto* c = Find(s);
    auto* f = FindFrame(c, s);
    guint64 epoch = 0;
    if (!f || f->selected != id || a->x2 > f->frame.w || a->y2 > f->frame.h ||
        !gst_structure_get_uint64(s, "track_epoch", &epoch) || c->epoch != epoch) return;
    if (!id) {
      if (wire_ && f->face_only) FaceOnly(s, *c, *f, a, preview, ownership_only);
      return;
    }
    auto it = c->tracks.find(id);
    if (it == c->tracks.end() || it->second.first > f->frame.id) return;
    // Reject ambiguous ownership before spending alignment and HTP work.
    if (actors_.Ready()) {
      std::vector<reid::PersonRect> boxes;
      boxes.reserve(f->people.size());
      for (const auto& p : f->people)
        boxes.push_back({p.track_id, {double(p.x), double(p.y), double(p.x)+p.width, double(p.y)+p.height}});
      if (reid::FaceOwner({a->x1, a->y1, a->x2, a->y2}, boxes) != id) return;
    }
    const double x = (a->x1 + a->x2) / 2, y = (a->y1 + a->y2) / 2;
    bool owned = false;
    for (const auto& p : f->people) {
      if (x < p.x || x >= p.x + p.width || y < p.y || y >= p.y + p.height) continue;
      if (p.track_id != id) {
        if (actors_.Ready()) continue;
        return;
      }
      a->person_box = p;
      a->foot = Foot(p, f->frame.h);
      owned = true;
    }
    if (!owned) return;
    if (ownership_only) {
      gst_structure_set(s, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      return;
    }
    a->frame = f->frame;
    auto& t = it->second;
    auto& best = t.best;
    if (wire_) {
      const char* name = gst_structure_get_string(s, "camera_id");
      if (preview) {
        if (AdmitFace(t, *a)) gst_structure_set(s, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
        return;
      }
      if (AdmitFace(t, *a)) RecordFace(name, *c, t, std::move(a), false);
      return;
    }
    if (gallery_policy_.actor_slots) {
      if (!actors_.Ready() || a->frame.id <= std::max(t.face_frame, t.switched_frame)) return;
      if (preview) {
        // A good FIQA score is not proof of identity. Retry unknown faces.
        gst_structure_set(s, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
        return;
      }
      ++candidates_;
      const auto match = actors_.Match(a->vector);
      if (match.id && match.score >= actor_score_ && match.margin >= actor_margin_)
        BindFace(gst_structure_get_string(s, "camera_id"), *c, t, std::move(a), match);
      return;  // Unknown faces are neither enrolled nor saved.
    }
    const bool better = !best || a->quality > best->quality ||
        (local_ && a->quality == best->quality && (a->geometry > best->geometry ||
            (a->geometry == best->geometry && a->frame.id < best->frame.id)));
    if (preview) {
      if (local_ && better) gst_structure_set(s, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      return;
    }
    if (better) best = std::move(a);
    ++candidates_;
  }

 private:
  static unsigned Limit(const char* key, unsigned fallback, unsigned upper, unsigned lower = 1) {
    const auto* text = g_getenv(key);
    if (!text || !*text) return fallback;
    char* end = nullptr;
    auto value = g_ascii_strtoull(text, &end, 10);
    return end != text && !*end && value >= lower && value <= upper ? static_cast<unsigned>(value) : fallback;
  }

  // Called under mu_. Only the identity worker mutates the body gallery.
  void RevokeSource(const std::string& name, const Camera& c, const Track& t) {
    if (!t.person) return;
    revoked_.emplace_back(t.person, Source(name, c.session, t.id));
    wake_identity_.notify_one();
  }

  void SuppressDuplicate(const std::string& name, const Camera& c, Track& t,
                         uint64_t slot, float score) {
    if (!t.face_duplicate)
      std::fprintf(stderr, "[ACTOR_CONFLICT] camera=%s track=%s slot=%llu score=%.4f\n",
                   name.c_str(), t.id.c_str(), static_cast<unsigned long long>(slot), score);
    RevokeSource(name, c, t);
    t.face_locked = false;
    t.face_duplicate = true;
    t.needs_actor_body = false;
    t.best.reset();
    t.confirmed_view.reset();
    t.review_frame = 0;
    MakeUncertain(t, {0, reid::IdentityStatus::Uncertain, score, 0, "face_duplicate"});
  }

  void BindFace(const std::string& name, Camera& c, Track& t, std::shared_ptr<const Face> face,
                const reid::ActorMatch& match) {
    // Compare face scores only with other face scores. A body-only claim
    // always yields. Different cameras may own the same slot concurrently.
    if (t.face_locked && t.person != match.id && match.score <= t.decision.score) return;
    for (auto& [key, other] : c.tracks) {
      if (&other == &t || other.person != match.id || !t.simultaneous.count(other.serial) ||
          other.frame.id < face->frame.id) continue;
      if (other.face_locked) {
        if (other.decision.score >= match.score) {
          if (!t.face_locked) SuppressDuplicate(name, c, t, match.id, match.score);
          return;
        }
        SuppressDuplicate(name, c, other, match.id, other.decision.score);
      } else {
        RevokeSource(name, c, other);
        other.confirmed_view.reset();
        other.review_frame = 0;
        MakeUncertain(other, {0, reid::IdentityStatus::Uncertain, -1, 0, "face_priority"});
      }
    }
    const bool same = t.face_locked && t.person == match.id;
    t.face_frame = face->frame.id;
    if (!same || !t.best || BetterFace(*face, *t.best)) t.best = std::move(face);
    if (same) {
      if (match.score > t.decision.score) {
        t.decision.score = match.score;
        t.decision.margin = match.margin;
      }
      return;
    }
    const auto previous = t.person;
    if (previous != match.id) RevokeSource(name, c, t);
    if (t.face_locked) {
      // A new actor on the same tracker must not inherit the former actor's body.
      t.quality_samples.DiscardBefore(t.face_frame);
      t.best_body.reset();
    }
    t.person = match.id;
    t.decision = {match.id, reid::IdentityStatus::Matched, match.score, match.margin, "actor_face"};
    t.face_locked = true;
    t.needs_actor_body = true;
    t.face_duplicate = t.appearance_changed = false;
    t.temporary = t.review_frame = 0;
    t.confirmed_view.reset();
    t.ground_review = {};
    t.excluded_persons.erase(match.id);
    ++decision_reasons_["actor_face"];
    std::fprintf(stderr, "[BOX_ID] camera=%s session=%s track=%s box_run=%s id=P%06llu "
                         "action=face frame=%llu score=%.4f margin=%.4f previous=%llu reason=actor_face\n",
                 name.c_str(), c.session.c_str(), t.id.c_str(), box_run_.c_str(),
                 static_cast<unsigned long long>(match.id), static_cast<unsigned long long>(t.face_frame),
                 match.score, match.margin, static_cast<unsigned long long>(previous));
    if (t.last_body_clean && !t.quality_samples.History().empty() && body_jobs_.size() < kBodyQueue) {
      body_jobs_.push_back({name, c.session, t.id, t.box.track_id, t.frame, t.box, {}, 0, {}});
      ++t.awaiting_quality;
      wake_identity_.notify_one();
    }
  }

  void SaveFace(const std::string& name, const Camera& c, const Track& t) {
    const auto& f = *t.best;
    auto image = std::make_shared<media::SampleImage>();
    image->width = image->height = 112;
    image->rgb.assign(f.bgr.begin(), f.bgr.end());
    for (size_t i = 0; i < image->rgb.size(); i += 3)
      std::swap(image->rgb[i], image->rgb[i+2]);
    media::TrackSample sample;
    sample.face = true;
    sample.camera = name;
    sample.session = c.session;
    sample.track = t.id;
    sample.box_run = box_run_;
    sample.frame = f.frame.id;
    sample.timestamp_ms = f.frame.ms;
    sample.frame_width = f.frame.w;
    sample.frame_height = f.frame.h;
    sample.bbox = {f.x1, f.y1, f.x2, f.y2};
    sample.feature = f.vector;
    sample.image = std::move(image);
    sample.geometry = f.geometry;
    sample.fiqa = f.quality;
    sample.detection = f.score;
    writer_->TryEnqueue(std::move(sample));
  }

  void FinishPeer(const std::string& name, const std::string& session, const Track& t) {
    // Resolve late assignments in either closing order, including two queued finals.
    const auto resolve = [&](Track& other) {
      if (other.simultaneous.erase(t.serial) && t.person > gallery_policy_.actor_slots)
        other.excluded_persons.insert(t.person);
    };
    if (auto c = cameras_.find(name); c != cameras_.end())
      for (auto& [key, other] : c->second.tracks) resolve(other);
    for (auto& [id, closed] : closing_)
      if (closed.camera == name) resolve(closed.track);
    if (t.person && !t.samples.empty() && !t.appearance_changed && !t.review_frame) {
      auto& visits = visits_[name];
      visits.push_back({t.person, t.seen, t.box, t.samples.back(), session});
      if (visits.size() > 512) visits.pop_front();
    }
  }

  Track* FindBodyTrack(const BodyJob& job) {
    auto c = cameras_.find(job.camera);
    if (stopped_ || c == cameras_.end() || c->second.session != job.session) return nullptr;
    auto it = c->second.tracks.find(job.local_id);
    if (it != c->second.tracks.end() && it->second.id == job.track) return &it->second;
    // Short rejoin preserves the track UUID but changes its ByteTrack key.
    for (auto& [key, track] : c->second.tracks)
      if (track.id == job.track) return &track;
    return nullptr;
  }

  std::set<uint64_t> ActivePersons() const {
    std::set<uint64_t> active;
    for (const auto& [name, c] : cameras_)
      for (const auto& [id, t] : c.tracks)
        if (t.person) active.insert(t.person);
    return active;
  }

  std::set<uint64_t> Exclusions(const std::string& name, const Track& t) const {
    auto result = t.excluded_persons;
    for (const auto& [id, other] : cameras_.at(name).tracks)
      // A tracker can momentarily split one actor into two co-visible boxes.
      // An actor slot is exclusive while present, not for the whole lifetime
      // of every track that once crossed it. Keep ordinary exclusions intact.
      if (other.person && t.simultaneous.count(other.serial) &&
          (other.person > gallery_policy_.actor_slots || other.frame.id >= t.frame.id))
        result.insert(other.person);
    return result;
  }

  // Reconnect a published fragment without rewriting UUIDs or the event stream.
  // A lone high cosine in the global gallery is insufficient in a crowd.
  reid::IdentityDecision Continuation(const Camera& camera, const std::string& name, const Track& t,
                                      reid::IdentityObservation& o) const {
    std::map<uint64_t, float> scores;
    const auto consider = [&](uint64_t id, Time last, const Person& box, const Body& sample) {
      if (!id || o.excluded.count(id) || last >= t.first_seen || o.samples.size() < 2) return;
      const auto gap = t.first_seen - last;
      const bool short_gap = gap <= reconnect_;
      if (gap > std::min(visit_history_, 12s) ||
          Overlap(t.first_box, box) < (short_gap ? .50 : .70)) return;
      float score = 1;
      for (const auto& item : o.samples)
        score = std::min(score, reid::Cosine(item.feature, sample.vector));
      if (score < (short_gap ? .90f : .93f)) return;
      scores[id] = std::max(scores[id], score);
    };
    for (const auto& [key, old] : camera.tracks) {
      if (!old.person || &old == &t || o.excluded.count(old.person)) continue;
      o.reserved.insert(old.person);
      if (old.frame.id < t.first && !old.appearance_changed && !old.review_frame && !old.samples.empty())
        consider(old.person, old.seen, old.box, *old.samples.back());
    }
    auto visits = visits_.find(name);
    if (visits != visits_.end())
      for (const auto& v : visits->second)
        if (v.session == camera.session && !o.reserved.count(v.person))
          consider(v.person, v.last, v.box, *v.sample);
    float best = -1, runner = -1;
    uint64_t winner = 0;
    for (auto [id, score] : scores) {
      if (score > best) { runner = best; best = score; winner = id; }
      else runner = std::max(runner, score);
    }
    if (!winner || best < reconnect_similarity_ || best - runner < reconnect_margin_) return {};
    return {winner, reid::IdentityStatus::Matched, best, best - runner, "fragment_rejoin"};
  }

  void ScoreBody(const BodyJob& job, reid::BodyIdentityManager& gallery) {
    const auto start = Clock::now();
    body_queue_time_.Add(start - job.queued);
    if (!job.image) {
      AssignBody(job, gallery, {});
      return;
    }
    const auto& p = job.box;
    const auto& image = *job.image;
    auto sample = std::make_shared<media::TrackSample>();
    sample->camera = job.camera;
    sample->session = job.session;
    sample->track = job.track;
    sample->box_run = box_run_;
    sample->frame = job.frame.id;
    sample->timestamp_ms = job.frame.ms;
    sample->frame_width = job.frame.w;
    sample->frame_height = job.frame.h;
    sample->bbox = {double(p.x), double(p.y), double(p.x)+p.width, double(p.y)+p.height};
    sample->feature = job.vector;
    sample->image = job.image;
    sample->body = reid::EvaluateBodyQuality(p.width, p.height, p.confidence, job.overlap,
        reid::BodySharpness(image.rgb, image.width, image.height));
    body_compute_.Add(Clock::now() - start);
    AssignBody(job, gallery, std::move(sample));
  }

  static std::string Source(const std::string& camera, const std::string& session,
                            const std::string& track) {
    return camera + "/" + session + "/" + track;
  }

  void MakeUncertain(Track& track, reid::IdentityDecision decision) {
    // Time spent bound to the previous subject is not evidence for a new
    // enrollment. Reuse and face confirmation can still happen immediately.
    if (track.person && gallery_policy_.actor_slots) {
      track.enrollment_since = track.seen;
      track.age_checked = track.timeout_checked = false;
    }
    track.person = 0;
    track.decision = decision;
    if (!track.temporary) {
      track.temporary = next_temporary_++;
      ++identities_uncertain_;
    }
  }

  reid::IdentityObservation ObservationFor(const Track& t, const std::string& source,
                                           std::set<uint64_t> excluded, bool final) const {
    auto samples = gallery_policy_.evidence_policy ?
        t.quality_samples.Evidence(pending_samples_, track_consistency_) :
        t.quality_samples.Consensus(pending_samples_, track_consistency_);
    const auto history_count = t.quality_samples.History().size();
    const bool timed_out = Clock::now() - t.enrollment_since >= pending_timeout_;
    reid::IdentityObservation o{source, std::move(samples), std::move(excluded), ActivePersons(), final,
            history_count >= pending_samples_ || timed_out, history_count, timed_out,
            std::chrono::duration_cast<std::chrono::milliseconds>(t.seen - t.enrollment_since)};
    // After a revocation allow a full window of fresh observations for
    // reacquisition. A delayed inference reply cannot age the evidence.
    o.reviewing_revocation = t.enrollment_since > t.first_seen && o.observed_for < pending_timeout_;
    if (t.ground_paused) o.appearance_floor = ground_appearance_floor_;
    if (gallery_policy_.enrollment_detection > 0) {
      const auto& a = t.first_box;
      const auto& b = t.box;
      // A moving distant walker may never reach the confidence required
      // of a stationary box. Compare centers in units of body height.
      o.displaced = std::hypot((a.x + .5*a.width) - (b.x + .5*b.width),
                               (a.y + .5*a.height) - (b.y + .5*b.height)) >
                    .5 * std::max(a.height, b.height);
    }
    if (!t.ground.empty()) {
      o.appearance_floor = ground_appearance_floor_;
      if (o.observed_for >= gallery_policy_.independent_min_observed && o.samples.size() >= 2) o.settle = true;
    }
    return o;
  }

  void ApplyDecision(Track& t, const reid::IdentityObservation& o, reid::IdentityDecision d,
                     reid::BodyIdentityManager& gallery, const std::string& camera,
                     const std::string& session) {
    if (t.face_locked || t.face_duplicate) return;
    if (d.id && !gallery.Bind(o, d, Clock::now()))
      d = {0, reid::IdentityStatus::Uncertain, d.score, d.margin, "gallery_admission"};
    ++decision_reasons_[d.reason];
    t.timeout_checked = o.settle;
    if (d.id) {
      t.person = d.id;
      t.ground_review = {};
      if ((std::string_view(d.reason) == "ground_match" || std::string_view(d.reason) == "ground_pair" ||
           std::string_view(d.reason) == "ground_review") &&
          !o.samples.empty()) t.confirmed_view = o.samples.front().feature;
      t.temporary = 0;
      t.decision = d;
      const bool created = d.status == reid::IdentityStatus::New;
      if (created) ++identities_created_;
      else ++identities_matched_;
      std::fprintf(stderr, "[BOX_ID] camera=%s session=%s track=%s box_run=%s id=P%06llu "
                           "action=%s frame=%llu support=%zu score=%.4f margin=%.4f final=%d reason=%s "
                           "eligible=%llu blocked=%llu blocked_score=%.4f veto=%s\n",
          camera.c_str(), session.c_str(), t.id.c_str(), box_run_.c_str(),
          static_cast<unsigned long long>(d.id), created ? "new" : "reuse",
          static_cast<unsigned long long>(t.frame.id), o.samples.size(), d.score, d.margin, o.final, d.reason,
          static_cast<unsigned long long>(d.candidate), static_cast<unsigned long long>(d.blocked),
          d.blocked_score, d.veto);
    } else if (d.status == reid::IdentityStatus::Uncertain) {
      if (!t.temporary)
        std::fprintf(stderr, "[BOX_UNCERTAIN] camera=%s track=%s id=T%llu reason=%s "
                             "score=%.4f margin=%.4f final=%d\n",
            camera.c_str(), t.id.c_str(), static_cast<unsigned long long>(next_temporary_),
            d.reason, d.score, d.margin, o.final);
      MakeUncertain(t, d);
    } else if (!t.temporary) {
      t.decision = d;
      ++identities_pending_;
    }
  }

  // Snapshot only live overlapping views. No gallery search in the video callback.
  void CollectGround(const std::string& name, const Track& track, const reid::IdentityObservation& o,
                     std::vector<reid::GroundPeer>& peers, std::vector<reid::GroundPath>& neighbours) const {
    for (const auto& [camera, c] : cameras_) {
      for (const auto& [key, other] : c.tracks) {
        if (&other == &track || !other.started || other.ground.size() < 3 ||
            other.ground.back().time_ms != other.frame.monotonic_ms) continue;
        if (camera == name) {
          neighbours.push_back(other.ground);
          continue;
        }
        const auto& history = other.quality_samples.History();
        if (o.excluded.count(other.person) || o.reserved.count(other.person) ||
            history.empty() || other.seen + 500ms < track.seen ||
            (!other.person && history.back().quality < gallery_policy_.single_min_quality) ||
            other.appearance_changed || other.frame.monotonic_ms < history.back().timestamp_ms ||
            other.frame.monotonic_ms - history.back().timestamp_ms > 6000) continue;
        peers.push_back({other.person, other.id, other.ground, history.back().feature});
      }
    }
  }

  Track* GroundPeerActive(const reid::GroundMatch& match, const Track& query, std::string& camera) {
    for (auto& [name, c] : cameras_)
      for (auto& [key, other] : c.tracks)
        if (other.id == match.source && other.person == match.id && !other.appearance_changed &&
            other.seen <= query.seen + 400ms && query.seen <= other.seen + 400ms &&
            !other.ground.empty() && other.ground.back().time_ms == other.frame.monotonic_ms) {
          camera = name;
          return &other;
        }
    return nullptr;
  }

  bool CanReview(const Track& t) const {
    return ground_review_ && !t.appearance_changed && t.decision.status == reid::IdentityStatus::New &&
        !t.ground.empty() && t.seen - t.first_seen < 15s;
  }

  // Never move an established multi-camera identity, or let two new tracks
  // exchange IDs. Prefer a group corroborated by more cameras, then the older ID.
  bool PreferPeer(const Track& t, uint64_t candidate) const {
    unsigned support = 0;
    for (const auto& [name, c] : cameras_) {
      for (const auto& [key, other] : c.tracks) {
        if (&other == &t || !other.person || other.seen + 500ms < t.seen) continue;
        if (other.person == t.person) return false;
        if (other.person == candidate && !other.appearance_changed) ++support;
      }
    }
    return support > 1 || (support == 1 && candidate < t.person);
  }

  // Run on the identity worker under mu_. Only change the camera's bindings,
  // never the tracker keys. A new fragment may have no pre-crossing view.
  bool ReviewCrossing(const BodyJob& job, Track& t, reid::BodyIdentityManager& gallery) {
    auto& camera = cameras_.at(job.camera);
    const auto evidence = [&](const Track& track) {
      auto views = track.quality_samples.Consensus(2, track_consistency_);
      if (!track.Crossing() || views.size() != 2 || views.back().frame < track.crossing_start ||
          views.back().frame <= track.face_frame || track.frame.monotonic_ms > views.front().timestamp_ms + 1500 ||
          !gallery.ActorSwitch(track.person, views)) views.clear();
      return views;
    };
    auto views = evidence(t);
    if (views.empty()) return false;
    const auto candidate = [&](const Track& track, const auto& samples) {
      reid::IdentityObservation o;
      o.track = Source(job.camera, job.session, track.id);
      o.samples = samples;
      return gallery.Decide(o, Clock::now());
    };
    auto next = candidate(t, views);
    if (!next.id || next.id > gallery_policy_.actor_slots || next.id == t.person) return false;
    const auto change = [&](Track& track, auto decision, const auto& samples) {
      const auto old = track.person;
      gallery.Revoke(old, Source(job.camera, job.session, track.id));
      track.face_locked = track.needs_actor_body = track.appearance_changed = false;
      track.best.reset();
      track.best_body.reset();
      track.confirmed_view.reset();
      track.review_frame = 0;
      track.switched_frame = samples.front().frame;
      track.quality_samples.DiscardBefore(samples.back().frame);
      track.before_crossing.reset();
      track.crossing_start = 0;
      track.person = decision.id;
      decision.reason = "crossing_osnet";
      track.decision = decision;
      ++identities_corrected_;
      std::fprintf(stderr, "[BOX_CROSS] camera=%s track=%s frame=%llu old=%llu new=%llu score=%.4f\n",
          job.camera.c_str(), track.id.c_str(), static_cast<unsigned long long>(track.frame.id),
          static_cast<unsigned long long>(old), static_cast<unsigned long long>(decision.id), decision.score);
    };
    for (auto& [key, other] : camera.tracks) {
      if (other.person != next.id || other.frame.id != t.frame.id) continue;
      // Occupied slot: require reciprocal predictions and a better one-to-one
      // assignment. For two tracks there are just two permutations.
      auto peer = evidence(other);
      if (peer.empty() || !t.before_crossing || !other.before_crossing) return false;
      auto reverse = candidate(other, peer);
      if (reverse.id != t.person) return false;
      const auto gain = [&](const auto& v, const Track& a, const Track& b) {
        return reid::Cosine(v.front().feature, b.before_crossing->vector) -
               reid::Cosine(v.front().feature, a.before_crossing->vector);
      };
      if (gain(views, t, other) + gain(peer, other, t) <= 2*gallery_policy_.margin) return false;
      change(other, reverse, peer);
      break;
    }
    change(t, next, views);
    return true;
  }

  void AssignBody(const BodyJob& job, reid::BodyIdentityManager& gallery,
                  std::shared_ptr<media::TrackSample> sample) {
    reid::IdentityObservation o;
    reid::IdentityDecision continuation;
    std::vector<reid::BodyTemplate> recent;
    reid::GroundPath path;
    std::vector<reid::GroundPeer> peers;
    std::vector<reid::GroundPath> neighbours;
    uint64_t assigned = 0;
    uint64_t review_frame = 0;
    std::optional<Feature> confirmed_view;
    bool closing = false;
    const auto source = Source(job.camera, job.session, job.track);
    const auto find = [&]() -> Track* {
      auto ended = closing_.find(job.track);
      return ended != closing_.end() ? &ended->second.track : FindBodyTrack(job);
    };
    {
      std::lock_guard lock(mu_);
      auto* t = find();
      if (!t) { ++body_dropped_; return; }
      closing = closing_.count(job.track) != 0;
      if (t->awaiting_quality) --t->awaiting_quality;
      if (!closing && Clock::now() - job.queued > 2s) {
        ++body_dropped_;
        ++expired_jobs_;
        return;
      }
      if (wire_ && !closing && sample && sample->body.body >= kMinBodyQuality && job.foot) {
        auto body = std::make_shared<Body>();
        body->vector = job.vector;
        body->frame = job.frame;
        body->box = job.box;
        body->foot = job.foot;
        body->quality = sample->body.body;
        body->index = t->next_body_index++;
        if (t->body_uplink.size() == kPendingBodySamples) {
          t->body_uplink.pop_front();
          ++drops_;
        }
        t->body_uplink.push_back(std::move(body));
      }
      if (!local_ || t->face_duplicate) return;
      if (sample && t->Crossing() && job.overlap >= .30) return;
      if (sample) {
        if (!t->quality_samples.Add({job.vector, sample->body.body, job.frame.id,
                                    job.frame.monotonic_ms, job.box.confidence}, embedding_history_,
                                    gallery_policy_.evidence_policy ? gallery_policy_.duplicate_similarity : 2.f)) {
          ++invalid_samples_;
          return;
        }
        t->last_body_clean = job.overlap < .30 && !job.box.foot_occluded;
        auto& best = t->best_body;
        if (!best || sample->body.body > best->body.body ||
            (sample->body.body == best->body.body && sample->frame < best->frame))
          best = sample;
      }
      if (!closing && sample && t->Crossing() && t->person && t->person <= gallery_policy_.actor_slots &&
          ReviewCrossing(job, *t, gallery)) {
        t->best_body = sample;
        return;
      }
      if (t->face_locked) {
        // No body search, correction or new ID for a face-confirmed track.
        // Seed only from a clean observation close to the matching face.
        const auto& history = t->quality_samples.History();
        if (history.empty() || !t->last_body_clean) return;
        const auto& last = history.back();
        if (last.frame <= t->face_frame + TrackerFps() && t->face_frame <= last.frame + TrackerFps()) {
          gallery.BindActor(t->person, source, {last}, Clock::now());
          t->needs_actor_body = false;
        } else if (sample && last.frame > t->face_frame) {
          t->needs_actor_body = false;
          gallery.Learn(t->person, source, last, Clock::now());
        }
        return;
      }
      if (closing || !t->started) return;
      assigned = t->person;
      if (assigned && job.ground_only && !CanReview(*t)) return;
      if (assigned) confirmed_view = t->confirmed_view;
      if (sample) t->last_ground_review = Clock::now();
      if (!assigned || job.ground_only) o = ObservationFor(*t, source, Exclusions(job.camera, *t), false);
      if (!assigned && gallery_policy_.evidence_policy)
        continuation = Continuation(cameras_.at(job.camera), job.camera, *t, o);
      if (!o.samples.empty() && t->ground.size() >= 4 &&
          t->ground.back().time_ms == t->frame.monotonic_ms && t->frame.monotonic_ms >= o.samples.front().timestamp_ms &&
          t->frame.monotonic_ms - o.samples.front().timestamp_ms <= (assigned ? 5200u : 1600u) &&
          (o.samples.size() >= 2 || o.samples.front().quality >= gallery_policy_.single_min_quality)) {
        path = t->ground;
        CollectGround(job.camera, *t, o, peers, neighbours);
      }
      if (assigned && sample) {
        review_frame = t->review_frame;
        recent = t->quality_samples.Consensus(review_frame ? 2 : correction_samples_, track_consistency_);
        while (!recent.empty() && recent.back().frame < review_frame) recent.pop_back();
      }
    }

    const auto before = Clock::now();
    if (assigned && job.ground_only) {
      const auto match = peers.empty() ? reid::GroundMatch{} :
          reid::AssociateGround(ground_policy_, path, o.samples.front().feature, peers, neighbours);
      identity_compute_.Add(Clock::now() - before);
      std::lock_guard lock(mu_);
      auto* t = find();
      if (!t || closing_.count(job.track) || t->person != assigned || !CanReview(*t)) return;
      std::string peer_camera;
      if (!match.id || match.id == assigned || match.cosine < ground_policy_.seed_cosine ||
          match.distance_m > .7 * ground_policy_.radius_m ||
          !PreferPeer(*t, match.id) || !GroundPeerActive(match, *t, peer_camera) ||
          t->frame.monotonic_ms != t->ground.back().time_ms || t->frame.monotonic_ms < path.back().time_ms ||
          t->frame.monotonic_ms - path.back().time_ms > 300 || Exclusions(job.camera, *t).count(match.id)) {
        t->ground_review = {};
        return;
      }
      if (!t->ground_review.Confirm(match.id, path.back().time_ms)) return;
      ApplyDecision(*t, o, {match.id, reid::IdentityStatus::Matched, match.cosine, 0, "ground_review"},
                    gallery, job.camera, job.session);
      if (t->person == match.id) {
        gallery.Revoke(assigned, source);
        ++identities_corrected_;
      }
      return;
    }
    if (assigned) {
      if (recent.empty()) return;
      const auto contradicts = [&](const auto& item) {
        return item.quality >= gallery_policy_.learn_min_quality &&
            (!confirmed_view || reid::Cosine(*confirmed_view, item.feature) < track_consistency_) &&
            !gallery.Consistent(assigned, item.feature);
      };
      // Feet can remain hidden long after two torsos separate. Two agreeing
      // predictions may trigger reassignment, but never learn an occluded crop.
      if (job.overlap >= .30) return;
      const bool switched = gallery.ActorSwitch(assigned, recent);
      if (job.box.foot_occluded && !switched) return;
      const bool correction = switched || (recent.size() >= (review_frame ? 2 : correction_samples_) &&
          std::all_of(recent.begin(), recent.end(), contradicts));
      if (!correction) {
        const bool changed = contradicts(recent.front()) ||
            (!review_frame && gallery_policy_.evidence_policy && recent.size() == 1);
        {
          std::lock_guard lock(mu_);
          auto* t = find();
          if (!t || t->face_locked || t->person != assigned || t->review_frame != review_frame) return;
          t->appearance_changed = changed;
          if (!changed) t->review_frame = 0;
        }
        if (!changed) {
          bool bound;
          {
            std::lock_guard lock(mu_);
            const auto* t = find();
            bound = t && !t->face_locked && !closing_.count(job.track) && t->person == assigned && !t->review_frame &&
                !Exclusions(job.camera, *t).count(assigned);
          }
          if (bound) gallery.Learn(assigned, source, recent.front(), Clock::now());
        }
        identity_compute_.Add(Clock::now() - before);
        return;
      }
      // A worker walking into a different light is not a new enrollment.
      // Validate a replacement before taking away the current binding. While
      // evidence is inconclusive, do not teach that appearance to the gallery.
      if (gallery_policy_.actor_slots && gallery_policy_.evidence_policy &&
          assigned > gallery_policy_.actor_slots) {
        {
          std::lock_guard lock(mu_);
          auto* t = find();
          if (!t || t->face_locked || t->person != assigned || closing_.count(job.track)) return;
          o = ObservationFor(*t, source, Exclusions(job.camera, *t), false);
        }
        o.samples = recent;
        o.rejected = assigned;
        const auto replacement = gallery.Decide(o, before);
        identity_compute_.Add(Clock::now() - before);
        std::lock_guard lock(mu_);
        auto* t = find();
        if (!t || t->face_locked || t->person != assigned || closing_.count(job.track) ||
            t->review_frame != review_frame) return;
        t->appearance_changed = true;
        if (replacement.status != reid::IdentityStatus::Matched ||
            Exclusions(job.camera, *t).count(replacement.id)) return;
        if (replacement.id > gallery_policy_.actor_slots &&
            replacement.score < gallery_policy_.single_match_similarity) return;
        ApplyDecision(*t, o, replacement, gallery, job.camera, job.session);
        if (t->person == replacement.id) {
          gallery.Revoke(assigned, source);
          t->review_frame = 0;
          t->appearance_changed = false;
          t->confirmed_view.reset();
          t->quality_samples.DiscardBefore(recent.back().frame);
          t->best_body = sample;
          ++identities_corrected_;
        }
        return;
      }
      {
        std::lock_guard lock(mu_);
        auto* t = find();
        if (!t || t->face_locked || closing_.count(job.track) || t->person != assigned || t->review_frame != review_frame) return;
        t->review_frame = 0;
        t->confirmed_view.reset();
        t->appearance_changed = false;
        std::fprintf(stderr, "[BOX_REVOKE] camera=%s track=%s id=P%06llu frame=%llu reason=appearance_conflict\n",
            job.camera.c_str(), t->id.c_str(), static_cast<unsigned long long>(assigned),
            static_cast<unsigned long long>(t->frame.id));
        MakeUncertain(*t, {0, reid::IdentityStatus::Uncertain, -1, 0, "appearance_conflict"});
        const auto first_recent = recent.back().frame;
        t->quality_samples.DiscardBefore(first_recent);
        o = ObservationFor(*t, source, Exclusions(job.camera, *t), false);
        o.rejected = assigned;
        if (t->best_body && t->best_body->frame < first_recent) t->best_body = sample;
        ++identities_corrected_;
      }
      gallery.Revoke(assigned, source);
      o.samples = std::move(recent);
      o.budget_spent = true;
    }

    reid::GroundMatch match;
    if (!peers.empty()) {
      match = reid::AssociateGround(ground_policy_, path, o.samples.front().feature, peers, neighbours);
      o.incompatible = match.incompatible;
      o.corroborated_views = !match.id && !match.source.empty() && o.samples.size() >= 2;
    }
    if (job.ground_only && !match.id && !o.corroborated_views && !continuation.id) return;
    const bool reconnect = continuation.id && !o.incompatible.count(continuation.id) &&
        gallery.Consistent(continuation.id, o.samples.front().feature);
    auto decision = match.id ?
        reid::IdentityDecision{match.id, reid::IdentityStatus::Matched, match.cosine, 0, "ground_match"} :
        reconnect ? continuation : gallery.Decide(o, before);
    identity_compute_.Add(Clock::now() - before);
    std::lock_guard lock(mu_);
    auto* t = find();
    if (!t || closing_.count(job.track) || t->person || t->face_duplicate) return;
    std::string peer_camera;
    Track* peer = nullptr;
    if (match.id || (o.corroborated_views && !reconnect)) {
      peer = GroundPeerActive(match, *t, peer_camera);
      if (!peer || t->ground.empty() || t->frame.monotonic_ms < path.back().time_ms ||
          t->frame.monotonic_ms - path.back().time_ms > 300 || t->frame.monotonic_ms != t->ground.back().time_ms) return;
    }
    if (!path.empty()) {
      t->spatial_veto = std::move(match.incompatible);
      t->spatial_at = t->seen;
    }
    if (decision.id && Exclusions(job.camera, *t).count(decision.id))
      decision = {0, reid::IdentityStatus::Uncertain, decision.score, decision.margin, "same_camera_conflict"};
    o.active = ActivePersons();
    ApplyDecision(*t, o, decision, gallery, job.camera, job.session);
    // Only a newly allocated identity can be shared without a second gallery search.
    if (peer && !peer->person && t->person && decision.status == reid::IdentityStatus::New) {
      const auto& session = cameras_.at(peer_camera).session;
      auto other = ObservationFor(*peer, Source(peer_camera, session, peer->id), Exclusions(peer_camera, *peer), false);
      if (!other.samples.empty() && !other.excluded.count(t->person))
        ApplyDecision(*peer, other, {t->person, reid::IdentityStatus::Matched, match.cosine, 0, "ground_pair"},
                      gallery, peer_camera, session);
    }
  }

  void Finalize(ClosingTrack closed, reid::BodyIdentityManager& gallery) {
    auto& t = closed.track;
    if (!t.person && !t.face_duplicate && !t.quality_samples.History().empty()) {
      reid::IdentityObservation o;
      {
        std::lock_guard lock(mu_);
        closed.excluded.insert(t.excluded_persons.begin(), t.excluded_persons.end());
        if (cameras_.count(closed.camera)) {
          auto current = Exclusions(closed.camera, t);
          closed.excluded.merge(current);
        }
        o = ObservationFor(t, Source(closed.camera, closed.session, t.id), std::move(closed.excluded), true);
        if (t.seen - t.spatial_at <= 500ms) o.incompatible = t.spatial_veto;
      }
      const auto before = Clock::now();
      auto decision = gallery.Decide(o, before);
      identity_compute_.Add(Clock::now() - before);
      std::lock_guard lock(mu_);
      if (auto camera = cameras_.find(closed.camera); camera != cameras_.end()) {
        if (decision.id && Exclusions(closed.camera, t).count(decision.id))
          decision = {0, reid::IdentityStatus::Uncertain, decision.score, decision.margin, "same_camera_conflict"};
      }
      o.active = ActivePersons();
      ApplyDecision(t, o, decision, gallery, closed.camera, closed.session);
    }
    if (closed.pending_peer) {
      std::lock_guard lock(mu_);
      FinishPeer(closed.camera, closed.session, t);
    }
    // The best crop may have left the short consensus buffer before a
    // worker was identified. Offer it once, after all corrections, using
    // the same confidence and similarity gates as ordinary online learning.
    if (gallery_policy_.actor_slots && t.person > gallery_policy_.actor_slots &&
        t.best_body && t.best_body->body.occlusion_iou < .30) {
      const auto& b = *t.best_body;
      reid::BodyTemplate view{b.feature, b.body.body, b.frame, b.timestamp_ms, b.body.detection};
      if (reid::Normalize(view.feature))
        gallery.Learn(t.person, Source(closed.camera, closed.session, t.id), view, Clock::now());
    }
    if (writer_ && t.best_body) {
      t.best_body->person = t.person;
      t.best_body->temporary = t.temporary;
      t.best_body->identity = t.decision;
      const auto support = gallery_policy_.evidence_policy ?
          t.quality_samples.Evidence(pending_samples_, track_consistency_).size() :
          t.quality_samples.Consensus(pending_samples_, track_consistency_).size();
      t.best_body->identity_samples = static_cast<unsigned>(support);
      writer_->TryEnqueue(std::move(*t.best_body));
    }
  }

  reid::BodyIdentityPolicy GalleryPolicy() const {
    reid::BodyIdentityPolicy policy;
    policy.similarity = Setting("AIBOX_OSNET_SIMILARITY", .70f);
    policy.margin = margin_;
    policy.uncertain_margin = std::min(policy.similarity, Setting("AIBOX_OSNET_UNCERTAIN_MARGIN", .08f));
    policy.learn_similarity = Setting("AIBOX_OSNET_LEARN_SIMILARITY", -1);
    policy.learn_min_quality = Setting("AIBOX_OSNET_LEARN_MIN_QUALITY", 0);
    policy.duplicate_similarity = Setting("AIBOX_OSNET_DUPLICATE_SIMILARITY", .985f);
    policy.capacity = Limit("AIBOX_OSNET_GALLERY_CAPACITY", 4096, 1000000, 0);
    policy.ttl = std::chrono::seconds(Limit("AIBOX_OSNET_GALLERY_TTL_SECONDS", 600, 86400, 0));
    policy.max_per_identity = Limit("AIBOX_OSNET_MAX_EMBEDDINGS_PER_IDENTITY", 20, 256);
    policy.max_per_track = std::min(policy.max_per_identity,
        size_t{Limit("AIBOX_OSNET_MAX_EMBEDDINGS_PER_TRACK", 5, 256)});
    policy.pending_samples = pending_samples_;
    policy.evidence_policy = Limit("AIBOX_OSNET_EVIDENCE_POLICY", 0, 1, 0) != 0;
    policy.single_min_quality = Setting("AIBOX_OSNET_SINGLE_MIN_QUALITY", .70f);
    policy.single_match_similarity = Setting("AIBOX_OSNET_SINGLE_MATCH_SIMILARITY", .76f);
    policy.independent_min_observed = std::chrono::milliseconds(
        Limit("AIBOX_OSNET_INDEPENDENT_MIN_OBSERVED_MS", 1500, 60000, 0));
    policy.top_k = Limit("AIBOX_OSNET_TOP_K", 3, 20);
    const char* path = g_getenv("AIBOX_ACTOR_GALLERY");
    if (LocalTrackSamplesEnabled() && !TrackWireEnabled() && path && *path) policy.actor_slots = 3;
    policy.camera_pairs = Limit("AIBOX_OSNET_CAMERA_PAIRS", 0, 1, 0) != 0;
    policy.enrollment_detection = Setting("AIBOX_OSNET_ENROLLMENT_DETECTION", 0);
    return policy;
  }

  void ProcessBodies() {
    reid::BodyIdentityManager gallery(gallery_policy_);
    const char* path = g_getenv("AIBOX_ACTOR_BODY_GALLERY");
    if (gallery_policy_.actor_slots && path && *path) {
      reid::ActorGallery bodies;
      size_t count = 0;
      if (bodies.Load(path)) {
        const auto now = Clock::now();
        uint64_t id = 0;
        for (const auto& slot : bodies.Slots()) {
          ++id;
          for (const auto& feature : slot)
            gallery.BindActor(id, "enrolled-" + std::to_string(++count), {{feature, 1.0}}, now);
        }
      }
      const char* model = g_getenv("AIBOX_ACTOR_BODY_CALIBRATION");
      const bool calibrated = count && model && *model && gallery.LoadActorCalibration(model);
      std::fprintf(stderr, "[ACTOR_BODY_GALLERY] templates=%zu calibrated=%d\n", count, calibrated);
    }
    auto next = Clock::now() + 30s;
    for (;;) {
      std::unique_lock lock(mu_);
      wake_identity_.wait_until(lock, next, [&] {
        return stopped_ || !body_jobs_.empty() || !closing_.empty() || !revoked_.empty();
      });
      const auto now = Clock::now();
      auto ready = closing_.end();
      for (auto it = closing_.begin(); it != closing_.end(); ++it) {
        if (it->second.track.awaiting_quality) continue;
        if (ready == closing_.end() || it->second.track.seen < ready->second.track.seen) ready = it;
      }
      if (!revoked_.empty()) {
        auto revoked = std::move(revoked_);
        revoked_.clear();
        lock.unlock();
        for (const auto& [id, source] : revoked) gallery.Revoke(id, source);
      } else if (now >= next) {
        for (auto& [name, visits] : visits_)
          visits.erase(std::remove_if(visits.begin(), visits.end(), [&](const Visit& v) {
            return now - v.last >= visit_history_;
          }), visits.end());
        auto active = ActivePersons();
        const auto queued = body_jobs_.size(), peak = body_peak_;
        const auto dropped = body_dropped_, uncertain = identities_uncertain_;
        const auto coverage = coverage_;
        const auto stale = stale_replies_, expired = expired_jobs_, invalid = invalid_samples_;
        const auto rejected = submit_rejected_, covisible = covisible_revocations_, pts = pts_mismatches_;
        const auto reasons = decision_reasons_;
        lock.unlock();
        gallery.Expire(now, active);
        // Long-lived tracks can outlive many generations of neighbours. Retired
        // IDs never reappear. Keep the exclusion sets bounded by the gallery.
        lock.lock();
        for (auto& [name, camera] : cameras_) {
          for (auto& [key, track] : camera.tracks) {
            auto& ids = track.excluded_persons;
            for (auto it = ids.begin(); it != ids.end();)
              if (!gallery.Contains(*it)) it = ids.erase(it);
              else ++it;
          }
        }
        lock.unlock();
        std::fprintf(stderr, "[BOX_REID] identities=%zu templates=%zu matched=%llu new=%llu "
                  "uncertain=%llu pending=%llu corrected=%llu queued=%zu queue_peak=%zu dropped=%llu "
                  "evicted=%zu expired=%zu empty_reclaimed=%zu\n",
            gallery.Size(), gallery.TemplateCount(), identities_matched_, identities_created_,
            uncertain, identities_pending_, identities_corrected_, queued, peak, dropped,
            gallery.EvictedCount(), gallery.ExpiredCount(), gallery.EmptyReclaimedCount());
        for (const auto& [camera, counts] : coverage)
          std::fprintf(stderr, "[BOX_COVERAGE] camera=%s formal=%llu temporary=%llu missing=%llu\n",
              camera.c_str(), counts[0], counts[1], counts[2]);
        std::fprintf(stderr, "[BOX_ORDER] stale_replies=%llu expired_jobs=%llu invalid_samples=%llu "
                             "submit_rejected=%llu covisible_revocations=%llu pts_mismatches=%llu\n",
            stale, expired, invalid, rejected, covisible, pts);
        for (const auto& [reason, count] : reasons)
          std::fprintf(stderr, "[BOX_DECISIONS] reason=%s count=%llu\n", reason.data(), count);
        body_queue_time_.Report("body_queue");
        body_compute_.Report("body_sharpness");
        identity_compute_.Report("box_identity");
        next = now + 30s;
      } else if (ready != closing_.end()) {
        auto node = closing_.extract(ready);
        lock.unlock();
        Finalize(std::move(node.mapped()), gallery);
      } else if (!body_jobs_.empty()) {
        auto job = std::move(body_jobs_.front());
        body_jobs_.pop_front();
        lock.unlock();
        ScoreBody(job, gallery);
      } else if (stopped_) {
        return;
      }
    }
  }

  static bool Read(const GstStructure* s, const char* name, double& value) {
    return gst_structure_get_double(s, name, &value) && std::isfinite(value);
  }

  template<class T> static bool Bytes(const GstStructure* s, const char* name, T& out) {
    const auto* v = gst_structure_get_value(s, name);
    if (!v || !G_VALUE_HOLDS(v, G_TYPE_BYTES)) return false;
    auto* bytes = static_cast<GBytes*>(g_value_get_boxed(v));
    if (!bytes || g_bytes_get_size(bytes) != sizeof(out)) return false;
    std::memcpy(out.data(), g_bytes_get_data(bytes, nullptr), sizeof(out));
    return true;
  }

  Camera* Find(const GstStructure* s) {
    const char* name = gst_structure_get_string(s, "camera_id");
    if (!name) return nullptr;
    auto it = cameras_.find(name);
    return it != cameras_.end() && it->second.face ? &it->second : nullptr;
  }

  static Sample* FindFrame(Camera* c, const GstStructure* s) {
    guint64 frame, pts;
    guint w, h;
    if (!c || !gst_structure_get_uint64(s, "frame_id", &frame) ||
        !gst_structure_get_uint64(s, "pts_ns", &pts) ||
        !gst_structure_get_uint(s, "frame_width", &w) ||
        !gst_structure_get_uint(s, "frame_height", &h)) return nullptr;
    for (auto& f : c->history)
      if (f.frame.id == frame && f.frame.pts == pts &&
          f.frame.w == w && f.frame.h == h) return &f;
    return nullptr;
  }

  auto Priority(const Track& t, Time now) const -> std::tuple<int64_t, Time, bool, float> {
    const auto area = t.box.confidence * t.box.width * t.box.height;
    if (!adaptive_)
      return {t.samples.empty(), Time{} - t.last_attempt.time_since_epoch(), local_ && !t.person, area};
    const auto count = t.quality_samples.History().size();
    const int priority = t.person ? (t.Crossing() || t.appearance_changed ? 1 : 0) :
        count == 1 ? 4 : t.temporary || count >= 2 ? 2 : t.started ? 3 : 1;
    const auto since = t.last_attempt == Time{} ? t.first_seen : t.last_attempt;
    const auto wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count();
    return {priority * 1000 + wait_ms, Time{} - since.time_since_epoch(), false, area};
  }

  void Rejoin(const std::string& name, Camera& c, Track& t, const Body& sample) {
    const auto excluded = local_ ? Exclusions(name, t) : std::set<uint64_t>{};
    float best = -1, second = -1;
    auto found = c.tracks.end();
    for (auto it = c.tracks.begin(); it != c.tracks.end(); ++it) {
      const auto& old = it->second;
      if (old.face_duplicate || old.samples.empty() || old.frame.id >= t.first ||
          (local_ && (t.simultaneous.count(old.serial) || old.review_frame ||
                      excluded.count(old.person))) ||
          Clock::now() - old.seen >= reconnect_) continue;
      const float dx = (old.box.x + .5f * old.box.width) - (t.box.x + .5f * t.box.width);
      const float dy = (old.box.y + .5f * old.box.height) - (t.box.y + .5f * t.box.height);
      if (std::hypot(dx, dy) > 1.5f * std::max(t.box.height, old.box.height)) continue;
      float score = -1;
      for (const auto& b : old.samples)
        score = std::max(score, std::inner_product(b->vector.begin(), b->vector.end(),
                                                   sample.vector.begin(), 0.f));
      if (score > best) {
        second = best;
        best = score;
        found = it;
      } else {
        second = std::max(second, score);
      }
    }
    if (found == c.tracks.end() || best < reconnect_similarity_ ||
        best - second + 1e-6f < reconnect_margin_) return;
    auto& old = found->second;
    t.id = old.id;
    t.started = old.started;
    t.hits += old.hits;
    if (local_) {
      t.first_seen = old.first_seen;
      t.enrollment_since = old.enrollment_since;
      t.person = old.person;
      t.face_locked = old.face_locked;
      t.needs_actor_body = old.needs_actor_body;
      t.last_body_clean = old.last_body_clean;
      t.face_frame = std::max(t.face_frame, old.face_frame);
      t.switched_frame = old.switched_frame;
      t.temporary = old.temporary;
      t.decision = old.decision;
      t.awaiting_quality = old.awaiting_quality;
      t.appearance_changed = old.appearance_changed;
      t.review_frame = old.review_frame;
      t.timeout_checked = old.timeout_checked;
      t.age_checked = old.age_checked;
      t.confirmed_view = std::move(old.confirmed_view);
      t.quality_samples = std::move(old.quality_samples);
      t.best_body = std::move(old.best_body);
      t.excluded_persons.merge(old.excluded_persons);
      t.simultaneous.merge(old.simultaneous);
      const auto transfer = [&](Track& other) {
        if (other.simultaneous.erase(old.serial)) other.simultaneous.insert(t.serial);
      };
      for (auto& [key, other] : c.tracks) transfer(other);
      for (auto& [uuid, closed] : closing_) transfer(closed.track);
    }
    t.samples = std::move(old.samples);
    if (old.best && (!t.best || old.best->quality > t.best->quality ||
        (local_ && old.best->quality == t.best->quality && old.best->geometry >= t.best->geometry)))
      t.best = std::move(old.best);
    c.tracks.erase(found);
    ++joins_;
  }

  static void RememberFoot(Track& t, const Person& p, const Frame& frame) {
    const auto foot = Foot(p, frame.h);
    if (foot && t.foot && !t.misses && frame.ms > t.frame.ms) {
      const auto speed = std::hypot((*foot)[0] - (*t.foot)[0], (*foot)[1] - (*t.foot)[1]) *
                         1000. / (frame.ms - t.frame.ms);
      t.speed = t.speed ? *t.speed * .6 + speed * .4 : speed;
    } else {
      t.speed.reset();
    }
    t.foot = foot;
  }

  static void RememberPeer(Track& t, const std::string& id) {
    if (auto seen = std::find(t.covisible.begin(), t.covisible.end(), id); seen != t.covisible.end())
      t.covisible.erase(seen);
    else if (t.covisible.size() >= 64)
      t.covisible.pop_front();
    t.covisible.push_back(id);
  }

  void CountMisses(const std::string& name, Camera& c, const std::vector<Person>& people) {
    for (auto it = c.tracks.begin(); it != c.tracks.end();) {
      const bool present = std::any_of(people.begin(), people.end(), [&](const Person& p) {
        return p.track_id == it->first && p.width && p.height && std::isfinite(p.confidence);
      });
      if (present || ++it->second.misses < kPersonMissLimit) {
        ++it;
        continue;
      }
      End(name, c, it->second);
      it = c.tracks.erase(it);
    }
  }

  static bool BetterFace(const Face& a, const Face& b) {
    if (a.quality != b.quality) return a.quality > b.quality;
    const auto a_height = a.y2 - a.y1, b_height = b.y2 - b.y1;
    if (a_height != b_height) return a_height > b_height;
    return a.frame.ms < b.frame.ms;
  }

  static bool AdmitFace(const Track& t, const Face& a) {
    return a.quality >= kMinFaceQuality && (!t.last_face_capture_ms ||
        (a.frame.ms >= t.last_face_capture_ms + 400 && (t.next_face_index < 2 ||
         !t.best || BetterFace(a, *t.best))));
  }

  void QueueFace(const std::string& name, Camera& c, Track& t, const char* event,
                 std::shared_ptr<const Face> face, uint64_t index, bool face_only, bool jpeg = false) {
    Message message{name, c.session, t.frame};
    auto row = Row(t, event, false);
    row.face = std::move(face);
    row.face_index = index;
    row.face_only = face_only;
    row.best_jpeg = jpeg;
    message.rows.push_back(std::move(row));
    Queue(std::move(message));
  }

  void RecordFace(const std::string& name, Camera& c, Track& t,
                  std::shared_ptr<const Face> face, bool face_only) {
    // Person updates carry the latest visible observation. Face geometry has its own frame.
    t.last_face_capture_ms = face->frame.ms;
    if (!t.best || BetterFace(*face, *t.best)) {
      t.best = face;
      t.best_face_index.reset();
    }
    if (face_only) {
      t.frame = face->frame;
      t.seen = Clock::now();
      if (!t.first_capture_ms) t.first_capture_ms = face->frame.ms;
    }
    if (t.next_face_index >= 2) return;
    auto index = t.next_face_index++;
    if (t.best == face) t.best_face_index = index;
    if (face_only) {
      const auto* event = t.started ? "update" : "start";
      t.started = true;
      QueueFace(name, c, t, event, std::move(face), index, true);
    } else {
      t.face_uplink.emplace_back(index, std::move(face));
    }
  }

  static double FaceOverlap(const Face& a, const Face& b) {
    const auto w = std::max(0., std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const auto h = std::max(0., std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    return w * h / ((a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - w*h);
  }

  void FaceOnly(GstStructure* signal, Camera& c, const Sample& source,
                std::shared_ptr<Face> a, bool preview, bool ownership_only) {
    a->frame = source.frame;
    if (ownership_only) {
      gst_structure_set(signal, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      return;
    }
    if (a->quality < kMinFaceQuality) return;
    float best_iou = .4;
    FaceTrack* track = nullptr;
    for (auto& [id, t] : c.face_tracks) {
      if (Clock::now() - t.seen >= kFaceAbsence) continue;
      const auto iou = FaceOverlap(*a, *t.last_face_box);
      if (iou > best_iou) {
        best_iou = static_cast<float>(iou);
        track = &t;
      }
    }
    if (track && track->frame.ms > a->frame.ms) return;
    if (preview) {
      if (track) {
        track->seen = Clock::now();
        track->frame = a->frame;
        if (AdmitFace(*track, *a))
          gst_structure_set(signal, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      } else if (c.face_tracks.size() < kTrackLimit) {
        gst_structure_set(signal, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      }
      return;
    }
    if (!track) {
      if (c.face_tracks.size() >= kTrackLimit) return;
      FaceTrack fresh;
      const auto id = fresh.id;
      track = &c.face_tracks.emplace(id, std::move(fresh)).first->second;
    }
    track->seen = Clock::now();
    track->frame = a->frame;
    track->last_face_box = a;
    if (AdmitFace(*track, *a))
      RecordFace(gst_structure_get_string(signal, "camera_id"), c, *track, std::move(a), true);
  }

  void EndWire(const std::string& name, Camera& c, Track& t, bool face_only) {
    while (!t.face_uplink.empty()) {
      Message update{name, c.session, t.frame};
      update.rows.push_back(Row(t, "update"));
      Queue(std::move(update));
    }
    if (t.best && !t.best_face_index) {
      const auto index = t.next_face_index++;
      t.best_face_index = index;
      QueueFace(name, c, t, "update", t.best, index, face_only);
    }
    const bool jpeg = t.best && crop_enabled_;
    QueueFace(name, c, t, "end", jpeg ? t.best : nullptr,
              t.best_face_index.value_or(0), face_only, jpeg);
  }

  Observation Row(Track& t, const char* event, bool attach_body = true) {
    if (wire_) {
      Observation row{t.id, t.box, event, {}};
      row.first_capture_ms = t.first_capture_ms;
      row.last_capture_ms = t.frame.ms;
      row.foot = t.foot;
      row.speed = t.speed;
      row.covisible.assign(t.covisible.begin(), t.covisible.end());
      if (attach_body && !std::strcmp(event, "update")) {
        if (!t.body_uplink.empty()) {
          row.body = std::move(t.body_uplink.front());
          t.body_uplink.pop_front();
        }
        if (!t.face_uplink.empty()) {
          row.face_index = t.face_uplink.front().first;
          row.face = std::move(t.face_uplink.front().second);
          t.face_uplink.pop_front();
        }
      }
      return row;
    }
    auto body = !local_ && t.dirty ? t.samples.back() : nullptr;
    t.dirty = false;
    return {t.id, t.box, event, body};
  }

  void End(const std::string& name, Camera& c, Track& t) {
    if (!t.started) {
      if (local_ && c.body) FinishPeer(name, c.session, t);
      return;
    }
    if (wire_) {
      while (!t.body_uplink.empty()) {
        Message update{name, c.session, t.frame};
        update.rows.push_back(Row(t, "update"));
        Queue(std::move(update));
      }
      EndWire(name, c, t, false);
    } else {
      Message end{name, c.session, t.frame, c.face};
      end.rows.push_back(Row(t, "end"));
      Queue(std::move(end));
    }
    if (local_) {
      const bool defer = c.body && (t.awaiting_quality || !t.quality_samples.History().empty());
      if (t.person || !defer) FinishPeer(name, c.session, t);
      if (writer_ && t.best && (!gallery_policy_.actor_slots || t.face_locked)) SaveFace(name, c, t);
      if (defer) {
        const auto excluded = Exclusions(name, t);
        const auto id = t.id;
        const bool pending_peer = !t.person;
        closing_.emplace(id, ClosingTrack{std::move(t), name, c.session, excluded, pending_peer});
        wake_identity_.notify_one();
      }
      return;
    }
    if (!wire_ && t.best) {
      Message face{name, c.session, t.best->frame, true};
      face.face = std::move(t.best);
      face.track_id = t.id;
      face.object_id = Owned(g_uuid_string_random());
      Queue(std::move(face));
    }
  }

  void Expire(const std::string& name, Camera& c, Time now) {
    if (wire_) {
      for (auto it = c.face_tracks.begin(); it != c.face_tracks.end();) {
        if (now - it->second.seen < kFaceAbsence) {
          ++it;
        } else {
          if (it->second.started) EndWire(name, c, it->second, true);
          it = c.face_tracks.erase(it);
        }
      }
      return;
    }
    for (auto it = c.tracks.begin(); it != c.tracks.end();) {
      if (now - it->second.seen < reconnect_) {
        ++it;
        continue;
      }
      End(name, c, it->second);
      it = c.tracks.erase(it);
    }
  }

  void Close(const std::string& name, Camera& c) {
    for (auto& [id, t] : c.tracks) End(name, c, t);
    if (wire_) {
      for (auto& [id, t] : c.face_tracks)
        if (t.started) EndWire(name, c, t, true);
      if (c.occupancy_only) return;
      auto closing = c.frame;
      closing.ms = UnixMillis();
      Queue(Message{name, c.session, closing});
    } else {
      Queue(Message{name, c.session, c.frame, c.face});
    }
  }

  void Queue(Message m) {
    if (pending_.size() >= 256) {
      auto it = std::find_if(pending_.begin(), pending_.end(), [](const auto& item) {
        return !item.face && !item.rows.empty() &&
            std::all_of(item.rows.begin(), item.rows.end(), [](const auto& row) {
              return !row.face && !row.body && !std::strcmp(row.event, "update");
            });
      });
      ++drops_;
      if (it == pending_.end()) return;
      pending_.erase(it);
    }
    pending_.push_back(std::move(m));
    wake_.notify_one();
  }

  std::string EncodeRuntime(Time now) const {
    std::ostringstream out;
    out << "{\"schema_version\":1,\"session_id\":" << (stopped_ ? "null" : Quote(process_session_))
        << ",\"timestamp_ms\":" << UnixMillis()
        << ",\"pipeline_state\":\"" << (stopped_ ? "stopped" : "running") << "\",\"cameras\":[";
    bool comma = false;
    for (const auto& [name, camera] : cameras_) {
      if (comma) out << ',';
      comma = true;
      const bool active = now - camera.last_frame_at < kFaceAbsence;
      out << "{\"camera_id\":" << Quote(name)
          << ",\"session_id\":" << (active ? Quote(camera.session) : "null")
          << ",\"last_frame_ms\":" << camera.frame.ms;
      if (camera.occupancy_only)
        out << ",\"occupied\":" << (!active || !camera.occupied ? "null" :
                                       *camera.occupied ? "true" : "false");
      out << '}';
    }
    return out.str() + "]}";
  }

  void Publish() {
    Time next_runtime{};
    for (;;) {
      std::unique_lock lock(mu_);
      wake_.wait_for(lock, 250ms, [&] { return stopped_ || !pending_.empty(); });
      const auto now = Clock::now();
      if (!stopped_) {
        for (auto& [name, camera] : cameras_) {
          Expire(name, camera, now);
          if (wire_ && !camera.input_stale && now - camera.last_frame_at >= kFaceAbsence) {
            camera.input_stale = true;
            camera.occupied.reset();
            runtime_dirty_ = true;
          }
        }
      }
      if (wire_ && ((!stopped_ && (runtime_dirty_ || now >= next_runtime)) ||
                    (stopped_ && pending_.empty()))) {
        const auto state = EncodeRuntime(now);
        runtime_dirty_ = false;
        next_runtime = now + 1s;
        lock.unlock();
        if (bus_.IsAvailable()) bus_.Publish("aibox.pipeline.status", state);
        lock.lock();
      }
      if (pending_.empty()) {
        if (stopped_) return;
        continue;
      }
      auto m = std::move(pending_.front());
      pending_.pop_front();
      lock.unlock();
      if (wire_) {
        const auto packets = EncodeWire(m);
        unsigned sent = 0;
        for (const auto& packet : packets) {
          if (bus_.IsAvailable() && bus_.Publish("aibox.pipeline.tracks", packet)) ++sent;
        }
        lock.lock();
        tracks_sent_ += sent;
        drops_ += packets.empty() ? 1 : packets.size() - sent;
        continue;
      }
      const auto payload = Encode(m);
      const bool sent = !payload.empty() && payload.size() <= 126 * 1024 &&
          (m.face || Clock::now() - m.created < 2s) && bus_.IsAvailable() &&
          bus_.Publish(m.face ? "aibox.pipeline.best_face" : "aibox.pipeline.tracks", payload);
      lock.lock();
      if (!sent) ++drops_;
      else if (m.face) ++faces_sent_;
      else ++tracks_sent_;
    }
  }

  static float Setting(const char* key, float fallback) {
    const auto* text = g_getenv(key);
    if (!text || !*text) return fallback;
    char* end;
    double value = g_ascii_strtod(text, &end);
    return !*end && value >= 0 && value <= 1 ? value : fallback;
  }

  adapter::NatsAdapter& bus_;
  const std::set<std::string> faces_ = Cameras("AIBOX_FACE_CAMERAS");
  const std::set<std::string> bodies_allowed_ = Cameras("AIBOX_BODY_CAMERAS");
  const float margin_ = Setting("AIBOX_OSNET_MARGIN", .06f);
  const float reconnect_margin_ = Setting("AIBOX_OSNET_RECONNECT_MARGIN", .06f);
  const float track_consistency_ = Setting("AIBOX_OSNET_TRACK_CONSISTENCY", .80f);
  const float reconnect_similarity_ = Setting("AIBOX_OSNET_RECONNECT_SIMILARITY", .80f);
  const unsigned embedding_history_ = Limit("AIBOX_OSNET_EMBEDDING_HISTORY", 32, 128, 3);
  const unsigned pending_samples_ = Limit("AIBOX_OSNET_MAX_PENDING_EMBEDDINGS", 3, embedding_history_, 2);
  const unsigned correction_samples_ = Limit("AIBOX_OSNET_CORRECTION_SAMPLES", 3, embedding_history_, 2);
  const unsigned metadata_history_ = Limit("AIBOX_TRACK_METADATA_HISTORY", 30, 128);
  const unsigned confirm_observations_ = Limit("AIBOX_TRACK_CONFIRM_OBSERVATIONS", 5, 120);
  const unsigned min_body_width_ = Limit("AIBOX_OSNET_MIN_BODY_WIDTH", 24, 4096);
  const unsigned min_body_height_ = Limit("AIBOX_OSNET_MIN_BODY_HEIGHT", 60, 4096);
  const float min_body_confidence_ = Setting("AIBOX_OSNET_MIN_BODY_CONFIDENCE", .50f);
  const std::chrono::milliseconds pending_timeout_{Limit("AIBOX_OSNET_PENDING_TIMEOUT_MS", 5000, 60000)};
  const std::chrono::milliseconds camera_sample_{Limit("AIBOX_OSNET_CAMERA_SAMPLE_MS", 350, 60000)};
  const std::chrono::milliseconds pending_sample_{Limit("AIBOX_OSNET_PENDING_SAMPLE_MS", 600, 60000)};
  const std::chrono::milliseconds uncertain_sample_{Limit("AIBOX_OSNET_UNCERTAIN_SAMPLE_MS", 2000, 60000)};
  const std::chrono::milliseconds bound_sample_{Limit("AIBOX_OSNET_BOUND_SAMPLE_MS", 5000, 60000)};
  const std::chrono::milliseconds reconnect_{Limit("AIBOX_TRACK_RECONNECT_MS", 3000, 60000)};
  const std::chrono::milliseconds face_camera_{Limit("AIBOX_TRACK_FACE_CAMERA_MS", 200, 60000)};
  const std::chrono::milliseconds face_track_{Limit("AIBOX_TRACK_FACE_TRACK_MS", 300, 60000)};
  const std::chrono::seconds visit_history_{Limit("AIBOX_OSNET_VISIT_HISTORY_SECONDS", 120, 86400)};
  const reid::BodyIdentityPolicy gallery_policy_ = GalleryPolicy();
  reid::ActorGallery actors_;
  const float actor_score_ = Setting("AIBOX_ACTOR_SCORE", .40f);
  const float actor_margin_ = Setting("AIBOX_ACTOR_MARGIN", .10f);
  const bool local_ = LocalTrackSamplesEnabled();
  const bool wire_ = TrackWireEnabled();
  const bool crop_enabled_ = g_strcmp0(g_getenv("AIBOX_TRACK_FACE_CROP"), "1") == 0;
  const std::set<std::string> face_only_cameras_ = Cameras("AIBOX_TRACK_FACE_ONLY_CAMERAS");
  const std::set<std::string> occupancy_cameras_ = Cameras("AIBOX_TRACK_OCCUPANCY_CAMERAS");
  bool runtime_dirty_ = true;
  const std::string process_session_ = wire_ ? Owned(g_uuid_string_random()) : std::string{};
  const bool adaptive_ = AdaptiveBodySampling();
  const bool trace_boxes_ = g_strcmp0(g_getenv("AIBOX_TRACE_BOXES"), "1") == 0;
  const bool ground_review_ = Limit("AIBOX_OSNET_GROUND_REVIEW", 0, 1, 0) != 0;
  const float ground_appearance_floor_ = Setting("AIBOX_OSNET_GROUND_APPEARANCE_FLOOR", .88f);
  const std::map<std::string, reid::GroundCamera> ground_models_ =
      reid::ParseGroundCameras(g_getenv("AIBOX_GROUND_CAMERAS"));
  const reid::GroundPolicy ground_policy_{
      Limit("AIBOX_OSNET_GROUND_SYNC_MS", 160, 300, 40),
      Limit("AIBOX_OSNET_GROUND_RADIUS_CM", 65, 120, 20) / 100.,
      Setting("AIBOX_OSNET_GROUND_MIN_COSINE", .50f),
      Setting("AIBOX_OSNET_GROUND_SEED_COSINE", .70f)};
  const std::string box_run_ = local_ ? Owned(g_uuid_string_random()) : std::string{};
  static constexpr size_t kBodyQueue = 24;
  std::unique_ptr<media::TrackSampleWriter> writer_;
  std::mutex mu_;
  std::condition_variable wake_, wake_identity_;
  std::deque<BodyJob> body_jobs_;
  std::map<std::string, ClosingTrack> closing_;
  std::vector<std::pair<uint64_t, std::string>> revoked_;
  uint64_t next_temporary_ = 1;
  uint64_t next_serial_ = 1;
  std::map<std::string, std::deque<Visit>> visits_;
  std::thread identity_worker_;
  Timing observe_wait_, observe_hold_, body_queue_time_, body_compute_, identity_compute_;
  unsigned long long body_dropped_ = 0, identities_created_ = 0, identities_matched_ = 0,
                     identities_pending_ = 0, identities_uncertain_ = 0, identities_corrected_ = 0;
  size_t body_peak_ = 0;
  unsigned long long stale_replies_ = 0, expired_jobs_ = 0, invalid_samples_ = 0,
                     submit_rejected_ = 0, covisible_revocations_ = 0, pts_mismatches_ = 0;
  std::map<std::string, std::array<unsigned long long, 3>> coverage_;
  std::map<std::string_view, unsigned long long> decision_reasons_;
  std::map<std::string, Camera> cameras_;
  std::deque<Message> pending_;
  bool stopped_ = false;
  unsigned long long frames_ = 0, bodies_ = 0, joins_ = 0, rois_ = 0, candidates_ = 0,
                     tracks_sent_ = 0, faces_sent_ = 0, drops_ = 0;
  std::thread worker_;
};

std::shared_ptr<Manager> active;
}  // namespace

bool TracksEnabled() { return g_strcmp0(g_getenv("AIBOX_TRACKS_ENABLED"), "1") == 0; }
bool TrackWireEnabled() {
  return TracksEnabled() && g_strcmp0(g_getenv("AIBOX_TRACK_WIRE"), "1") == 0;
}
bool LocalTrackSamplesEnabled() {
  return TracksEnabled() && g_strcmp0(g_getenv("AIBOX_LOCAL_SAMPLE_OUTPUT"), "1") == 0;
}
bool AdaptiveBodySampling() {
  return TrackWireEnabled() || (LocalTrackSamplesEnabled() &&
      g_strcmp0(g_getenv("AIBOX_OSNET_ADAPTIVE_SAMPLING"), "1") == 0);
}

unsigned TrackerFps() {
  const char* value = g_getenv("AIBOX_TRACKER_FPS");
  return value && *value ? std::clamp(std::atoi(value), 6, TrackWireEnabled() ? 15 : 8) : 8;
}

unsigned TrackingInputFps(const std::string& camera_id) {
  if (!TrackWireEnabled()) return 0;
  return Cameras("AIBOX_TRACK_OCCUPANCY_CAMERAS").count(camera_id) ? 2 : TrackerFps();
}

TrackingRun::TrackingRun(adapter::NatsAdapter& bus, std::string media_dir) {
  if (!TracksEnabled()) return;
  std::atomic_store(&active, std::make_shared<Manager>(bus, std::move(media_dir)));
  running_ = true;
  std::fprintf(stderr, "[TRACKS] enabled fps=%u local_samples=%d\n", TrackerFps(),
               LocalTrackSamplesEnabled());
}

TrackingRun::~TrackingRun() { Stop(); }

void TrackingRun::Stop() {
  if (!running_) return;
  running_ = false;
  if (auto run = std::atomic_exchange(&active, std::shared_ptr<Manager>{})) run->Stop();
}

PpeFrameCallback TrackFrames() {
  if (!TracksEnabled()) return {};
  return [](const std::string& name, uint64_t id, GstClockTime pts, guint w, guint h,
            const auto& people, GstBuffer* buffer, uint64_t epoch) {
    auto run = std::atomic_load(&active);
    auto* timestamps = detection::CaptureTimestampTracker::GetProcessInstance();
    if (run && timestamps) {
      // Use the muxed buffer timestamp also seen by qtifaceinfer. The source
      // metadata PTS can belong to the pre-mux time domain.
      if (buffer) pts = GST_BUFFER_PTS(buffer);
      const auto capture = timestamps->LookupTime(name, id);
      run->Observe(name, {id, capture.unix_ms, w, h, pts, capture.monotonic_ms}, people, epoch, buffer);
    }
  };
}

bool AttachTrackSignals(GstElement* element) {
  if (!g_signal_lookup("person-roi", G_OBJECT_TYPE(element)) ||
      !g_signal_lookup("face-sample", G_OBJECT_TYPE(element))) return false;
  g_signal_connect(element, "person-roi",
      G_CALLBACK(+[](GstElement*, GstStructure* request, gpointer) {
        if (auto run = std::atomic_load(&active)) run->Roi(request);
      }), nullptr);
  if (LocalTrackSamplesEnabled() || TrackWireEnabled()) {
    if (!g_signal_lookup("face-candidate", G_OBJECT_TYPE(element))) return false;
    g_signal_connect(element, "face-candidate",
        G_CALLBACK(+[](GstElement*, GstStructure* request, gpointer) {
          if (auto run = std::atomic_load(&active)) run->Candidate(request, true);
        }), nullptr);
  }
  g_signal_connect(element, "face-sample",
      G_CALLBACK(+[](GstElement*, GstStructure* sample, gpointer) {
        if (auto run = std::atomic_load(&active)) run->Candidate(sample);
      }), nullptr);
  return true;
}

uint32_t SelectBody(const std::string& camera, uint64_t epoch, uint64_t frame,
                    GstClockTime pts, uint64_t* request_id) {
  auto run = std::atomic_load(&active);
  return run ? run->Select(camera, epoch, frame, pts, request_id) : 0;
}

void AcceptBody(const std::string& camera, uint64_t epoch, const adaface::Result& result,
                uint64_t request_id, std::shared_ptr<const media::SampleImage> image) {
  if (auto run = std::atomic_load(&active)) run->BodyResult(camera, epoch, result, request_id, std::move(image));
}

void CancelBody(const std::string& camera, uint64_t epoch, uint32_t local_id, uint64_t request_id) {
  if (auto run = std::atomic_load(&active)) run->Cancel(camera, epoch, local_id, request_id);
}

}  // namespace aibox::pipeline
