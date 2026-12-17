#include "aibox/pipeline/TrackManager.hpp"

#include "aibox/adapter/NatsAdapter.hpp"
#include "aibox/detection/CaptureTimestampTracker.hpp"
#include "aibox/media/TrackSampleWriter.hpp"

#include <atomic>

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
};

struct Sample {
  Frame frame;
  guint selected = 0;
  std::vector<Person> people;
};

struct Face {
  Frame frame;
  double quality, score, x1, y1, x2, y2;
  double geometry = 0;
  Feature vector;
  std::array<guint8, kCropBytes> bgr;
};

struct Body {
  Feature vector;
  Frame frame;
};

struct Track {
  std::string id = Owned(g_uuid_string_random());
  Person box{};
  Frame frame{}, requested{};
  Time seen{}, first_seen{}, last_attempt{}, last_body{}, last_face{};
  Time previous_attempt{};
  uint64_t body_request = 0;
  GstClockTime body_pts = GST_CLOCK_TIME_NONE;
  double body_overlap = 0;
  Person body_box{};
  reid::BodySamples quality_samples;
  std::shared_ptr<media::TrackSample> best_body;
  uint64_t person = 0, temporary = 0;
  reid::IdentityDecision decision;
  unsigned awaiting_quality = 0;
  bool appearance_changed = false;
  bool timeout_checked = false;
  std::set<uint64_t> excluded_persons;
  uint64_t first = 0;
  unsigned hits = 0;
  bool started = false, dirty = false;
  std::deque<std::shared_ptr<const Body>> samples;
  std::shared_ptr<Face> best;
};

struct Camera {
  std::string session = Owned(g_uuid_string_random());
  uint64_t epoch = 0;
  Frame frame{};
  std::map<guint, Track> tracks;
  std::deque<Sample> history;
  Time last_report{}, last_body{}, last_face{};
  bool face = false, body = false;
};

struct ClosingTrack {
  Track track;
  std::string camera, session;
  std::set<uint64_t> excluded;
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
};

struct Visit {
  uint64_t person = 0;
  Time first{}, last{};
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

void Vector(std::ostream& out, const Feature& vector) {
  out << '[';
  for (size_t i = 0; i < vector.size(); ++i) out << (i ? "," : "") << vector[i];
  out << ']';
}

// JPEG encoding runs on the publisher, never on the streaming or QNN thread.
std::string Jpeg(const Face& face) {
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
  jpeg_set_quality(&jpeg, 92, TRUE);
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
  auto result = Owned(g_base64_encode(encoded, length));
  std::free(encoded);
  return result;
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
    if (LocalTrackSamplesEnabled()) {
      if (media_dir.empty()) {
        std::fprintf(stderr, "[TRACK_SAMPLE] local output suppressed: no media directory\n");
      } else {
        writer_ = std::make_unique<media::TrackSampleWriter>(std::move(media_dir));
      }
      identity_worker_ = std::thread(&Manager::ProcessBodies, this);
    }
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
                    frame.w != c.frame.w || frame.h != c.frame.h)) {
      Close(name, c);
      c = Camera{};
    }
    if (c.epoch && c.frame.id == frame.id) return;
    c.epoch = epoch;
    c.face = faces_.count(name);
    c.body = bodies_allowed_.count(name);
    c.frame = frame;
    ++frames_;
    const auto now = Clock::now();
    Expire(name, c, now);
    if (c.face || (local_ && c.body)) {
      c.history.push_back({frame, 0, people});
      if (c.history.size() > metadata_history_) c.history.pop_front();
    }
    Message m{name, c.session, frame, c.face};
    const bool update = now - c.last_report >= 330ms;
    size_t vectors = 0;
    for (const auto& p : people) {
      if (!p.track_id || !p.width || !p.height || !std::isfinite(p.confidence)) continue;
      if (c.tracks.size() >= kTrackLimit && !c.tracks.count(p.track_id)) continue;
      auto& t = c.tracks[p.track_id];
      if (t.hits && t.frame.id == frame.id) continue;
      if (!t.hits) {
        t.first = frame.id;
        t.first_seen = now;
      }
      t.box = p;
      t.frame = frame;
      t.seen = now;
      ++t.hits;
      if (t.hits < confirm_observations_) continue;
      const bool timed_out = now - t.first_seen >= pending_timeout_;
      const bool classify = !t.started || (timed_out &&
          (gallery_policy_.evidence_policy ? !t.timeout_checked :
                                           t.decision.status == reid::IdentityStatus::Pending));
      if (local_ && classify && !t.awaiting_quality && !t.quality_samples.History().empty() &&
          !t.person && body_jobs_.size() < kBodyQueue) {
        body_jobs_.push_back({name, c.session, t.id, p.track_id, t.frame, t.box, {}, 0, {}});
        ++t.awaiting_quality;
        body_peak_ = std::max(body_peak_, body_jobs_.size());
        wake_identity_.notify_one();
      }
      if (t.started && !update) continue;
      if (!local_ && t.dirty && ++vectors > 8) {
        Queue(std::move(m));
        m = Message{name, c.session, frame, c.face};
        vectors = 1;
      }
      m.rows.push_back(Row(t, t.started ? "update" : "start"));
      t.started = true;
    }
    if (local_ && c.body) {
      // A missing ByteTrack can return after a second fragment has already
      // borrowed its box identity. Preserve the older binding on co-visibility.
      std::map<uint64_t, Track*> owners;
      for (auto& [id, t] : c.tracks) {
        if (!t.person || t.frame.id != frame.id) continue;
        auto& owner = owners[t.person];
        if (!owner) { owner = &t; continue; }
        auto* release = &t;
        if (owner->first_seen > t.first_seen) std::swap(owner, release);
        release->excluded_persons.insert(release->person);
        revoked_.emplace_back(release->person, Source(name, c.session, release->id));
        ++covisible_revocations_;
        std::fprintf(stderr, "[BOX_REVOKE] camera=%s track=%s id=P%06llu frame=%llu reason=same_camera_conflict\n",
            name.c_str(), release->id.c_str(), static_cast<unsigned long long>(release->person),
            static_cast<unsigned long long>(frame.id));
        release->person = 0;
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
      for (const auto& [id, t] : c.tracks) {
        if (!t.started || t.frame.id != frame.id) continue;
        ++counts[t.person ? 0 : t.temporary ? 1 : 2];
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
    if (local_ && pts != GST_CLOCK_TIME_NONE && c.frame.pts != pts) {
      ++pts_mismatches_;
      return 0;
    }
    if (adaptive_ ? body_jobs_.size() >= kBodyQueue / 2 : now - c.last_body < camera_sample_) return 0;
    Track* best = nullptr;
    for (auto& [id, t] : c.tracks) {
      const auto interval = !t.samples.empty() && (!local_ || (t.person && !t.appearance_changed)) ? bound_sample_ :
          (t.temporary || (local_ && now - t.first_seen >= pending_timeout_)) ?
              uncertain_sample_ : pending_sample_;
      if (t.frame.id != frame || t.box.width < min_body_width_ || t.box.height < min_body_height_ ||
          t.box.confidence < min_body_confidence_ || now - t.last_attempt < interval) continue;
      if (local_ && (t.awaiting_quality || (adaptive_ && t.body_request && t.requested.ms &&
                                           now - t.last_attempt <= 2s))) continue;
      if (!best || Priority(t, now) > Priority(*best, now)) best = &t;
    }
    if (!best) return 0;
    best->previous_attempt = best->last_attempt;
    c.last_body = best->last_attempt = now;
    best->requested = best->frame;
    if (local_) {
      best->body_request = ++request_sequence;
      best->body_pts = pts;
      best->body_box = best->box;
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
    if (local_ && (!request_id || request_id != t.body_request ||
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
    if (!t.started && t.samples.empty()) Rejoin(c, t, *sample);
    t.last_body = now;
    if (local_ && image && image->width && image->height && image->width <= 256 &&
        image->height <= 256 && image->rgb.size() == size_t{image->width} * image->height * 3) {
      if (body_jobs_.size() < kBodyQueue) {
        body_jobs_.push_back({name, c.session, t.id, r.request.face_index, sample->frame,
                              t.body_box, sample->vector, t.body_overlap, std::move(image)});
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
    if (!frame || frame->selected) return;
    const auto now = Clock::now();
    if (now - c->last_face < face_camera_) return;
    Track* chosen = nullptr;
    const Person* p = nullptr;
    for (const auto& box : frame->people) {
      auto it = c->tracks.find(box.track_id);
      if (it == c->tracks.end() || box.confidence < .5f || !box.width || !box.height) continue;
      auto& t = it->second;
      if (t.first > frame->frame.id || now - t.last_face < face_track_) continue;
      if (!chosen || std::tie(t.last_face, t.first) < std::tie(chosen->last_face, chosen->first)) {
        chosen = &t;
        p = &box;
      }
    }
    if (!p) return;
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
    if (!gst_structure_get_uint(s, "track_id", &id) || !id) return;
    auto a = std::make_shared<Face>();
    const bool ownership_only = preview && !gst_structure_has_field(s, "quality");
    if ((!ownership_only && !Read(s, "quality", a->quality)) || !Read(s, "score", a->score) ||
        !Read(s, "x1", a->x1) || !Read(s, "y1", a->y1) ||
        !Read(s, "x2", a->x2) || !Read(s, "y2", a->y2) ||
        a->x1 < 0 || a->y1 < 0 || a->x2 <= a->x1 || a->y2 <= a->y1 ||
        (local_ && (!Read(s, "geometry", a->geometry) || a->geometry <= 0)) ||
        (!preview && (!Bytes(s, "aligned_bgr", a->bgr) || !Bytes(s, "embedding", a->vector) ||
                      !Unit(a->vector)))) return;
    std::lock_guard lock(mu_);
    if (stopped_) return;
    auto* c = Find(s);
    auto* f = FindFrame(c, s);
    guint64 epoch = 0;
    if (!f || f->selected != id || a->x2 > f->frame.w || a->y2 > f->frame.h ||
        !gst_structure_get_uint64(s, "track_epoch", &epoch) || c->epoch != epoch) return;
    auto it = c->tracks.find(id);
    if (it == c->tracks.end() || it->second.first > f->frame.id) return;
    // Reject ambiguous ownership before spending alignment and HTP work.
    const double x = (a->x1 + a->x2) / 2, y = (a->y1 + a->y2) / 2;
    bool owned = false;
    for (const auto& p : f->people) {
      if (x < p.x || x >= p.x + p.width || y < p.y || y >= p.y + p.height) continue;
      if (p.track_id != id) return;
      owned = true;
    }
    if (!owned) return;
    if (ownership_only) {
      gst_structure_set(s, "accepted", G_TYPE_BOOLEAN, TRUE, nullptr);
      return;
    }
    a->frame = f->frame;
    auto& best = it->second.best;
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

  void RecordVisit(const std::string& name, const Track& t) {
    auto& visits = visits_[name];
    visits.push_back({t.person, t.first_seen, t.seen});
    if (visits.size() > 512) visits.pop_front();
    // A long-lived neighbour may outlive the bounded visit log.
    for (auto& [id, other] : cameras_.at(name).tracks)
      if (&other != &t && other.first_seen <= t.seen && t.first_seen <= other.seen)
        other.excluded_persons.insert(t.person);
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
      // Reserve the identity through the short loss window. Rejoin transfers
      // the binding if the new fragment actually belongs to this track.
      if (&other != &t && other.person &&
          (gallery_policy_.evidence_policy ||
           (other.first_seen <= t.seen && t.first_seen <= other.seen)))
        result.insert(other.person);
    auto it = visits_.find(name);
    if (it != visits_.end())
      for (const auto& v : it->second)
        if (v.first <= t.seen && t.first_seen <= v.last) result.insert(v.person);
    return result;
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
    const bool timed_out = Clock::now() - t.first_seen >= pending_timeout_;
    return {source, std::move(samples), std::move(excluded), ActivePersons(), final,
            history_count >= pending_samples_ || timed_out, history_count, timed_out,
            std::chrono::duration_cast<std::chrono::milliseconds>(t.seen - t.first_seen)};
  }

  void ApplyDecision(Track& t, const reid::IdentityObservation& o, reid::IdentityDecision d,
                     reid::BodyIdentityManager& gallery, const std::string& camera,
                     const std::string& session) {
    if (d.id && !gallery.Bind(o, d, Clock::now()))
      d = {0, reid::IdentityStatus::Uncertain, d.score, d.margin, "gallery_admission"};
    ++decision_reasons_[d.reason];
    t.timeout_checked = o.settle;
    if (d.id) {
      t.person = d.id;
      t.temporary = 0;
      t.decision = d;
      const bool created = d.status == reid::IdentityStatus::New;
      if (created) ++identities_created_;
      else ++identities_matched_;
      std::fprintf(stderr, "[BOX_ID] camera=%s session=%s track=%s box_run=%s id=P%06llu "
                           "action=%s frame=%llu support=%zu score=%.4f margin=%.4f final=%d reason=%s\n",
          camera.c_str(), session.c_str(), t.id.c_str(), box_run_.c_str(),
          static_cast<unsigned long long>(d.id), created ? "new" : "reuse",
          static_cast<unsigned long long>(t.frame.id), o.samples.size(), d.score, d.margin, o.final, d.reason);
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

  void AssignBody(const BodyJob& job, reid::BodyIdentityManager& gallery,
                  std::shared_ptr<media::TrackSample> sample) {
    reid::IdentityObservation o;
    std::vector<reid::BodyTemplate> recent;
    uint64_t assigned = 0;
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
      if (sample) {
        if (!t->quality_samples.Add({job.vector, sample->body.body, job.frame.id,
                                    job.frame.ms, job.box.confidence}, embedding_history_,
                                    gallery_policy_.evidence_policy ? gallery_policy_.duplicate_similarity : 2.f)) {
          ++invalid_samples_;
          return;
        }
        auto& best = t->best_body;
        if (!best || sample->body.body > best->body.body ||
            (sample->body.body == best->body.body && sample->frame < best->frame))
          best = sample;
      }
      if (closing || !t->started) return;
      assigned = t->person;
      if (!assigned) o = ObservationFor(*t, source, Exclusions(job.camera, *t), false);
      if (assigned && sample)
        recent = t->quality_samples.Consensus(correction_samples_, track_consistency_);
    }

    const auto before = Clock::now();
    if (assigned) {
      if (recent.empty()) return;
      const auto contradicts = [&](const auto& item) {
        return item.quality >= gallery_policy_.learn_min_quality &&
            gallery.Score(assigned, item.feature) < gallery_policy_.LearnFloor();
      };
      const bool correction = recent.size() >= correction_samples_ &&
          std::all_of(recent.begin(), recent.end(), contradicts);
      if (!correction) {
        const bool changed = contradicts(recent.front()) ||
            (gallery_policy_.evidence_policy && recent.size() == 1);
        {
          std::lock_guard lock(mu_);
          auto* t = find();
          if (t && t->person == assigned) t->appearance_changed = changed;
        }
        if (!changed) {
          bool bound;
          {
            std::lock_guard lock(mu_);
            const auto* t = find();
            bound = t && !closing_.count(job.track) && t->person == assigned &&
                !Exclusions(job.camera, *t).count(assigned);
          }
          if (bound) gallery.Learn(assigned, source, recent.front(), Clock::now());
        }
        identity_compute_.Add(Clock::now() - before);
        return;
      }
      {
        std::lock_guard lock(mu_);
        auto* t = find();
        if (!t || closing_.count(job.track) || t->person != assigned) return;
        t->person = 0;
        t->appearance_changed = false;
        std::fprintf(stderr, "[BOX_REVOKE] camera=%s track=%s id=P%06llu frame=%llu reason=appearance_conflict\n",
            job.camera.c_str(), t->id.c_str(), static_cast<unsigned long long>(assigned),
            static_cast<unsigned long long>(t->frame.id));
        MakeUncertain(*t, {0, reid::IdentityStatus::Uncertain, -1, 0, "appearance_conflict"});
        const auto first_recent = recent.back().frame;
        t->quality_samples.DiscardBefore(first_recent);
        o = ObservationFor(*t, source, Exclusions(job.camera, *t), false);
        o.excluded.insert(assigned);
        if (t->best_body && t->best_body->frame < first_recent) t->best_body = sample;
        ++identities_corrected_;
      }
      gallery.Revoke(assigned, source);
      o.samples = std::move(recent);
      o.budget_spent = true;
    }

    auto decision = gallery.Decide(o, before);
    identity_compute_.Add(Clock::now() - before);
    std::lock_guard lock(mu_);
    auto* t = find();
    if (!t || closing_.count(job.track) || t->person) return;
    if (decision.id && Exclusions(job.camera, *t).count(decision.id))
      decision = {0, reid::IdentityStatus::Uncertain, decision.score, decision.margin, "same_camera_conflict"};
    o.active = ActivePersons();
    ApplyDecision(*t, o, decision, gallery, job.camera, job.session);
  }

  void Finalize(ClosingTrack closed, reid::BodyIdentityManager& gallery) {
    auto& t = closed.track;
    if (!t.person && !t.quality_samples.History().empty()) {
      reid::IdentityObservation o;
      {
        std::lock_guard lock(mu_);
        for (const auto& visit : visits_[closed.camera])
          if (visit.first <= t.seen && t.first_seen <= visit.last) closed.excluded.insert(visit.person);
        o = ObservationFor(t, Source(closed.camera, closed.session, t.id), std::move(closed.excluded), true);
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
      if (t.person) {
        auto& visits = visits_[closed.camera];
        visits.push_back({t.person, t.first_seen, t.seen});
        if (visits.size() > 512) visits.pop_front();
      }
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
    policy.capacity = Limit("AIBOX_OSNET_GALLERY_CAPACITY", 0, 1000000, 0);
    policy.ttl = std::chrono::seconds(Limit("AIBOX_OSNET_GALLERY_TTL_SECONDS", 0, 86400, 0));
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
    return policy;
  }

  void ProcessBodies() {
    reid::BodyIdentityManager gallery(gallery_policy_);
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
        std::fprintf(stderr, "[BOX_REID] identities=%zu templates=%zu matched=%llu new=%llu "
                  "uncertain=%llu pending=%llu corrected=%llu queued=%zu queue_peak=%zu dropped=%llu\n",
            gallery.Size(), gallery.TemplateCount(), identities_matched_, identities_created_,
            uncertain, identities_pending_, identities_corrected_, queued, peak, dropped);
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
    const int priority = t.person ? (t.appearance_changed ? 1 : 0) :
        t.temporary || count >= 2 ? 2 : count == 1 ? 4 : t.started ? 3 : 1;
    const auto since = t.last_attempt == Time{} ? t.first_seen : t.last_attempt;
    const auto wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count();
    return {priority * 1000 + wait_ms, Time{} - since.time_since_epoch(), false, area};
  }

  void Rejoin(Camera& c, Track& t, const Body& sample) {
    float best = -1, second = -1;
    auto found = c.tracks.end();
    for (auto it = c.tracks.begin(); it != c.tracks.end(); ++it) {
      const auto& old = it->second;
      if (old.samples.empty() || old.frame.id >= t.first ||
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
      t.person = old.person;
      t.temporary = old.temporary;
      t.decision = old.decision;
      t.awaiting_quality = old.awaiting_quality;
      t.appearance_changed = old.appearance_changed;
      t.timeout_checked = old.timeout_checked;
      t.quality_samples = std::move(old.quality_samples);
      t.best_body = std::move(old.best_body);
      t.excluded_persons = std::move(old.excluded_persons);
    }
    t.samples = std::move(old.samples);
    if (old.best && (!t.best || old.best->quality > t.best->quality ||
        (local_ && old.best->quality == t.best->quality && old.best->geometry >= t.best->geometry)))
      t.best = std::move(old.best);
    c.tracks.erase(found);
    ++joins_;
  }

  Observation Row(Track& t, const char* event) {
    auto body = !local_ && t.dirty ? t.samples.back() : nullptr;
    t.dirty = false;
    return {t.id, t.box, event, body};
  }

  void End(const std::string& name, Camera& c, Track& t) {
    if (!t.started) return;
    Message end{name, c.session, t.frame, c.face};
    end.rows.push_back(Row(t, "end"));
    Queue(std::move(end));
    if (local_) {
      if (t.person) RecordVisit(name, t);
      if (writer_ && t.best) SaveFace(name, c, t);
      if (c.body && (t.awaiting_quality || !t.quality_samples.History().empty())) {
        const auto excluded = Exclusions(name, t);
        const auto id = t.id;
        closing_.emplace(id, ClosingTrack{std::move(t), name, c.session, excluded});
        wake_identity_.notify_one();
      }
      return;
    }
    if (t.best) {
      Message face{name, c.session, t.best->frame, true};
      face.face = std::move(t.best);
      face.track_id = t.id;
      face.object_id = Owned(g_uuid_string_random());
      Queue(std::move(face));
    }
  }

  void Expire(const std::string& name, Camera& c, Time now) {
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
    Queue(Message{name, c.session, c.frame, c.face});
  }

  void Queue(Message m) {
    if (pending_.size() >= 256) {
      auto it = std::find_if(pending_.begin(), pending_.end(), [](const auto& item) {
        return !item.face && !item.rows.empty() && !std::strcmp(item.rows.front().event, "update");
      });
      ++drops_;
      if (it == pending_.end()) return;
      pending_.erase(it);
    }
    pending_.push_back(std::move(m));
    wake_.notify_one();
  }

  void Publish() {
    for (;;) {
      std::unique_lock lock(mu_);
      wake_.wait_for(lock, 250ms, [&] { return stopped_ || !pending_.empty(); });
      if (!stopped_)
        for (auto& [name, camera] : cameras_) Expire(name, camera, Clock::now());
      if (pending_.empty()) {
        if (stopped_) return;
        continue;
      }
      auto m = std::move(pending_.front());
      pending_.pop_front();
      lock.unlock();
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
  const bool local_ = LocalTrackSamplesEnabled();
  const bool adaptive_ = local_ && AdaptiveBodySampling();
  const std::string box_run_ = local_ ? Owned(g_uuid_string_random()) : std::string{};
  static constexpr size_t kBodyQueue = 24;
  std::unique_ptr<media::TrackSampleWriter> writer_;
  std::mutex mu_;
  std::condition_variable wake_, wake_identity_;
  std::deque<BodyJob> body_jobs_;
  std::map<std::string, ClosingTrack> closing_;
  std::vector<std::pair<uint64_t, std::string>> revoked_;
  uint64_t next_temporary_ = 1;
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
bool LocalTrackSamplesEnabled() {
  return TracksEnabled() && g_strcmp0(g_getenv("AIBOX_LOCAL_SAMPLE_OUTPUT"), "1") == 0;
}
bool AdaptiveBodySampling() {
  return LocalTrackSamplesEnabled() && g_strcmp0(g_getenv("AIBOX_OSNET_ADAPTIVE_SAMPLING"), "1") == 0;
}

unsigned TrackerFps() {
  const char* value = g_getenv("AIBOX_TRACKER_FPS");
  return value && *value ? std::clamp(std::atoi(value), 6, 8) : 8;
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
      run->Observe(name, {id, timestamps->Lookup(name, id), w, h, pts}, people, epoch, buffer);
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
  if (LocalTrackSamplesEnabled()) {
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
