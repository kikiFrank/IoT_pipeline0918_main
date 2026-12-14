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
constexpr auto kReconnect = 3s;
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
  uint64_t body_request = 0;
  GstClockTime body_pts = GST_CLOCK_TIME_NONE;
  double body_overlap = 0;
  Person body_box{};
  reid::BodySamples quality_samples;
  std::shared_ptr<media::TrackSample> best_body;
  uint64_t person = 0;
  bool awaiting_quality = false;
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
      body_dropped_ += body_jobs_.size();
      body_jobs_.clear();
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
      if (c.history.size() > 24) c.history.pop_front();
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
      if (t.hits < 5 || (t.started && !update)) continue;
      if (!local_ && t.dirty && ++vectors > 8) {
        Queue(std::move(m));
        m = Message{name, c.session, frame, c.face};
        vectors = 1;
      }
      if (local_ && !t.started && !t.awaiting_quality && t.quality_samples.Support() >= 2) {
        // At 6 FPS the second sample may complete before hit five. Retry
        // identity only, without requiring another crop or QNN request.
        if (body_jobs_.size() < kBodyQueue) {
          body_jobs_.push_back({name, c.session, t.id, p.track_id, t.frame, t.box, {}, 0, {}});
          t.awaiting_quality = true;
          body_peak_ = std::max(body_peak_, body_jobs_.size());
          wake_identity_.notify_one();
        } else ++body_dropped_;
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
        release->person = 0;
      }
      // Publish a snapshot after resolving co-visibility. Never hold a borrowed
      // buffer across asynchronous inference or wait for a pending identity.
      if (buffer && !owners.empty() && gst_buffer_is_writable(buffer)) {
        gpointer state = nullptr;
        while (auto* meta = gst_buffer_iterate_meta_filtered(
                   buffer, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
          auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(meta);
          auto* tracking = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
          guint key = 0;
          if (!tracking || !gst_structure_get_uint(tracking, kPpeTrackIdField, &key)) continue;
          auto it = c.tracks.find(key);
          if (it == c.tracks.end() || it->second.frame.id != frame.id || !it->second.person) continue;
          gst_structure_set(tracking, kBoxPersonIdField, G_TYPE_UINT64,
                            static_cast<guint64>(it->second.person), nullptr);
        }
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
    if (stopped_ || !c.body || c.epoch != epoch || now - c.last_body < 350ms) return 0;
    Track* best = nullptr;
    for (auto& [id, t] : c.tracks) {
      if (t.frame.id != frame || t.box.width < 24 || t.box.height < 60 ||
          t.box.confidence < .5f || now - t.last_attempt < 600ms ||
          (!t.samples.empty() && (!local_ || t.person) && now - t.last_body < 5s)) continue;
      if (local_ && t.awaiting_quality) continue;
      if (!best || Priority(t) > Priority(*best)) best = &t;
    }
    if (!best) return 0;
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

  void BodyResult(const std::string& name, uint64_t epoch, const adaface::Result& r,
                  uint64_t request_id, std::shared_ptr<const media::SampleImage> image) {
    auto sample = std::make_shared<Body>();
    sample->vector = r.embedding;
    if (r.status || !Unit(sample->vector)) return;
    std::lock_guard lock(mu_);
    auto camera = cameras_.find(name);
    if (stopped_ || camera == cameras_.end() || camera->second.epoch != epoch) return;
    auto& c = camera->second;
    auto it = c.tracks.find(r.request.face_index);
    if (it == c.tracks.end()) return;
    auto& t = it->second;
    const auto now = Clock::now();
    if (!t.requested.ms || r.request.frame_id != t.requested.id ||
        now - t.last_attempt > 2s) return;
    if (local_ && (!request_id || request_id != t.body_request ||
                   r.request.pts_ns != t.body_pts || name != std::string_view(r.request.camera_id,
                         strnlen(r.request.camera_id, sizeof(r.request.camera_id))))) return;
    sample->frame = t.requested;
    t.requested = {};
    // Only join an unannounced fragment with a previously observed track
    // that was already missing when this fragment started. Never merge a
    // concurrent person, another camera, a prior epoch, or two published IDs.
    if (!t.started && t.samples.empty()) Rejoin(c, t, *sample);
    t.last_body = now;
    if (local_ && image && image->width && image->height && image->width <= 256 &&
        image->height <= 256 && image->rgb.size() == size_t{image->width} * image->height * 3) {
      if (!t.awaiting_quality && body_jobs_.size() < kBodyQueue) {
        body_jobs_.push_back({name, c.session, t.id, r.request.face_index, sample->frame,
                              t.body_box, sample->vector, t.body_overlap, std::move(image)});
        t.awaiting_quality = true;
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
    if (now - c->last_face < 200ms) return;
    Track* chosen = nullptr;
    const Person* p = nullptr;
    for (const auto& box : frame->people) {
      auto it = c->tracks.find(box.track_id);
      if (it == c->tracks.end() || box.confidence < .5f || !box.width || !box.height) continue;
      auto& t = it->second;
      if (t.first > frame->frame.id || now - t.last_face < 300ms) continue;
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
  static unsigned Limit(const char* key, unsigned fallback, unsigned upper) {
    const auto* text = g_getenv(key);
    if (!text || !*text) return fallback;
    char* end = nullptr;
    auto value = g_ascii_strtoull(text, &end, 10);
    return !*end && value && value <= upper ? static_cast<unsigned>(value) : fallback;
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
      if (&other != &t && other.first_seen <= t.seen && t.first_seen <= other.seen &&
          other.excluded_persons.size() < gallery_capacity_)
        other.excluded_persons.insert(t.person);
  }

  Track* FindBodyTrack(const BodyJob& job) {
    auto c = cameras_.find(job.camera);
    if (stopped_ || c == cameras_.end() || c->second.session != job.session) return nullptr;
    auto it = c->second.tracks.find(job.local_id);
    if (it == c->second.tracks.end() || it->second.id != job.track) return nullptr;
    return &it->second;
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
      if (&other != &t && other.person && other.first_seen <= t.seen && t.first_seen <= other.seen)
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

  void AssignBody(const BodyJob& job, reid::BodyIdentityManager& gallery,
                  std::shared_ptr<media::TrackSample> sample) {
    reid::IdentityObservation o;
    {
      std::lock_guard lock(mu_);
      auto* t = FindBodyTrack(job);
      if (!t) { ++body_dropped_; return; }
      t->awaiting_quality = false;
      if (Clock::now() - job.queued > 2s) { ++body_dropped_; return; }
      if (sample) {
        auto& best = t->best_body;
        if (!best || sample->body.body > best->body.body ||
            (sample->body.body == best->body.body && sample->frame < best->frame))
          best = sample;
        if (!t->quality_samples.Add({job.vector, sample->body.body, job.frame.id}, similarity_)) {
          ++identities_pending_;
          return;
        }
      }
      if (!t->started || t->quality_samples.Support() < 2) {
        ++identities_pending_;
        return;
      }
      o.track = job.camera + "/" + job.session + "/" + job.track;
      o.samples = t->quality_samples;
      o.assigned = t->person;
      o.active = ActivePersons();
      o.excluded = Exclusions(job.camera, *t);
    }
    const auto before = Clock::now();
    const auto decision = gallery.Decide(o, before);
    identity_compute_.Add(Clock::now() - before);
    if (!decision.id) { ++identities_pending_; return; }
    {
      std::lock_guard lock(mu_);
      auto* t = FindBodyTrack(job);
      if (!t || t->person != o.assigned || Clock::now() - job.queued > 2s ||
          Exclusions(job.camera, *t).count(decision.id)) {
        ++body_dropped_;
        return;
      }
      t->person = decision.id;
    }
    // This is the sole gallery mutator. No other job can read a partial commit.
    gallery.Commit(o, decision, Clock::now());
    if (o.assigned) return;
    if (decision.created) ++identities_created_;
    else ++identities_matched_;
    std::fprintf(stderr, "[BOX_ID] camera=%s session=%s track=%s box_run=%s id=P%06llu "
                         "action=%s frame=%llu support=%u score=%.4f margin=%.4f\n",
        job.camera.c_str(), job.session.c_str(), job.track.c_str(), box_run_.c_str(),
        static_cast<unsigned long long>(decision.id), decision.created ? "new" : "reuse",
        static_cast<unsigned long long>(job.frame.id), o.samples.Support(), decision.score, decision.margin);
  }

  void ProcessBodies() {
    reid::BodyIdentityPolicy policy;
    policy.similarity = similarity_;
    policy.margin = margin_;
    policy.new_person_ceiling = std::min(similarity_, Setting("AIBOX_OSNET_NEW_PERSON_CEILING", .70f));
    policy.capacity = gallery_capacity_;
    policy.ttl = std::chrono::seconds(Limit("AIBOX_OSNET_GALLERY_TTL_SECONDS", 120, 86400));
    reid::BodyIdentityManager gallery(policy);
    auto next = Clock::now() + 1s;
    for (;;) {
      std::unique_lock lock(mu_);
      wake_identity_.wait_until(lock, next, [&] { return stopped_ || !body_jobs_.empty(); });
      if (stopped_) return;
      const auto now = Clock::now();
      if (now >= next) {
        for (auto& [name, visits] : visits_)
          visits.erase(std::remove_if(visits.begin(), visits.end(), [&](const Visit& v) {
            return now - v.last >= policy.ttl;
          }), visits.end());
        auto active = ActivePersons();
        lock.unlock();
        gallery.Expire(now, active);
        next = now + 1s;
        continue;
      }
      auto job = std::move(body_jobs_.front());
      body_jobs_.pop_front();
      lock.unlock();
      ScoreBody(job, gallery);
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

  auto Priority(const Track& t) const -> std::tuple<bool, bool, Time, float> {
    return {t.samples.empty(), local_ && !t.person, Time{} - t.last_attempt.time_since_epoch(),
            t.box.confidence * t.box.width * t.box.height};
  }

  void Rejoin(Camera& c, Track& t, const Body& sample) {
    float best = -1, second = -1;
    auto found = c.tracks.end();
    for (auto it = c.tracks.begin(); it != c.tracks.end(); ++it) {
      const auto& old = it->second;
      if (old.samples.empty() || old.frame.id >= t.first ||
          Clock::now() - old.seen >= kReconnect) continue;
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
    if (found == c.tracks.end() || best < similarity_ || best - second < margin_) return;
    auto& old = found->second;
    t.id = old.id;
    t.started = old.started;
    t.hits += old.hits;
    if (local_) {
      t.first_seen = old.first_seen;
      t.person = old.person;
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
      if (writer_) {
        if (t.best) SaveFace(name, c, t);
        if (t.best_body) {
          t.best_body->person = t.person;
          writer_->TryEnqueue(std::move(*t.best_body));
        }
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
      if (now - it->second.seen < kReconnect) {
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
  const float similarity_ = Setting("AIBOX_OSNET_SIMILARITY", .8f);
  const float margin_ = Setting("AIBOX_OSNET_MARGIN", .06f);
  const unsigned gallery_capacity_ = Limit("AIBOX_OSNET_GALLERY_CAPACITY", 256, 4096);
  const bool local_ = LocalTrackSamplesEnabled();
  const std::string box_run_ = local_ ? Owned(g_uuid_string_random()) : std::string{};
  static constexpr size_t kBodyQueue = 24;
  std::unique_ptr<media::TrackSampleWriter> writer_;
  std::mutex mu_;
  std::condition_variable wake_, wake_identity_;
  std::deque<BodyJob> body_jobs_;
  std::map<std::string, std::deque<Visit>> visits_;
  std::thread identity_worker_;
  Timing observe_wait_, observe_hold_, body_queue_time_, body_compute_, identity_compute_;
  unsigned long long body_dropped_ = 0, identities_created_ = 0, identities_matched_ = 0,
                     identities_pending_ = 0;
  size_t body_peak_ = 0;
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

}  // namespace aibox::pipeline
