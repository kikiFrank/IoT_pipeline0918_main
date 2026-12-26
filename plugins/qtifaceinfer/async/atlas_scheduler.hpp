#pragma once

#include "face_async_types.hpp"

#include <algorithm>
#include <cmath>

namespace face_async {

// One record per input ROI, in input order. "Hit" measures geometric
// association to a detector result, not correctness of the privacy mask.
struct AtlasUpdate {
  std::uint32_t track_id;
  std::uint64_t key;       // Unique within this scheduler, including anonymous ROIs.
  int state;               // 1 examined but missed, 2 hit
  std::int64_t gap_us;     // Interval between actual attempts. 0 on first.
  std::int64_t age_us;     // Time since last hit or -1 if none.
  unsigned misses;         // Consecutive misses.
};

// Optional worker-side history for audit and explicit full-frame refresh.
// Every admitted ROI is processed. No tracking key can defer a candidate.
class AtlasScheduler {
  using Time = std::int64_t;
  struct Track {
    std::uint64_t key;
    PersonBox box;
    Time seen;
    Time attempt = -1, hit = -1;
    unsigned misses = 0;
    bool matched = false;
  };

 public:
  // Returns true on a new stream so the caller can reset refresh history too.
  bool begin(const TaskRecord& task) {
    const auto now = task.sample_mono_us;
    bool reset = false;
    if (camera_ != task.camera_id || caps_ != task.caps_gen ||
        stream_ != task.stream_gen || now < now_ ||
        width_ != task.width || height_ != task.height ||
        active_.lock() != task.active) {
      tracks_.clear();
      reset = true;
    }
    camera_ = task.camera_id;
    caps_ = task.caps_gen;
    stream_ = task.stream_gen;
    active_ = task.active;
    width_ = task.width;
    height_ = task.height;
    now_ = now;
    slots_.clear();
    if (!task.current()) return reset;
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
        [now](const Track& t) { return now - t.seen > 750000; }), tracks_.end());
    for (auto& t : tracks_) t.matched = false;

    const auto& people = task.people;
    const auto n = people.size();
    // Reserve known IDs first. Anonymous boxes must never steal a track
    // from a public ID later in the same frame. Never use ROI list position.
    slots_.resize(n);
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t i = 0; i < n; ++i) {
        const auto& p = people[i];
        if ((p.track_id == 0) != (pass == 1)) continue;
        const auto index = associate(p);
        auto& t = tracks_[index];
        t.matched = true;
        t.seen = now;
        t.box = p;
        slots_[i] = index;
      }
    }

    return reset;
  }

  std::vector<AtlasUpdate> complete(const std::vector<FaceBox>& faces, bool high = false) {
    std::vector<AtlasUpdate> updates;
    updates.reserve(slots_.size());
    std::vector<bool> hits(slots_.size(), false);
    for (const auto& f : faces) {
      if (!(f.x2 > f.x1 && f.y2 > f.y1)) continue;
      const double x = (double(f.x1) + f.x2) / 2;
      const double y = (double(f.y1) + f.y2) / 2;
      std::size_t best = slots_.size();
      double cost = 10;
      for (std::size_t i = 0; i < slots_.size(); ++i) {
        const auto& p = tracks_[slots_[i]].box;
        if (!p.w || !p.h) continue;
        const double u = (x - p.x) / p.w, v = (y - p.y) / p.h;
        if (u < -.125 || u >= 1.125 || v < (high ? -1./3 : -.125) || v >= 1) continue;
        const double d = std::abs(u - .5) + std::abs(v - .18);
        if (d < cost) { best = i; cost = d; }
      }
      if (best != slots_.size()) hits[best] = true;
    }
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      auto& t = tracks_[slots_[i]];
      const Time gap = t.attempt >= 0 ? now_ - t.attempt : 0;
      t.attempt = now_;
      if (hits[i]) {
        t.hit = now_;
        t.misses = 0;
      } else {
        ++t.misses;
      }
      updates.push_back({t.box.track_id, t.key, hits[i] ? 2 : 1,
                         gap, t.hit < 0 ? -1 : now_ - t.hit, t.misses});
    }
    slots_.clear();
    return updates;
  }

 private:
  static double iou(const PersonBox& a, const PersonBox& b) {
    const double w = std::min(double(a.x) + a.w, double(b.x) + b.w) - std::max(a.x, b.x);
    const double h = std::min(double(a.y) + a.h, double(b.y) + b.h) - std::max(a.y, b.y);
    if (w <= 0 || h <= 0) return 0;
    return w*h / (double(a.w)*a.h + double(b.w)*b.h - w*h);
  }

  std::size_t associate(const PersonBox& p) {
    std::size_t index = tracks_.size();
    double best = 0;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      const auto& t = tracks_[i];
      if (t.matched || t.box.track_id != p.track_id) continue;
      const double overlap = iou(t.box, p);
      // Nonzero ID can move quickly. A jump to a disjoint location is
      // handled as a new sighting. Anonymous keys are local to this history.
      if (overlap >= (p.track_id ? .05 : .45) && overlap > best) {
        index = i;
        best = overlap;
      }
    }
    if (index == tracks_.size()) tracks_.push_back({++key_, p, now_});
    return index;
  }

  std::vector<Track> tracks_;
  std::vector<std::size_t> slots_;
  std::string camera_;
  std::weak_ptr<const std::atomic<bool>> active_;
  Time now_ = 0;
  std::uint64_t caps_ = 0, stream_ = 0, key_ = 0;
  std::uint32_t width_ = 0, height_ = 0;
};

}  // namespace face_async
