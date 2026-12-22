#pragma once

#include <algorithm>
#include <cstdint>

namespace aibox::media {

// Per viewer, for live encoded streams without picture reordering. The
// producer records arrival before queueing, so the rate estimator never
// measures its own downstream waits. All times are in microseconds.
class PreviewPacer {
 public:
  int64_t Next(int64_t arrival) {
    if (first_ < 0) {
      first_ = previous_ = arrival;
      return 0;
    }
    const auto gap = std::max<int64_t>(0, arrival - previous_);
    previous_ = arrival;
    const int64_t elapsed = arrival - first_;
    // Track sustained rate changes slowly. Build the reserve gradually
    // instead of delaying the join keyframe. No catch-up bursts after a gap.
    if (gap < 1500000)
      interval_ += (gap - interval_) / 28;
    interval_ = std::clamp<int64_t>(interval_, 16000, 250000);
    const int64_t error = elapsed + 800000 - due_ - interval_;
    const int64_t step = interval_ + std::clamp(error / 12, -interval_ / 4, interval_ / 4);
    due_ = std::max(due_ + 1, std::clamp(due_ + step, elapsed, elapsed + 1400000));
    return due_;
  }

 private:
  int64_t first_ = -1, previous_ = 0, due_ = 0, interval_ = 140000;
};

}  // namespace aibox::media
