#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace aibox::media {

// Per client, after the leaky queue and the random-access gate. All times
// are nanoseconds. Keep ordinary encoder cadence but do not let a source
// clock jump push the downstream RTP sink seconds into the future.
class RtspSessionClock {
 public:
  using Time = std::uint64_t;
  static constexpr Time kUnset = std::numeric_limits<Time>::max();
  static constexpr Time kMaxLead = 100000000;
  static constexpr Time kMaxLag = 250000000;

  Time Map(Time source, Time running, bool recovered) {
    const Time floor = last_ == kUnset ? 0 : last_ + 1;
    const Time now = running == kUnset ? floor : running;
    Time next = std::max(floor, now);
    if (!recovered && previous_ != kUnset && source != kUnset && source > previous_) {
      const Time delta = source - previous_;
      if (delta < kUnset - last_) {
        const Time candidate = last_ + delta;
        if (candidate > now ? candidate - now <= kMaxLead : now - candidate <= kMaxLag) {
          next = candidate;
        } else {
          ++corrections_;
        }
      }
    } else if (!recovered) {
      ++corrections_;
    }
    previous_ = source;
    last_ = next;
    return next;
  }

  Time corrections() const { return corrections_; }

 private:
  Time previous_ = kUnset;
  Time last_ = kUnset;
  Time corrections_ = 0;
};
}  // namespace aibox::media
