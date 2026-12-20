#pragma once
#include <cstdint>

namespace aibox::media {
// Called under the encoder's lock. Times are monotonic microseconds.
// Keep requests pending across the cooldown; an actual IDR satisfies all waiters.
class KeyframePolicy {
 public:
  enum class Reason { None, Join, Connected, Pli, Interval };
  void Observe(std::int64_t now) {
    last_idr_ = now;
    pending_ = Reason::None;
  }
  void Queue(Reason why) {
    if (pending_ == Reason::None || why == Reason::Connected) pending_ = why;
  }
  Reason Take(std::int64_t now, bool reading) {
    if (!reading) {
      pending_ = Reason::None;
      return Reason::None;
    }
    if (last_request_ && now - last_request_ < kCooldown) return Reason::None;
    if (pending_ == Reason::None && now - last_idr_ >= kTarget)
      pending_ = Reason::Interval;
    const auto why = pending_;
    if (why != Reason::None) last_request_ = now;
    pending_ = Reason::None;
    return why;
  }
 private:
  static constexpr std::int64_t kCooldown = 1000000;
  static constexpr std::int64_t kTarget = 1350000;
  std::int64_t last_idr_ = 0;
  std::int64_t last_request_ = 0;
  Reason pending_ = Reason::None;
};
}  // namespace aibox::media
