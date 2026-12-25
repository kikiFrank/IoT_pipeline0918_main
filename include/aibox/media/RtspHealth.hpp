#pragma once

#include <cstdint>

namespace aibox::media {

// One producer serial per access unit, assigned immediately before appsrc.
// A PTS gap alone is normal with latest-frame sampling. A hole in this
// serial proves that an encoded AU disappeared in this client's queue.
struct AccessUnitHistory {
  using U64 = std::uint64_t;
  static constexpr U64 unknown = ~U64{0};
  U64 next = 0;
  U64 previous = unknown;
  struct Result { U64 missing; bool clock_jump; bool need_idr; };

  Result Observe(U64 serial, U64 stamp, bool discontinuity, bool corrupt) {
    const U64 missing = serial > next ? serial - next : 0;
    const bool jump = previous != unknown &&
        (stamp == unknown || stamp <= previous || stamp - previous > 1000000000ULL);
    previous = stamp;
    next = serial + 1;
    // An upstream discontinuity might be a loss before our observation
    // point. Keep the decoder safe, but do not count it as a proven drop.
    return {missing, jump, missing || discontinuity || corrupt};
  }
};

// Evaluated by the control timer, never by the inference or RTP streaming
// threads. Low source FPS, a single burst or an idle camera cannot evict a
// client. Require repeated poor delivery while its own input advances.
struct SessionHealth {
  enum class Action { None, Resync, Disconnect };
  unsigned bad = 0;
  Action Update(double input_fps, double output_fps, bool loss_or_stall) {
    if (input_fps < 4 || output_fps * 3 >= input_fps || !loss_or_stall) {
      bad = 0;
      return Action::None;
    }
    if (++bad == 2) return Action::Resync;
    if (bad >= 4) {
      bad = 0;
      return Action::Disconnect;
    }
    return Action::None;
  }
};
}  // namespace aibox::media
