#include "aibox/media/RtspHealth.hpp"
#include "aibox/media/KeyframePolicy.hpp"
#include "aibox/media/RtspSessionClock.hpp"
#include <cstdlib>
using Policy = aibox::media::KeyframePolicy;
using R = Policy::Reason;
int main() {
  Policy p;
  p.Queue(R::Join);
  if (p.Take(1000000, true) != R::Join) return 1;
  p.Observe(1150000);
  p.Queue(R::Connected);
  p.Queue(R::Pli);
  if (p.Take(1999999, true) != R::None || p.Take(2000000, true) != R::Connected) return 2;
  p.Queue(R::Pli);
  p.Observe(2200000);
  if (p.Take(3549999, true) != R::None || p.Take(3550000, true) != R::Interval) return 3;
  p.Queue(R::Pli);
  if (p.Take(4550000, true) != R::Pli || p.Take(6000000, false) != R::None) return 4;
  // A spontaneous IDR satisfies requests queued during the cooldown.
  p.Queue(R::Pli);
  p.Observe(6100000);
  if (p.Take(6200000, true) != R::None) return 5;
  // Disconnect drops pending feedback, even if the reader returns immediately.
  p.Queue(R::Connected);
  if (p.Take(6300000, false) != R::None || p.Take(6400000, true) != R::None) return 6;
  if (p.Take(7449999, true) != R::None || p.Take(7450000, true) != R::Interval) return 7;
  // A late first IDR must not impose its wait on every subsequent packet.
  using Clock = aibox::media::RtspSessionClock;
  constexpr Clock::Time ms = 1000000;
  Clock slow, normal;
  if (slow.Map(1200 * ms, Clock::kUnset, true) != 0) return 8;
  if (normal.Map(0, 0, true) != 0) return 9;
  if (slow.Map(1300 * ms, 110 * ms, false) != 100 * ms) return 10;
  // A lost GOP and a resumed source must anchor to this session's time.
  if (slow.Map(2400 * ms, 300 * ms, true) != 300 * ms) return 11;
  if (slow.Map(2500 * ms, 405 * ms, false) != 400 * ms) return 12;
  if (normal.Map(100 * ms, 110 * ms, false) != 100 * ms) return 13;
  if (normal.corrections() != 0 || slow.corrections() != 0) return 14;
  // Regression, forward jump, overdue frame, repeated and missing times.
  if (slow.Map(2450 * ms, 500 * ms, false) != 500 * ms) return 15;
  if (slow.Map(62000 * ms, 600 * ms, false) != 600 * ms) return 16;
  if (slow.Map(62100 * ms, 990 * ms, false) != 990 * ms) return 17;
  if (slow.Map(62100 * ms, 990 * ms, false) != 990 * ms + 1) return 18;
  if (slow.Map(Clock::kUnset, 1100 * ms, false) != 1100 * ms) return 19;
  if (slow.corrections() != 5) return 20;
  // Simulate a 12-camera loop while one client experiences periodic stalls.
  Clock viewers[12];
  for (int i = 0; i < 7200; ++i) {
    const Clock::Time now = i * 100 * ms;
    for (int j = 0; j < 12; ++j) {
      const bool restart = j == 7 && i % 97 == 0;
      const auto source = now + (j == 7 ? (i / 97) * 1100 * ms : 0);
      if (viewers[j].Map(source, now, !i || restart) != now) return 21;
    }
  }
  using Health = aibox::media::SessionHealth;
  using Action = Health::Action;
  aibox::media::AccessUnitHistory seq;
  auto start = seq.Observe(0, 100 * ms, true, false);
  if (!start.need_idr || start.missing) return 22;
  auto jump = seq.Observe(1, 30 * ms, false, false);
  if (!jump.clock_jump || jump.missing || jump.need_idr) return 23;
  auto gap = seq.Observe(4, 330 * ms, false, false);
  if (!gap.need_idr || gap.missing != 2 || gap.clock_jump) return 24;
  if (!seq.Observe(5, 430 * ms, false, true).need_idr) return 25;
  auto forward = seq.Observe(6, 5430 * ms, false, false);
  if (!forward.clock_jump || forward.need_idr) return 26;
  Health stalled, other;
  for (int n = 0; n < 10; ++n) {
    if (stalled.Update(1, 0, true) != Action::None ||
        other.Update(10, 10, true) != Action::None) return 27;
  }
  if (stalled.Update(9, 1, true) != Action::None ||
      stalled.Update(9, 1, true) != Action::Resync ||
      stalled.Update(9, 8, false) != Action::None || stalled.bad) return 28;
  for (auto a : {Action::None, Action::Resync, Action::None, Action::Disconnect})
    if (stalled.Update(9, 0, true) != a) return 29;
  if (other.bad || stalled.bad) return 30;
  return EXIT_SUCCESS;
}
