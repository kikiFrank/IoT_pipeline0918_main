#include "aibox/media/KeyframePolicy.hpp"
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
  return EXIT_SUCCESS;
}
