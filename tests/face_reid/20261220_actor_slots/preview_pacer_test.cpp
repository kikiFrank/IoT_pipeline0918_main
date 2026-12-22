#include "aibox/media/PreviewPacer.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

int main() {
  aibox::media::PreviewPacer p;
  int64_t now = 5000000000;
  const auto start = now;
  auto last = p.Next(now);
  assert(last == 0);
  for (int i = 1; i < 4000; ++i) {
    const auto period = i < 2000 ? 155000 : 121000;
    const auto phase = i % 150;
    now += phase == 100 ? period * 7 : phase > 100 && phase <= 106 ? 0 : period;
    const auto next = p.Next(now);
    assert(next > last && next - last < 330000);
    assert(next >= now - start && next <= now - start + 1400000);
    last = next;
  }
  now += 5000000;
  assert(p.Next(now) == now - start);
  assert(p.Next(now) > now - start);
  aibox::media::PreviewPacer joined;
  assert(joined.Next(now) == 0);
}
