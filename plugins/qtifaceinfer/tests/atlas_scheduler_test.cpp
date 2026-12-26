#include "../async/atlas_scheduler.hpp"

#include <cassert>
#include <cstdio>

namespace {
using namespace face_async;
TaskRecord frame(unsigned n) {
  TaskRecord t;
  t.camera_id = "cam";
  t.width = 1920;
  t.height = 1080;
  t.sample_mono_us = 1000000;
  for (unsigned i = 0; i < n; ++i) t.people.push_back({i * 125, 100, 90, 200, i + 1});
  return t;
}

FaceBox face(const PersonBox& p) {
  FaceBox f;
  f.x1 = float(p.x + 30);
  f.x2 = f.x1 + 30;
  f.y1 = float(p.y + 10);
  f.y2 = f.y1 + 30;
  return f;
}

void lifetime() {
  AtlasScheduler s;
  auto t = frame(8);
  t.active = std::make_shared<std::atomic<bool>>(true);
  auto first = [&]() {
    assert(s.begin(t));
    auto r = s.complete({face(t.people[0])});
    assert(r.size() == t.people.size());
    assert(r.front().state == 2 && r.front().age_us == 0);
    assert(r.back().state == 1 && r.back().misses == 1);
    for (auto a : r) assert(a.gap_us == 0 && a.misses <= 1);
    return r.front().key;
  };
  const auto id = first();
  t.sample_mono_us += 100000;
  assert(!s.begin(t));
  auto next = s.complete({});
  assert(next[0].key == id && next[0].age_us == 100000);
  assert(next.back().gap_us == 100000 && next.back().misses == 2);
  t.stream_gen++;
  auto a = first();
  ++t.caps_gen;
  t.sample_mono_us += 50000;
  assert(first() != a);
  t.sample_mono_us += 800000;
  assert(!s.begin(t));
  assert(s.complete({}).front().gap_us == 0);
  t.sample_mono_us -= 100;
  first();
  t.active = std::make_shared<std::atomic<bool>>(true);
  t.sample_mono_us += 50000;
  first();
  t.camera_id = "other";
  t.sample_mono_us += 50000;
  first();
  t.people.clear();
  s.begin(t);
  assert(s.complete({}).empty());
}
}  // namespace

int main() {
  lifetime();
  std::puts("atlas scheduler: PASS");
}
