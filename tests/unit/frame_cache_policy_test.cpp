// Standalone unit test for FrameSnapshotCache. No GStreamer/QNN dependency.
#include "aibox/media/FrameSnapshotCache.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::cerr << "FAIL line " << __LINE__ << ": " << #cond << std::endl;  \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

aibox::media::CachedFrame MakeFrame(const std::string& camera_id,
                                    const std::string& frame_id,
                                    int64_t timestamp_ms,
                                    std::size_t bytes = 100) {
  aibox::media::CachedFrame frame;
  frame.camera_id = camera_id;
  frame.frame_id = frame_id;
  frame.timestamp_ms = timestamp_ms;
  frame.width = 10;
  frame.height = 10;
  frame.packed_nv12.assign(bytes, 0x42);
  return frame;
}

aibox::media::FrameCacheConfig BaseConfig() {
  aibox::media::FrameCacheConfig cfg;
  cfg.max_total_bytes = 1u * 1024u * 1024u;
  return cfg;
}

void ZeroIntervalStoresEveryFrame() {
  auto cfg = BaseConfig();
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.Put(MakeFrame("cam", "f0", base)));
  CHECK(cache.Put(MakeFrame("cam", "f1", base + 50)));
  CHECK(cache.Put(MakeFrame("cam", "f2", base + 100)));
  CHECK(cache.Frames() == 3);
  CHECK(cache.Dropped() == 0);
}

void SamplingSkipsWithinInterval() {
  auto cfg = BaseConfig();
  cfg.min_interval_ms = 150;
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.Put(MakeFrame("cam", "f0", base)));
  CHECK(cache.Frames() == 1);

  // 100 ms after the stored frame: sampled out, not a capacity drop.
  CHECK(!cache.Put(MakeFrame("cam", "f1", base + 100)));
  CHECK(cache.Frames() == 1);
  CHECK(cache.Dropped() == 0);

  // 200 ms after the last stored frame: stored again.
  CHECK(cache.Put(MakeFrame("cam", "f2", base + 200)));
  CHECK(cache.Frames() == 2);
  CHECK(cache.Dropped() == 0);
}

void ShouldAcceptMatchesPutSampling() {
  auto cfg = BaseConfig();
  cfg.min_interval_ms = 150;
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.ShouldAccept("cam", "f0", base));
  CHECK(cache.Put(MakeFrame("cam", "f0", base)));
  CHECK(!cache.ShouldAccept("cam", "f1", base + 100));
  CHECK(cache.ShouldAccept("cam", "f0", base + 100));
  CHECK(cache.ShouldAccept("cam", "f1", base + 200));
  CHECK(cache.ShouldAccept("cam", "z", 0));
}

void ZeroTimestampFramesBypassSampling() {
  auto cfg = BaseConfig();
  cfg.min_interval_ms = 150;
  aibox::media::FrameSnapshotCache cache(cfg);

  // A frame with an unknown timestamp is stored (sampling guard needs > 0).
  CHECK(cache.Put(MakeFrame("cam", "z0", 0)));
  CHECK(cache.Put(MakeFrame("cam", "z1", 0)));
  CHECK(cache.Frames() == 2);

  // The last stored timestamp is 0, so the next positive timestamp is stored.
  CHECK(cache.Put(MakeFrame("cam", "f2", NowMs())));
  CHECK(cache.Frames() == 3);
  CHECK(cache.Dropped() == 0);
}

void SameFrameIdReplacementBypassesSampling() {
  auto cfg = BaseConfig();
  cfg.min_interval_ms = 150;
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.Put(MakeFrame("cam", "f0", base)));
  // Same frame_id inside the interval replaces in place.
  CHECK(cache.Put(MakeFrame("cam", "f0", base + 50)));
  CHECK(cache.Frames() == 1);
  CHECK(cache.Dropped() == 0);
}

void FindExactAndNearest() {
  auto cfg = BaseConfig();
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.Put(MakeFrame("cam", "f0", base)));
  CHECK(cache.Put(MakeFrame("cam", "f1", base + 100)));
  CHECK(cache.Put(MakeFrame("cam", "f2", base + 200)));

  aibox::media::CachedFrame out;
  CHECK(cache.Find("cam", "f1", 0, 500, out));
  CHECK(out.frame_id == "f1");

  // No exact id: nearest timestamp within max_delta.
  CHECK(cache.Find("cam", "missing", base + 160, 500, out));
  CHECK(out.frame_id == "f2");

  // Outside max_delta: no frame.
  CHECK(!cache.Find("cam", "missing", base + 1000, 500, out));
}

void CapacityDropIsCounted() {
  auto cfg = BaseConfig();
  cfg.max_total_bytes = 250;
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();

  CHECK(cache.Put(MakeFrame("cam", "f0", base, 100)));
  CHECK(cache.Put(MakeFrame("cam", "f1", base + 50, 100)));
  CHECK(cache.Put(MakeFrame("cam", "f2", base + 100, 100)));
  CHECK(cache.Frames() == 2);
  CHECK(cache.Dropped() == 1);
}

void ReplacementRespectsGlobalBudget() {
  auto cfg = BaseConfig();
  cfg.max_total_bytes = 250;
  aibox::media::FrameSnapshotCache cache(cfg);
  const int64_t base = NowMs();
  CHECK(cache.Put(MakeFrame("cam-a", "old", base, 100)));
  CHECK(cache.Put(MakeFrame("cam-b", "same", base + 10, 100)));
  CHECK(cache.Put(MakeFrame("cam-b", "same", base + 10, 200)));
  CHECK(cache.Bytes() == 200);
  CHECK(cache.Frames() == 1);
  aibox::media::CachedFrame out;
  CHECK(cache.Find("cam-b", "same", 0, 500, out));
  CHECK(out.packed_nv12.size() == 200);
}

void SharedLeaseSurvivesReplacementAndClear() {
  auto cfg = BaseConfig();
  aibox::media::FrameSnapshotCache cache(cfg);
  const auto now = NowMs();
  auto original = MakeFrame("cam", "a", now);
  auto* address = original.packed_nv12.data();
  CHECK(cache.Put(std::move(original)));
  auto exact = cache.FindShared("cam", "a", 0, 0);
  if (!cache.SharedEnabled()) {
    CHECK(!exact);
    cache.Clear();
    CHECK(cache.TakeReusablePixels(100).empty());
    return;
  }
  CHECK(exact);
  if (!exact) return;
  CHECK(exact->packed_nv12.data() == address);
  CHECK(cache.FindShared("cam", "other", now + 20, 50) == exact);
  CHECK(!cache.FindShared("cam", "other", now + 55, 50));
  auto different = MakeFrame("cam", "a", now + 20, 200);
  different.packed_nv12.front() = 0x99;
  CHECK(cache.Put(std::move(different)));
  CHECK(cache.Bytes() == 200);
  CHECK(cache.TakeReusablePixels(100).empty());
  CHECK(exact->packed_nv12.front() == 0x42);
  cache.Clear();
  CHECK(cache.Frames() == 0 && cache.Bytes() == 0);
  CHECK(cache.TakeReusablePixels(200).size() == 200);
  CHECK(cache.TakeReusablePixels(100).empty());
  exact.reset();
  auto returned = cache.TakeReusablePixels(100);
  CHECK(returned.size() == 100 && returned.data() == address);
}

void DeferredRenderBudgetAndLifetime() {
  auto cfg = BaseConfig();
  cfg.max_total_bytes = 250;
  aibox::media::FrameSnapshotCache cache(cfg);
  int calls = 0;
  const auto now = NowMs();
  auto render = MakeFrame("cam", "render", now, 0);
  render.render_bytes = 180;
  render.read_render = [&](std::vector<uint8_t>& pixels) {
    ++calls;
    pixels.assign(150, 75);
    return true;
  };
  cfg.max_frames_per_camera = 17;
  aibox::media::FrameSnapshotCache unsupported(cfg);
  CHECK(!unsupported.RenderRefEnabled());
  CHECK(!unsupported.Put(render));
  if (!cache.RenderRefEnabled()) {
    CHECK(!cache.Put(render));
    return;
  }
  CHECK(cache.Put(std::move(render)));
  CHECK(cache.Bytes() == 180 && calls == 0);
  auto lease = cache.FindShared("cam", "missing", now + 1, 10);
  CHECK(lease && lease->read_render && calls == 0);
  aibox::media::CachedFrame value;
  CHECK(cache.Find("cam", "render", 0, 0, value));
  CHECK(calls == 1 && value.packed_nv12.size() == 150 && !value.read_render);
  CHECK(cache.Put(MakeFrame("cam", "b", now + 50, 100)));
  CHECK(cache.Bytes() == 100 && cache.Frames() == 1);
  CHECK(!cache.FindShared("cam", "render", 0, 0));
  CHECK(lease && lease->read_render(value.packed_nv12) && calls == 2);
}

void SharedReserveIsBounded() {
  auto cfg = BaseConfig();
  aibox::media::FrameSnapshotCache cache(cfg);
  if (!cache.SharedEnabled()) return;
  CHECK(cache.TakeReusablePixels(100).empty());
  for (int i = 0; i < 8; ++i)
    CHECK(cache.Put(MakeFrame("cam", std::to_string(i), NowMs())));
  cache.Clear();
  for (int i = 0; i < 4; ++i) CHECK(cache.TakeReusablePixels(100).size() == 100);
  CHECK(cache.TakeReusablePixels(100).empty());

  // A lease must not need a live cache to return its storage.
  std::shared_ptr<const aibox::media::CachedFrame> late;
  {
    aibox::media::FrameSnapshotCache cache2(cfg);
    CHECK(cache2.Put(MakeFrame("cam", "a", NowMs())));
    late = cache2.FindShared("cam", "a", 0, 0);
  }
  CHECK(late && late->packed_nv12.size() == 100);
}

}  // namespace

int main() {
  ZeroIntervalStoresEveryFrame();
  SamplingSkipsWithinInterval();
  ShouldAcceptMatchesPutSampling();
  ZeroTimestampFramesBypassSampling();
  SameFrameIdReplacementBypassesSampling();
  FindExactAndNearest();
  CapacityDropIsCounted();
  ReplacementRespectsGlobalBudget();
  SharedLeaseSurvivesReplacementAndClear();
  SharedReserveIsBounded();
  DeferredRenderBudgetAndLifetime();

  if (failures != 0) {
    std::cerr << failures << " frame-cache check(s) failed" << std::endl;
    return 1;
  }
  std::cout << "FRAME_CACHE_POLICY_TEST=PASS" << std::endl;
  return 0;
}
