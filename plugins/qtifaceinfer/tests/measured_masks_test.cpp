#include "../async/measured_masks.hpp"
#include "../async/result_store.hpp"
#include <cassert>
#include <cstdio>
#include <limits>

int main() {
  using namespace face_async;
  auto result = std::make_shared<FaceResultEntry>();
  result->det_frame_id = 10;
  result->sample_mono_us = 1000;
  result->width = 1920;
  result->height = 1080;
  auto masks = [&] { return MeasuredMasks(result.get(), 11, 1920, 1080); };
  assert(MeasuredMasks(nullptr, 11, 1920, 1080).empty());
  assert(masks().empty());
  FaceBox b;
  b.x1 = 130.25f; b.y1 = 260; b.x2 = 164.5f; b.y2 = 305;
  result->faces.assign(64, b);
  result->status = ResultStatus::VALID_EMPTY;
  assert(masks().empty());
  result->status = ResultStatus::VALID_FACES;
  const auto measured = masks();
  assert(measured.size() == 64 && measured.front().x1 == b.x1 &&
         measured.back().x2 == b.x2 && measured.front().y1 == b.y1 &&
         measured.back().y2 == b.y2);
  assert(MeasuredMasks(result.get(), 9, 1920, 1080).empty());
  assert(MeasuredMasks(result.get(), 11, 1280, 720).empty());
  result->faces.front().x1 = std::numeric_limits<float>::quiet_NaN();
  assert(masks().size() == 63);
  auto valid = std::make_shared<std::atomic<bool>>(true);
  result->active = valid;
  std::int64_t now = 1000;
  ResultStore store([&]{ return now; });
  assert(store.publish_if_current("cam",result,250000));
  assert(!store.latest("other",250000));
  assert(store.latest("cam",250000));
  now += 250001;
  assert(MeasuredMasks(store.latest("cam",250000).get(), 11, 1920, 1080).empty());
  valid->store(false);
  assert(masks().empty());
  std::puts("measured masks: PASS");
}
