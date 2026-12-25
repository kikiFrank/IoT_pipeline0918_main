#include "aibox/media/AnomalySnapshotService.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace aibox::media;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " << #x << '\n'; ++failures; } } while (0)

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

class Encoder final : public ISnapshotEncoder {
 public:
  const uint8_t* expected = nullptr;
  bool matched = false;
  uint8_t first = 0;
  bool EncodeNv12(const uint8_t* data, uint32_t, uint32_t,
                  std::vector<uint8_t>& jpeg) override {
    matched = data == expected;
    first = data[0];
    ++calls;
    jpeg = {0xff, 0xd8, 0xff, 0xd9};
    return true;
  }
  std::atomic<int> calls{0};
};
class Thumbnail final : public IThumbnailEncoder {
 public:
  const uint8_t* expected = nullptr;
  bool matched = false;
  uint8_t first = 0;
  bool EncodeNv12(const uint8_t* data, uint32_t, uint32_t,
                  std::vector<uint8_t>& jpeg) override {
    matched = data == expected;
    first = data[0];
    jpeg = {0xff, 0xd8, 0xff, 0xd9};
    return true;
  }
};
class Transport final : public IMediaReadyTransport {
 public:
  bool PublishReady(const std::string& json) override {
    std::lock_guard<std::mutex> lock(mu);
    messages.push_back(json);
    return true;
  }
  std::mutex mu;
  std::vector<std::string> messages;
};
bool Has(const std::string& json, const std::string& key, const std::string& value) {
  return json.find("\"" + key + "\":\"" + value + "\"") != std::string::npos;
}

void ReuseReportsActualFrame(const std::string& dir) {
  Encoder encoder;
  Thumbnail thumbnail;
  Transport transport;
  FrameSnapshotCache cache;
  const int64_t actual = NowMs() - 100;
  CachedFrame frame;
  frame.camera_id = "cam";
  frame.frame_id = "actual";
  frame.timestamp_ms = actual;
  frame.width = 2;
  frame.height = 2;
  frame.packed_nv12.assign(6, 1);
  CHECK(cache.Put(std::move(frame)));
  AnomalySnapshotService service(encoder, thumbnail, MediaFileWriter(dir), transport);
  service.SetFrameCache(&cache);
  service.Start();
  CHECK(service.EnqueueAlarmSnapshotRequest({"alarm-a", "cam", "missing", actual + 50, ""}));
  CHECK(service.WaitUntilIdle(3000));
  CHECK(service.EnqueueAlarmSnapshotRequest({"alarm-b", "cam", "missing", actual + 50, ""}));
  CHECK(service.WaitUntilIdle(3000));
  service.Stop();
  CHECK(encoder.calls.load() == 1);
  CHECK(transport.messages.size() == 2);
  if (transport.messages.size() == 2) {
    const std::string id = "cam-t" + std::to_string(actual);
    CHECK(Has(transport.messages[0], "alarm_id", "alarm-a"));
    CHECK(Has(transport.messages[1], "alarm_id", "alarm-b"));
    for (const auto& msg : transport.messages) {
      CHECK(Has(msg, "event_id", id));
      CHECK(Has(msg, "frame_id", "actual"));
      CHECK(msg.find("\"timestamp_ms\":" + std::to_string(actual)) != std::string::npos);
      CHECK(Has(msg, "file_path", dir + "/" + id + ".jpg"));
    }
  }
}

void SharedEncodingPreservesCache(const std::string& dir, bool zone) {
  FrameSnapshotCache cache;
  Encoder encoder;
  Thumbnail thumbnail;
  Transport transport;
  CachedFrame frame;
  frame.camera_id = "cam";
  frame.frame_id = "001";
  frame.timestamp_ms = NowMs();
  frame.width = frame.height = 2;
  frame.packed_nv12.assign(6, 1);
  encoder.expected = thumbnail.expected = frame.packed_nv12.data();
  CHECK(cache.Put(std::move(frame)));
  AnomalySnapshotService service(encoder, thumbnail, MediaFileWriter(dir), transport);
  service.SetFrameCache(&cache);
  service.SetFrameOverlay([zone](const std::string&, std::vector<uint8_t>& pixels,
                                 uint32_t, uint32_t, const std::vector<uint8_t>* source) {
    if (!zone) return;
    if (source) pixels = *source;
    pixels[0] = 123;
  });
  service.Start();
  CHECK(service.EnqueueAlarmSnapshotRequest({"alarm", "cam", "001", NowMs(), ""}));
  CHECK(service.WaitUntilIdle(3000));
  service.Stop();
  CHECK(encoder.matched == (cache.SharedEnabled() && !zone));
  CHECK(encoder.matched == thumbnail.matched);
  CHECK(encoder.first == (zone ? 123 : 1) && encoder.first == thumbnail.first);
  CachedFrame stored;
  CHECK(cache.Find("cam", "001", 0, 0, stored));
  CHECK(!stored.packed_nv12.empty() && stored.packed_nv12[0] == 1);
}

void RenderOnlyLeasesPrivateFrames(const std::string& dir) {
  FrameSnapshotCache cache;
  auto* caps = gst_caps_from_string(
      "video/x-raw,format=NV12,width=4,height=2,framerate=1/1");
  auto* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
  gst_buffer_memset(buffer, 0, 42, 16);
  CachedFrame frame;
  CHECK(!AnomalySnapshotService::TryLeaseRender(buffer, caps, frame));
  const auto marker = g_quark_from_static_string("aibox-private-render-frame");
  const auto original = g_quark_from_static_string("aibox-face-immutable-input");
  gst_mini_object_set_qdata(GST_MINI_OBJECT(buffer), marker, GINT_TO_POINTER(1), nullptr);
  gst_mini_object_set_qdata(GST_MINI_OBJECT(buffer), original, GINT_TO_POINTER(1), nullptr);
  CHECK(!AnomalySnapshotService::TryLeaseRender(buffer, caps, frame));
  gst_mini_object_steal_qdata(GST_MINI_OBJECT(buffer), original);
  CHECK(AnomalySnapshotService::TryLeaseRender(buffer, caps, frame));
  CHECK(frame.StorageBytes() == 16 && frame.packed_nv12.empty());
  gst_caps_unref(caps);
  gst_buffer_unref(buffer);
  if (!cache.RenderRefEnabled()) return;
  frame.camera_id = "render";
  frame.frame_id = "42";
  frame.timestamp_ms = NowMs();
  CHECK(cache.Put(std::move(frame)));
  Encoder encoder;
  Thumbnail thumbnail;
  Transport transport;
  AnomalySnapshotService service(encoder, thumbnail, MediaFileWriter(dir), transport);
  service.SetFrameCache(&cache);
  service.SetFrameOverlay([](const std::string&, std::vector<uint8_t>& pixels,
                             uint32_t, uint32_t, const std::vector<uint8_t>* source) {
    if (!source && pixels.size() == 12 && pixels[0] == 42) pixels[0] = 99;
  });
  service.Start();
  CHECK(service.EnqueueAlarmSnapshotRequest({"render", "render", "42", NowMs(), ""}));
  CHECK(service.WaitUntilIdle(3000));
  service.Stop();
  CHECK(encoder.first == 99 && thumbnail.first == 99);
  CachedFrame value;
  CHECK(cache.Find("render", "42", 0, 0, value));
  CHECK(value.packed_nv12.size() == 12 && value.packed_nv12[0] == 42);
}

void StopRejectsAndReportsRequests(const std::string& dir) {
  Encoder encoder;
  Thumbnail thumbnail;
  Transport transport;
  AnomalySnapshotService service(encoder, thumbnail, MediaFileWriter(dir), transport);
  std::mutex mu;
  std::map<std::string, int> failures_by_id;
  service.SetFailureSink([&](const std::string& id, const std::string&) {
    std::lock_guard<std::mutex> lock(mu);
    ++failures_by_id[id];
  });
  service.Start();
  std::atomic<bool> go{false};
  std::thread producer([&] {
    while (!go.load()) std::this_thread::yield();
    for (int i = 0; i < 100; ++i) {
      service.EnqueueAlarmSnapshotRequest({"race-" + std::to_string(i), "cam", "", NowMs(), ""});
    }
  });
  go.store(true);
  service.Stop();
  producer.join();
  CHECK(!service.EnqueueAlarmSnapshotRequest({"after-stop", "cam", "", NowMs(), ""}));
  CHECK(service.WaitUntilIdle(100));
  std::lock_guard<std::mutex> lock(mu);
  CHECK(failures_by_id["after-stop"] == 1);
  for (int i = 0; i < 100; ++i) CHECK(failures_by_id["race-" + std::to_string(i)] == 1);
}
}  // namespace

int main() {
  gst_init(nullptr, nullptr);
  char dir[] = "/tmp/aibox-snapshot-test-XXXXXX";
  if (!mkdtemp(dir)) return 2;
  ReuseReportsActualFrame(dir);
  SharedEncodingPreservesCache(dir, false);
  SharedEncodingPreservesCache(dir, true);
  RenderOnlyLeasesPrivateFrames(dir);
  StopRejectsAndReportsRequests(dir);
  std::filesystem::remove_all(dir);
  if (failures) return 1;
  std::cout << "SNAPSHOT_SERVICE_TEST=PASS\n";
  return 0;
}
