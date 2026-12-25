#include "aibox/media/FrameSnapshotCache.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace aibox::media {
namespace {

FrameSnapshotCache* g_process_cache = nullptr;

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

// Recycle only ordinary host pixels, never a GstBuffer or a decoder allocation.
// The idle reserve is separate from the history budget and bounded in both
// slots and bytes. Contention and size changes fall back to normal allocation.
struct FrameSnapshotCache::PixelPool {
  static constexpr size_t kIdleLimit = 12u * 1024u * 1024u;
  std::array<std::vector<uint8_t>, 4> idle;
  size_t idle_bytes = 0;
  bool requested = false;
  std::mutex mu;

  void Recycle(std::vector<uint8_t>& pixels) noexcept {
    std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
    if (!lock || !requested || pixels.capacity() > kIdleLimit - idle_bytes) return;
    for (auto& slot : idle) {
      if (!slot.empty()) continue;
      idle_bytes += pixels.capacity();
      slot.swap(pixels);
      return;
    }
  }
};

std::vector<uint8_t> FrameSnapshotCache::TakeReusablePixels(size_t bytes) {
  if (!pool_ || !bytes) return {};
  std::unique_lock<std::mutex> lock(pool_->mu, std::try_to_lock);
  if (!lock) return {};
  pool_->requested = true;
  for (auto& slot : pool_->idle) {
    if (slot.size() != bytes) continue;
    pool_->idle_bytes -= slot.capacity();
    std::vector<uint8_t> result;
    result.swap(slot);
    return result;
  }
  // A format change must not leave all four slots pinned at the old size.
  for (auto& slot : pool_->idle) {
    if (slot.empty()) continue;
    pool_->idle_bytes -= slot.capacity();
    std::vector<uint8_t>().swap(slot);
    break;
  }
  return {};
}

FrameSnapshotCache::FrameSnapshotCache(FrameCacheConfig cfg) : cfg_(cfg) {
  const char* mode = std::getenv("AIBOX_SNAPSHOT_SHARED");
  if (mode && std::strcmp(mode, "1") == 0) pool_ = std::make_shared<PixelPool>();
  if (cfg_.max_frames_per_camera == 0) cfg_.max_frames_per_camera = 1;
  if (cfg_.max_total_bytes == 0) cfg_.max_total_bytes = 1u;
  const char* ref = std::getenv("AIBOX_SNAPSHOT_RENDER_REF");
  // The certified render pool reserves at most sixteen slots for history.
  render_ref_ = pool_ && ref && std::strcmp(ref, "1") == 0 &&
                cfg_.max_frames_per_camera <= 16;
}

void FrameSnapshotCache::SetProcessInstance(FrameSnapshotCache* cache) {
  g_process_cache = cache;
}

FrameSnapshotCache* FrameSnapshotCache::GetProcessInstance() {
  return g_process_cache;
}

bool FrameSnapshotCache::Put(CachedFrame frame) {
  const size_t size = frame.StorageBytes();
  if (frame.camera_id.empty() || !size || !frame.width || !frame.height ||
      (frame.read_render && (!render_ref_ || !frame.packed_nv12.empty()))) {
    return false;
  }
  if (size > cfg_.max_total_bytes) {
    dropped_.fetch_add(1);
    return false;
  }

  Entry entry;
  if (pool_) {
    // The final owner may be the encoder, even after the cache has gone away.
    entry.shared = std::shared_ptr<const CachedFrame>(new CachedFrame(std::move(frame)),
        [pool = std::weak_ptr<PixelPool>(pool_)](CachedFrame* retired) {
          if (!retired->packed_nv12.empty()) {
            if (auto owner = pool.lock()) owner->Recycle(retired->packed_nv12);
          }
          delete retired;
        });
  } else {
    entry.owned = std::move(frame);
  }
  const auto& incoming = entry.Frame();
  std::lock_guard<std::mutex> lock(mu_);

  // 同一帧已有条目时替换，而非重复插入。
  auto& bucket = by_camera_[incoming.camera_id];
  for (auto it = bucket.begin(); it != bucket.end(); ++it) {
    if (it->Frame().frame_id == incoming.frame_id) {
      bytes_ -= it->Frame().StorageBytes();
      bytes_ += size;
      *it = std::move(entry);
      EvictLocked(NowMs());
      return true;
    }
  }

  // 时间轴采样：同一相机距上次成功存入不足 min_interval_ms 时跳过，
  // 用全局预算换更长的有效窗口；Find 仍按 frame_id/时间最近匹配。
  // 这是有意的采样，不计入 dropped_（dropped_ 只表示预算/容量淘汰）。
  if (!ShouldStoreLocked(cfg_, bucket, incoming.timestamp_ms)) return false;

  bucket.push_back(std::move(entry));
  bytes_ += size;

  // 每路相机的上限：最旧的先淘汰。
  while (bucket.size() > cfg_.max_frames_per_camera) {
    bytes_ -= bucket.front().Frame().StorageBytes();
    bucket.pop_front();
    dropped_.fetch_add(1);
  }

  EvictLocked(NowMs());
  return true;
}

bool FrameSnapshotCache::ShouldStoreLocked(
    const FrameCacheConfig& cfg, const std::deque<Entry>& bucket,
    int64_t timestamp_ms) {
  if (cfg.min_interval_ms <= 0 || bucket.empty()) return true;
  const int64_t last_ts = bucket.back().Frame().timestamp_ms;
  return !(last_ts > 0 && timestamp_ms > 0 &&
           timestamp_ms - last_ts < cfg.min_interval_ms);
}

bool FrameSnapshotCache::ShouldAccept(const std::string& camera_id,
                                      const std::string& frame_id,
                                      int64_t timestamp_ms) const {
  if (cfg_.min_interval_ms <= 0) return true;
  std::lock_guard<std::mutex> lock(mu_);
  auto it = by_camera_.find(camera_id);
  if (it == by_camera_.end()) return true;
  const auto& bucket = it->second;
  for (const auto& frame : bucket) {
    // Same frame_id would take the in-place replace path in Put.
    if (frame.Frame().frame_id == frame_id) return true;
  }
  return ShouldStoreLocked(cfg_, bucket, timestamp_ms);
}

bool FrameSnapshotCache::Find(const std::string& camera_id,
                              const std::string& frame_id, int64_t occurred_at_ms,
                              int64_t max_delta_ms, CachedFrame& out) const {
  if (pool_) {
    auto lease = FindShared(camera_id, frame_id, occurred_at_ms, max_delta_ms);
    if (!lease) return false;
    // Legacy value API explicitly materializes after releasing the lock.
    CachedFrame result = *lease;
    if (result.read_render) {
      if (!result.read_render(result.packed_nv12)) return false;
      result.read_render = {};
      result.render_bytes = 0;
    }
    out = std::move(result);
    return true;
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto* entry = FindLocked(camera_id, frame_id, occurred_at_ms, max_delta_ms);
  if (!entry) return false;
  out = entry->owned;
  return true;
}

std::shared_ptr<const CachedFrame> FrameSnapshotCache::FindShared(
    const std::string& camera_id, const std::string& frame_id,
    int64_t occurred_at_ms, int64_t max_delta_ms) const {
  if (!pool_) return {};
  std::lock_guard<std::mutex> lock(mu_);
  const auto* entry = FindLocked(camera_id, frame_id, occurred_at_ms, max_delta_ms);
  return entry ? entry->shared : nullptr;
}

const FrameSnapshotCache::Entry* FrameSnapshotCache::FindLocked(
    const std::string& camera_id, const std::string& frame_id,
    int64_t occurred_at_ms, int64_t max_delta_ms) const {
  auto bucket_it = by_camera_.find(camera_id);
  if (bucket_it == by_camera_.end()) return nullptr;

  const int64_t now_ms = NowMs();
  const Entry* best = nullptr;
  int64_t best_delta = 0;

  for (const auto& entry : bucket_it->second) {
    const auto& candidate = entry.Frame();
    // 过期的帧无论其身份如何都不可用。
    if (cfg_.ttl_ms > 0 && candidate.timestamp_ms > 0 &&
        now_ms - candidate.timestamp_ms > cfg_.ttl_ms) {
      continue;
    }
    if (!frame_id.empty() && candidate.frame_id == frame_id) {
      return &entry;
    }
    if (occurred_at_ms <= 0 || candidate.timestamp_ms <= 0) continue;
    const int64_t delta = candidate.timestamp_ms > occurred_at_ms
                              ? candidate.timestamp_ms - occurred_at_ms
                              : occurred_at_ms - candidate.timestamp_ms;
    if (max_delta_ms > 0 && delta > max_delta_ms) continue;
    if (best == nullptr || delta < best_delta) {
      best = &entry;
      best_delta = delta;
    }
  }

  return best;
}

void FrameSnapshotCache::EvictLocked(int64_t now_ms) {
  // 先按存活时长淘汰。
  if (cfg_.ttl_ms > 0) {
    for (auto& entry : by_camera_) {
      auto& bucket = entry.second;
      while (!bucket.empty()) {
        const auto& frame = bucket.front().Frame();
        if (frame.timestamp_ms > 0 && now_ms - frame.timestamp_ms > cfg_.ttl_ms) {
          bytes_ -= frame.StorageBytes();
          bucket.pop_front();
          dropped_.fetch_add(1);
        } else {
          break;
        }
      }
    }
  }

  // 然后是全局字节预算。每个 bucket 内的帧按最旧在前排列，因此
  // 全局最旧的帧就是最旧 bucket 的队首。每路相机最多只扫描一个
  // 条目，比维护独立的年龄索引更省。
  while (bytes_ > cfg_.max_total_bytes && !by_camera_.empty()) {
    auto oldest = by_camera_.end();
    int64_t oldest_ts = std::numeric_limits<int64_t>::max();
    for (auto it = by_camera_.begin(); it != by_camera_.end(); ++it) {
      if (it->second.empty()) continue;
      const int64_t ts = it->second.front().Frame().timestamp_ms;
      if (oldest == by_camera_.end() || ts < oldest_ts) {
        oldest = it;
        oldest_ts = ts;
      }
    }
    if (oldest == by_camera_.end()) break;
    bytes_ -= oldest->second.front().Frame().StorageBytes();
    oldest->second.pop_front();
    dropped_.fetch_add(1);
    if (oldest->second.empty()) by_camera_.erase(oldest);
  }
}

void FrameSnapshotCache::Clear() {
  std::lock_guard<std::mutex> lock(mu_);
  by_camera_.clear();
  bytes_ = 0;
}

size_t FrameSnapshotCache::Bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return bytes_;
}

size_t FrameSnapshotCache::Frames() const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t total = 0;
  for (const auto& entry : by_camera_) total += entry.second.size();
  return total;
}

uint64_t FrameSnapshotCache::Dropped() const { return dropped_.load(); }

std::string FrameSnapshotCache::DumpCamera(const std::string& camera_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = by_camera_.find(camera_id);
  if (it == by_camera_.end()) return "<no bucket>";
  std::string out;
  size_t n = 0;
  for (const auto& entry : it->second) {
    const auto& frame = entry.Frame();
    if (n++ >= 6) break;
    out += frame.frame_id + "(ts=" + std::to_string(frame.timestamp_ms) + ") ";
  }
  return out;
}

}  // namespace aibox::media
