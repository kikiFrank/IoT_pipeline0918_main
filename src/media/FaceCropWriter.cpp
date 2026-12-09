#include "aibox/media/FaceCropWriter.hpp"

#include <glib.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#include "aibox/face/DetectedFrameView.hpp"
#include "aibox/media/MediaFileWriter.hpp"
#include "aibox/media/SnapshotEncoder.hpp"

namespace aibox::media {
namespace {

constexpr size_t kQueueBytes = 8 * 1024 * 1024;
constexpr size_t kQueueItems = 256;
constexpr std::uintmax_t kMinFreeBytes = 1024ULL * 1024 * 1024;

struct Crop {
  std::string camera;
  std::int64_t captured_us;
  std::uint64_t frame_id;
  size_t index;
  std::uint32_t width, height;
  std::vector<uint8_t> pixels;
};

bool SafeCamera(const char* id) {
  if (!id || !*id) return false;
  for (; *id; ++id) {
    if (!g_ascii_isalnum(*id) && *id != '-' && *id != '_') return false;
  }
  return true;
}

void CopyRows(const uint8_t* source, size_t stride, uint8_t* dest,
              size_t width, size_t rows) {
  for (size_t row = 0; row < rows; ++row) {
    std::memcpy(dest + row * width, source + row * stride, width);
  }
}

bool EnsurePrivateDirectory(const std::filesystem::path& root) {
  if (root.empty() || !MediaFileWriter(root.parent_path().string()).EnsureDirectory()) {
    return false;
  }
  mkdir(root.c_str(), 0700);
  struct stat info {};
  return lstat(root.c_str(), &info) == 0 && S_ISDIR(info.st_mode) &&
         (info.st_mode & (S_IRWXG | S_IRWXO)) == 0;
}

}  // namespace

struct FaceCropWriter::State {
  explicit State(std::filesystem::path directory) : root(std::move(directory)) {
    gchar* uuid = g_uuid_string_random();
    session = uuid;
    g_free(uuid);
  }

  ~State() {
    if (!worker.joinable()) return;
    {
      std::lock_guard lock(mutex);
      stopping = true;
      dropped += crops.size();
      crops.clear();
    }
    wake.notify_one();
    worker.join();
  }

  void Run() {
    using namespace std::chrono_literals;
    auto next_report = std::chrono::steady_clock::now() + 5s;
    auto next_space_check = std::chrono::steady_clock::time_point::min();
    bool disk_ready = true;
    std::vector<uint8_t> jpeg;
    while (true) {
      {
        std::unique_lock lock(mutex);
        wake.wait_until(lock, next_report, [this] { return stopping || !crops.empty(); });
        if (stopping) break;
        if (!crops.empty()) {
          auto crop = std::move(crops.front());
          crops.pop_front();
          bytes -= crop.pixels.size();
          lock.unlock();
          try {
            const auto now = std::chrono::steady_clock::now();
            if (now >= next_space_check) {
              std::error_code error;
              const auto space = std::filesystem::space(root, error);
              disk_ready = !error && space.available >= kMinFreeBytes;
              if (!disk_ready) {
                g_printerr("[FACE_CROP_PAUSED] %s\n",
                           error ? error.message().c_str() : "less than 1 GiB free");
              }
              next_space_check = now + 5s;
            }
            if (!disk_ready) {
              ++dropped;
            } else if (Save(crop, jpeg)) {
              ++written;
            } else {
              ++failed;
            }
          } catch (...) {
            ++failed;
          }
        }
      }
      auto now = std::chrono::steady_clock::now();
      if (now >= next_report) {
        Report();
        next_report = now + 5s;
      }
    }
    Report();
  }

  bool Save(const Crop& crop, std::vector<uint8_t>& jpeg) {
    const auto seconds = static_cast<std::time_t>(crop.captured_us / G_USEC_PER_SEC);
    std::tm utc{};
    char day[11];
    if (!gmtime_r(&seconds, &utc) || !std::strftime(day, sizeof(day), "%F", &utc)) {
      return false;
    }
    if (!encoder->EncodeNv12(crop.pixels.data(), crop.width, crop.height, jpeg)) {
      encoder = std::make_unique<GstSnapshotEncoder>();
      return false;
    }
    const auto filename = std::to_string(crop.captured_us) + "_" +
        std::to_string(crop.frame_id) + "_" + std::to_string(crop.index) + "_" + session;
    return MediaFileWriter((root / crop.camera / day).string()).WriteJpeg(filename, jpeg).ok;
  }

  void Report() const {
    g_printerr("[FACE_CROP] written=%zu dropped=%zu failed=%zu\n",
               written, dropped.load(), failed.load());
  }

  const std::filesystem::path root;
  std::string session;
  std::unique_ptr<GstSnapshotEncoder> encoder;
  std::mutex mutex;
  std::condition_variable wake;
  std::deque<Crop> crops;
  size_t bytes = 0;
  bool stopping = false;
  size_t written = 0;
  std::atomic<size_t> dropped{0};
  std::atomic<size_t> failed{0};
  std::thread worker;
};

FaceCropWriter::FaceCropWriter(const std::string& media_dir)
    : state_(std::make_unique<State>(std::filesystem::path(media_dir) / "faces")) {
  if (!EnsurePrivateDirectory(state_->root)) {
    g_printerr("[FACE_CROP_ERROR] cannot use private directory %s\n", state_->root.c_str());
    return;
  }
  state_->encoder = std::make_unique<GstSnapshotEncoder>();
  if (!state_->encoder->IsReady()) {
    g_printerr("[FACE_CROP_ERROR] JPEG encoder unavailable\n");
    return;
  }
  state_->worker = std::thread(&State::Run, state_.get());
  g_printerr("[FACE_CROP_READY] root=%s date=UTC\n", state_->root.c_str());
}

FaceCropWriter::~FaceCropWriter() = default;

bool FaceCropWriter::IsReady() const {
  return state_->worker.joinable();
}

void FaceCropWriter::Submit(const face::DetectedFrameView& frame) noexcept {
  if (!SafeCamera(frame.camera_id)) return;
  auto& state = *state_;
  try {
    const auto boxes = face::ValidateBoxes(frame.boxes, frame.count, frame.width, frame.height);
    std::lock_guard lock(state.mutex);
    for (size_t i = 0; i < boxes.size(); ++i) {
      const auto& box = boxes[i];
      // Round out to the NV12 chroma grid, staying within each plane.
      const auto x = box.x & ~1;
      const auto y = box.y & ~1;
      const auto right = std::min<std::uint32_t>((box.x + box.w + 1) & ~1, frame.width & ~1u);
      const auto bottom = std::min<std::uint32_t>((box.y + box.h + 1) & ~1, frame.height & ~1u);
      const auto w = right - x;
      const auto h = bottom - y;
      if (w == 0 || h == 0) continue;
      const size_t luma_bytes = size_t(w) * h;
      const size_t size = luma_bytes + luma_bytes / 2;
      if (state.crops.size() >= kQueueItems || size > kQueueBytes - state.bytes) {
        ++state.dropped;
        continue;
      }
      Crop crop{frame.camera_id, frame.captured_unix_us, frame.frame_id, i, w, h,
                std::vector<uint8_t>(size)};
      CopyRows(frame.y + size_t(y) * frame.y_stride + x, frame.y_stride,
               crop.pixels.data(), w, h);
      CopyRows(frame.uv + size_t(y / 2) * frame.uv_stride + x, frame.uv_stride,
               crop.pixels.data() + luma_bytes, w, h / 2);
      state.crops.push_back(std::move(crop));
      state.bytes += size;
    }
  } catch (...) {
    ++state.failed;
  }
  state.wake.notify_one();
}

}  // namespace aibox::media
