#pragma once

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace aibox::runtime {

// The writer atomically publishes a complete, newline-delimited snapshot.
// A transient read/open error leaves the most recent valid snapshot active.
class DisabledCameras {
 public:
  using Clock = std::chrono::steady_clock;

  static DisabledCameras FromEnvironment() {
    const char* path = std::getenv("AIBOX_PIPELINE_DISABLED_CAMERAS");
    return DisabledCameras(path ? path : "");
  }

  explicit DisabledCameras(std::filesystem::path path) : path_(std::move(path)) {}

  void Refresh(Clock::time_point now = Clock::now()) {
    if (path_.empty() || now < next_read_) return;
    next_read_ = now + std::chrono::milliseconds(200);

    std::ifstream file(path_);
    if (!file) return;

    std::set<std::string, std::less<>> current;
    std::string line;
    while (std::getline(file, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) current.insert(line);
    }
    if (file.eof() && !file.bad()) cameras_.swap(current);
  }

  bool Contains(std::string_view camera) const {
    return cameras_.find(camera) != cameras_.end();
  }

 private:
  const std::filesystem::path path_;
  Clock::time_point next_read_ = Clock::time_point::min();
  std::set<std::string, std::less<>> cameras_;
};

}  // namespace aibox::runtime
