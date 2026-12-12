#pragma once

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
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
    const char* loaded = std::getenv("AIBOX_PIPELINE_LOADED_INPUTS");
    return DisabledCameras(path ? path : "", loaded ? loaded : "");
  }

  explicit DisabledCameras(std::filesystem::path path, const std::filesystem::path& loaded = {})
      : path_(std::move(path)) {
    if (!loaded.empty()) ReadVersions(loaded, loaded_versions_);
  }

  void Refresh(Clock::time_point now = Clock::now()) {
    if (path_.empty() || now < next_read_) return;
    next_read_ = now + std::chrono::milliseconds(200);

    std::ifstream file(path_);
    if (file) {
      std::set<std::string, std::less<>> current;
      std::string line;
      while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) current.insert(line);
      }
      if (file.eof() && !file.bad()) cameras_.swap(current);
    }
    // Read the versions after the disabled list. An enable cannot observe an old
    // binding with a newly enabled list while the renderer replaces the files.
    if (!loaded_versions_.empty() &&
        ReadVersions(path_.parent_path() / "camera-input-versions.txt", current_versions_))
      managed_ = true;
  }

  bool Contains(std::string_view camera) const {
    if (cameras_.find(camera) != cameras_.end()) return true;
    const auto loaded = loaded_versions_.find(camera);
    if (loaded == loaded_versions_.end()) return false;
    if (!managed_) return loaded->second != "-";
    const auto current = current_versions_.find(camera);
    return current == current_versions_.end() || current->second != loaded->second;
  }

 private:
  using Versions = std::map<std::string, std::string, std::less<>>;

  static bool ReadVersions(const std::filesystem::path& path, Versions& versions) {
    std::ifstream file(path);
    if (!file) return false;
    Versions current;
    std::string line;
    while (std::getline(file, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const auto delimiter = line.find(' ');
      if (delimiter == std::string::npos || delimiter + 1 == line.size()) return false;
      if (!current.emplace(line.substr(0, delimiter), line.substr(delimiter + 1)).second)
        return false;
    }
    if (!file.eof() || file.bad()) return false;
    versions.swap(current);
    return true;
  }

  const std::filesystem::path path_;
  Clock::time_point next_read_ = Clock::time_point::min();
  std::set<std::string, std::less<>> cameras_;
  Versions loaded_versions_;
  Versions current_versions_;
  bool managed_ = false;
};

}  // namespace aibox::runtime
