#include "aibox/runtime/DisabledCameras.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

struct Fixture {
  std::filesystem::path state;
  std::filesystem::path next;

  ~Fixture() {
    std::error_code error;
    std::filesystem::remove(next, error);
    std::filesystem::remove(state, error);
  }
};

}  // namespace

int main(int argc, char** argv) {
  using namespace std::chrono_literals;
  if (argc != 2) return 2;
  Fixture paths{argv[1], std::string(argv[1]) + ".next"};
  std::filesystem::remove(paths.state);
  aibox::runtime::DisabledCameras disabled(paths.state);
  const auto now = aibox::runtime::DisabledCameras::Clock::now();
  disabled.Refresh(now);
  if (disabled.Contains("cam-004")) return 1;

  // Publish only complete file contents. The old selection stays active while
  // the next snapshot is being written.
  std::ofstream(paths.next) << "cam-004\ncam-011\n";
  disabled.Refresh(now + 1s);
  if (disabled.Contains("cam-004")) return 1;
  std::filesystem::rename(paths.next, paths.state);
  disabled.Refresh(now + 2s);
  if (!disabled.Contains("cam-004") || !disabled.Contains("cam-011") ||
      disabled.Contains("cam-003") || disabled.Contains("cam-0040")) return 1;

  // Losing access to the file must not silently re-enable disabled inputs.
  std::filesystem::remove(paths.state);
  disabled.Refresh(now + 3s);
  if (!disabled.Contains("cam-004")) return 1;

  std::ofstream(paths.next) << '\n';
  std::filesystem::rename(paths.next, paths.state);
  disabled.Refresh(now + 4s);
  if (disabled.Contains("cam-004") || disabled.Contains("cam-011")) return 1;
  std::cout << "Disabled camera state passed\n";
  return 0;
}
