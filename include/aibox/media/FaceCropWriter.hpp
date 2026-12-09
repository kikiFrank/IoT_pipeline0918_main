#pragma once

#include <memory>
#include <string>

namespace aibox::face {
struct DetectedFrameView;
}

namespace aibox::media {

class FaceCropWriter {
 public:
  explicit FaceCropWriter(const std::string& media_dir);
  ~FaceCropWriter();
  bool IsReady() const;
  void Submit(const face::DetectedFrameView& frame) noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace aibox::media
