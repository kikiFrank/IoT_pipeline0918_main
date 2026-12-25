#pragma once
#include "aibox/siglip_worker/EmbeddingJson.hpp"
#include "aibox/siglip_worker/ImagePreprocess.hpp"
#include "aibox/siglip_worker/WorkerConfig.hpp"
#include <gst/gst.h>
#include <functional>
#include <vector>

namespace aibox::siglip {
struct SiglipLiveSource {
  std::string rtsp_url;
  std::string frame_socket;
  std::string frame_caps;
};

class SiglipFrameSource {
 public:
  explicit SiglipFrameSource(const SiglipLiveSource& live);
  ~SiglipFrameSource();
  SiglipFrameSource(const SiglipFrameSource&) = delete;
  SiglipFrameSource& operator=(const SiglipFrameSource&) = delete;

  // Non-blocking. Transfers one reference to the caller.
  GstSample* TryPull();

 private:
  void Close() noexcept;
  GstElement* pipeline_ = nullptr;
  GstElement* sink_ = nullptr;
  GstBus* bus_ = nullptr;
};

class SiglipPipelineBuilder {
 public:
  explicit SiglipPipelineBuilder(const WorkerConfig& config);
  ~SiglipPipelineBuilder();
  SiglipPipelineBuilder(const SiglipPipelineBuilder&) = delete;
  SiglipPipelineBuilder& operator=(const SiglipPipelineBuilder&) = delete;
  Embedding Infer(const std::vector<std::uint8_t>& tokens, int timeout_ms,
                  const std::function<void()>& heartbeat);
  Embedding Infer(OwnedBuffer input, int timeout_ms,
                  const std::function<void()>& heartbeat);
  void WaitReady();
  void CheckBus();
  void Stop();
 private:
  const WorkerConfig& config_;
  GstElement* pipeline_ = nullptr;
  GstElement* source_ = nullptr;
  GstElement* sink_ = nullptr;
  GstBus* bus_ = nullptr;
  std::uint64_t next_pts_ns_ = 1000000000;
  bool stopped_ = false;
};
}  // namespace aibox::siglip
