#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"
#include "aibox/pipeline/PpeTracking.hpp"

#include <memory>

namespace aibox::adapter { class NatsAdapter; }
namespace aibox::media { struct SampleImage; }

namespace aibox::pipeline {

// A run owns its publisher until all streaming threads have stopped. Signals and
// worker replies use weak run references so a late result cannot revive a track.
class TrackingRun {
 public:
  explicit TrackingRun(adapter::NatsAdapter& bus, std::string media_dir = {});
  ~TrackingRun();
  TrackingRun(const TrackingRun&) = delete;
  TrackingRun& operator=(const TrackingRun&) = delete;
  void Stop();

 private:
  bool running_ = false;
};

bool TracksEnabled();
bool LocalTrackSamplesEnabled();
bool TrackWireEnabled();
bool AdaptiveBodySampling();
unsigned TrackerFps();
unsigned TrackingInputFps(const std::string& camera_id);
PpeFrameCallback TrackFrames();
bool AttachTrackSignals(GstElement* faceinfer);
uint32_t SelectBody(const std::string& camera, uint64_t epoch, uint64_t frame,
                    GstClockTime pts = GST_CLOCK_TIME_NONE, uint64_t* request_id = nullptr);
void AcceptBody(const std::string& camera, uint64_t epoch, const adaface::Result& result,
                uint64_t request_id = 0, std::shared_ptr<const media::SampleImage> image = {});
void CancelBody(const std::string& camera, uint64_t epoch, uint32_t local_id, uint64_t request_id);

}  // namespace aibox::pipeline
