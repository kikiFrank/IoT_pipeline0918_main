#pragma once

#include <atomic>
#include <future>
#include <memory>
#include <string>

#include <gst/gst.h>

namespace aibox::pipeline {

// One locked source bin per camera. All control methods run on the GLib main
// context. State transitions can block inside vendor elements, so they run
// off that context; pad probes only update atomic observations.
class RtspReconnect {
 public:
  RtspReconnect(std::string camera, GstElement* bin, GstElement* depay,
                GstElement* decoder, GstElement* queue);
  const std::string& CameraId() const { return camera_; }
  bool SetEnabled(bool enabled, gint64 now);
  void Start(GstElement* pipeline, gint64 now);
  void Tick(gint64 now);
  void Stop();
  void FinishStop();
  bool Owns(GstObject* source) const;
  void SourceError(const char* reason);
  bool RetryDue(gint64 now) const;
  bool RetryInProgress() const;

 private:
  enum class State {
    kIdle, kConnecting, kOnline, kClosing, kWaiting, kDisabled, kQuarantined, kStopping
  };
  struct Observation {
    std::atomic<gint64> packet_us{0};
    std::atomic<gint64> frame_us{0};
    std::atomic<bool> eos{false};
    std::atomic<bool> accept_buffers{true};
  };

  void ChangeState(GstState target);
  bool CollectTransition(gint64 now);
  void Close(const char* reason);
  void MarkDisabled();

  const std::string camera_;
  GstElement* const bin_;  // Owned by the pipeline.
  GstElement* const decoder_;
  const std::shared_ptr<Observation> observation_ = std::make_shared<Observation>();
  State state_ = State::kIdle;
  std::future<bool> transition_;
  gint64 started_us_ = 0;
  gint64 online_us_ = 0;
  gint64 retry_us_ = 0;
  gint64 transition_started_us_ = 0;
  unsigned delay_seconds_ = 1;
  bool failed_ = false;
  bool retry_ = false;
  bool transition_overdue_ = false;
  bool decode_stalled_ = false;
  bool shutdown_requested_ = false;
  bool enabled_ = true;
};

}  // namespace aibox::pipeline
