#include "aibox/pipeline/RtspReconnect.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace aibox::pipeline {
namespace {

constexpr gint64 kFirstFrameTimeout = 15 * G_TIME_SPAN_SECOND;
constexpr gint64 kPacketTimeout = 20 * G_TIME_SPAN_SECOND;
constexpr gint64 kStableInterval = 30 * G_TIME_SPAN_SECOND;
constexpr unsigned kMaxDelaySeconds = 32;

constexpr unsigned NextDelay(unsigned seconds) {
  return std::min(kMaxDelaySeconds, seconds * 4);
}

static_assert(NextDelay(1) == 4 && NextDelay(4) == 16 && NextDelay(16) == 32 &&
              NextDelay(32) == 32);

}  // namespace

RtspReconnect::RtspReconnect(std::string camera, GstElement* bin, GstElement* depay,
                             GstElement* decoder, GstElement* queue)
    : camera_(std::move(camera)), bin_(bin), decoder_(decoder) {
  auto destroy = +[](gpointer data) {
    delete static_cast<std::shared_ptr<Observation>*>(data);
  };
  GstPad* input = gst_element_get_static_pad(depay, "sink");
  gst_pad_add_probe(input, static_cast<GstPadProbeType>(
        GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_BUFFER_LIST),
      +[](GstPad*, GstPadProbeInfo*, gpointer data) {
        const auto& state = *static_cast<std::shared_ptr<Observation>*>(data);
        if (!state->accept_buffers.load(std::memory_order_relaxed)) return GST_PAD_PROBE_DROP;
        state->packet_us.store(g_get_monotonic_time(), std::memory_order_relaxed);
        return GST_PAD_PROBE_OK;
      }, new std::shared_ptr<Observation>(observation_), destroy);
  gst_object_unref(input);

  GstPad* output = gst_element_get_static_pad(bin, "src");
  gst_pad_add_probe(output, static_cast<GstPadProbeType>(
        GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM | GST_PAD_PROBE_TYPE_EVENT_FLUSH),
      +[](GstPad*, GstPadProbeInfo* info, gpointer data) {
        const auto& state = *static_cast<std::shared_ptr<Observation>*>(data);
        switch (GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info))) {
          case GST_EVENT_EOS:
            state->eos.store(true, std::memory_order_relaxed);
            return GST_PAD_PROBE_DROP;
          case GST_EVENT_FLUSH_START:
          case GST_EVENT_FLUSH_STOP:
            return GST_PAD_PROBE_DROP;
          default:
            return GST_PAD_PROBE_OK;
        }
      }, new std::shared_ptr<Observation>(observation_), destroy);
  gst_object_unref(output);

  GstPad* decoded = gst_element_get_static_pad(queue, "sink");
  gst_pad_add_probe(decoded, static_cast<GstPadProbeType>(
        GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM |
        GST_PAD_PROBE_TYPE_EVENT_FLUSH),
      +[](GstPad*, GstPadProbeInfo* info, gpointer data) {
        const auto& state = *static_cast<std::shared_ptr<Observation>*>(data);
        if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) {
          if (!state->accept_buffers.load(std::memory_order_relaxed)) return GST_PAD_PROBE_DROP;
          state->frame_us.store(g_get_monotonic_time(), std::memory_order_relaxed);
        } else {
          const auto event = GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info));
          if (event == GST_EVENT_FLUSH_START || event == GST_EVENT_FLUSH_STOP ||
              event == GST_EVENT_EOS)
            return GST_PAD_PROBE_DROP;
        }
        return GST_PAD_PROBE_OK;
      }, new std::shared_ptr<Observation>(observation_), destroy);
  gst_object_unref(decoded);
}

void RtspReconnect::ChangeState(GstState target) {
  transition_started_us_ = g_get_monotonic_time();
  transition_overdue_ = false;
  // Only reconnects reuse the decoder. During final shutdown the encoder
  // can still own its DMA buffers. Flushing the decoder first can deadlock
  // V4L2 pool release. Let the parent tear down sinks before sources.
  const bool reconnect = state_ == State::kClosing;
  transition_ = std::async(std::launch::async, [bin = bin_, decoder = decoder_, target, reconnect] {
    const auto result = gst_element_set_state(bin, target);
    if (result == GST_STATE_CHANGE_FAILURE) return false;
    if (target != GST_STATE_NULL) return true;
    GstState current = GST_STATE_VOID_PENDING;
    const auto settled = gst_element_get_state(bin, &current, nullptr, 3 * GST_SECOND);
    if (settled != GST_STATE_CHANGE_SUCCESS || current != GST_STATE_NULL) return false;

    if (!reconnect) return true;

    // Reset old compressed/decoded frames while retaining this camera's VPU
    // session. Reopening the device can exhaust Venus sessions while other
    // pipeline elements still hold old DMA-BUF references.
    GstPad* sink = gst_element_get_static_pad(decoder, "sink");
    const bool started = gst_pad_send_event(sink, gst_event_new_flush_start());
    const bool stopped = gst_pad_send_event(sink, gst_event_new_flush_stop(FALSE));
    gst_object_unref(sink);
    return started && stopped;
  });
}

void RtspReconnect::MarkDisabled() {
  state_ = State::kDisabled;
  g_printerr("[RTSP_INPUT_DISABLED] camera=%s\n", camera_.c_str());
}

bool RtspReconnect::SetEnabled(bool enabled, gint64 now) {
  if (enabled == enabled_) return false;
  enabled_ = enabled;
  if (!enabled_) {
    observation_->accept_buffers.store(false, std::memory_order_relaxed);
    if (state_ == State::kIdle || state_ == State::kWaiting) MarkDisabled();
  } else {
    delay_seconds_ = 1;
    retry_us_ = now;
    if (state_ == State::kDisabled) state_ = State::kWaiting;
  }
  return true;
}

void RtspReconnect::Start(GstElement* pipeline, gint64 now) {
  if (!enabled_) return;
  retry_ = state_ == State::kWaiting;
  failed_ = false;
  decode_stalled_ = false;
  observation_->packet_us.store(0, std::memory_order_relaxed);
  observation_->frame_us.store(0, std::memory_order_relaxed);
  observation_->eos.store(false, std::memory_order_relaxed);
  observation_->accept_buffers.store(true, std::memory_order_relaxed);
  started_us_ = now;
  state_ = State::kConnecting;
  // The bin is locked against parent state propagation, but shares its clock
  // and running-time origin. A reconnect must not restart group's timeline.
  GstClock* clock = gst_element_get_clock(pipeline);
  gst_element_set_clock(bin_, clock);
  if (clock) gst_object_unref(clock);
  gst_element_set_base_time(bin_, gst_element_get_base_time(pipeline));
  g_printerr("[RTSP_INPUT_CONNECT] camera=%s retry=%d\n", camera_.c_str(), retry_);
  ChangeState(GST_STATE_PLAYING);
}

bool RtspReconnect::Owns(GstObject* source) const {
  return source && (source == GST_OBJECT(bin_) ||
      gst_object_has_as_ancestor(source, GST_OBJECT(bin_)));
}

void RtspReconnect::SourceError(const char* reason) {
  if ((state_ == State::kConnecting || state_ == State::kOnline) && !failed_) {
    g_printerr("[RTSP_INPUT_ERROR] camera=%s reason=%s\n", camera_.c_str(), reason);
    failed_ = true;
  }
}

void RtspReconnect::Close(const char* reason) {
  observation_->accept_buffers.store(false, std::memory_order_relaxed);
  state_ = State::kClosing;
  g_printerr("[RTSP_INPUT_CLOSE] camera=%s reason=%s\n", camera_.c_str(), reason);
  ChangeState(GST_STATE_NULL);
}

bool RtspReconnect::CollectTransition(gint64 now) {
  if (!transition_.valid()) return true;
  if (transition_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
    if (!transition_overdue_ && now - transition_started_us_ >= kFirstFrameTimeout) {
      transition_overdue_ = true;
      if (state_ == State::kConnecting) failed_ = true;
      g_printerr("[RTSP_INPUT_TRANSITION_TIMEOUT] camera=%s state=%s\n",
                 camera_.c_str(), state_ == State::kClosing ? "closing" : "connecting");
    }
    return false;
  }

  const bool success = transition_.get();
  if (state_ == State::kConnecting) {
    if (!success) failed_ = true;
  } else if (state_ == State::kClosing) {
    if (!success) {
      state_ = State::kQuarantined;
      g_printerr("[RTSP_INPUT_QUARANTINED] camera=%s reason=null_transition_failed restart_required=1\n",
                 camera_.c_str());
      return true;
    }
    if (!enabled_) {
      MarkDisabled();
      return true;
    }
    state_ = State::kWaiting;
    retry_us_ = now + delay_seconds_ * G_TIME_SPAN_SECOND;
    g_printerr("[RTSP_RETRY_WAIT] camera=%s seconds=%u cleanup=null\n",
               camera_.c_str(), delay_seconds_);
    delay_seconds_ = NextDelay(delay_seconds_);
  }
  return true;
}

void RtspReconnect::Tick(gint64 now) {
  if (!CollectTransition(now)) return;
  if (state_ != State::kConnecting && state_ != State::kOnline) return;

  if (!enabled_) {
    Close("administrative_disable");
    return;
  }

  if (failed_ || observation_->eos.load(std::memory_order_relaxed)) {
    Close(failed_ ? "source_error" : "source_eos");
    return;
  }
  const auto frame = observation_->frame_us.load(std::memory_order_relaxed);
  if (state_ == State::kConnecting) {
    if (frame) {
      state_ = State::kOnline;
      online_us_ = now;
      g_printerr("[RTSP_INPUT_ONLINE] camera=%s retry=%d\n", camera_.c_str(), retry_);
    } else if (now - started_us_ >= kFirstFrameTimeout) {
      Close("first_frame_timeout");
    }
    return;
  }

  const auto packet = observation_->packet_us.load(std::memory_order_relaxed);
  if (now - packet >= kPacketTimeout) {
    Close("packet_timeout");
    return;
  }
  if (now - frame >= kPacketTimeout) {
    if (!decode_stalled_)
      g_printerr("[RTSP_INPUT_DECODE_STALLED] camera=%s packets=active\n", camera_.c_str());
    decode_stalled_ = true;
    online_us_ = now;
  } else {
    decode_stalled_ = false;
    if (now - online_us_ >= kStableInterval) delay_seconds_ = 1;
  }
}

bool RtspReconnect::RetryDue(gint64 now) const {
  return enabled_ && state_ == State::kWaiting && now >= retry_us_;
}

bool RtspReconnect::RetryInProgress() const {
  return retry_ &&
      (state_ == State::kConnecting || state_ == State::kClosing);
}

void RtspReconnect::Stop() {
  if (state_ == State::kIdle || state_ == State::kWaiting || state_ == State::kDisabled) return;
  // Collect an in-flight start/close before scheduling a second state change.
  shutdown_requested_ = state_ != State::kClosing;
  state_ = State::kStopping;
  if (!transition_.valid() && shutdown_requested_) {
    ChangeState(GST_STATE_NULL);
    shutdown_requested_ = false;
  }
}

void RtspReconnect::FinishStop() {
  bool clean = !transition_.valid() || transition_.get();
  if (shutdown_requested_) {
    ChangeState(GST_STATE_NULL);
    clean = transition_.get();
  }
  if (!clean)
    g_printerr("[RTSP_INPUT_STOP_INCOMPLETE] camera=%s\n", camera_.c_str());
  // Allow a final parent NULL transition (also covers earlier startup errors).
  gst_element_set_locked_state(bin_, FALSE);
}

}  // namespace aibox::pipeline
