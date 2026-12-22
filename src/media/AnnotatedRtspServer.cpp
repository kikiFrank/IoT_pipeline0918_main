#include "aibox/common/CodecProfile.hpp"
// ===================================================================
// AnnotatedRtspServer — in-process RTSP publication of the per-camera
// annotated H.264/H.265 stream (tee_webrtc_<cam>), consumed by MediaMTX and
// other local consumers. See the header for the lifecycle contract.
// ===================================================================

#include "aibox/media/AnnotatedRtspServer.hpp"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/rtsp-server/rtsp-server.h>
#include <gst/video/video-event.h>

#include "aibox/media/KeyframePolicy.hpp"
#include "aibox/media/PreviewPacer.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aibox::media {

namespace {

// Pre-appsink branch queue: bounded + leaky(downstream) so one slow RTSP
// client can never back-pressure the shared encode tee.
constexpr guint kBranchQueueDefault = 30;
constexpr guint kAppsinkMaxBuffers  = 8;

bool PacePreview() {
  static const bool enabled = g_strcmp0(g_getenv("AIBOX_REID_PREVIEW_PACING"), "1") == 0;
  return enabled;
}

// Requests are per encoder; recovery state is per RTSP session.
struct KeyframeSource {
  KeyframeSource(GstPad* pad, std::string camera, bool hevc)
      : upstream(GST_PAD(gst_object_ref(pad))), cam(std::move(camera)), h265(hevc) {}
  ~KeyframeSource() { gst_object_unref(upstream); }

  using Reason = KeyframePolicy::Reason;
  void Queue(Reason why) {
    std::lock_guard<std::mutex> lock(mu);
    policy.Queue(why);
  }
  void Observe() {
    std::lock_guard<std::mutex> lock(mu);
    policy.Observe(g_get_monotonic_time());
  }
  void Tick(bool reading) {
    const auto now = g_get_monotonic_time();
    Reason why;
    {
      std::lock_guard<std::mutex> lock(mu);
      why = policy.Take(now, reading);
    }
    if (why == Reason::None) return;
    const gboolean accepted = gst_pad_send_event(upstream,
        gst_video_event_new_upstream_force_key_unit(GST_CLOCK_TIME_NONE, TRUE, ++sequence));
    if (why != Reason::Interval || !accepted) {
      const char* reason = why == Reason::Connected ? "connected" : why == Reason::Pli ?
          "pli" : why == Reason::Join ? "join" : "interval";
      fprintf(stderr, "[annotated-rtsp] %s keyframe request accepted=%d reason=%s at_us=%" G_GINT64_FORMAT "\n",
              cam.c_str(), accepted, reason, now);
    }
  }

  GstPad* upstream;
  std::string cam;
  bool h265;
  std::mutex mu;
  KeyframePolicy policy;
  guint sequence = 0;
};

struct ClientRecovery {
  std::shared_ptr<KeyframeSource> source;
  PreviewPacer pacer{};
  gint64 waiting_since = g_get_monotonic_time();
  guint skipped = 0;
};

// The mount negotiates Annex B, access-unit aligned. Headers alone cannot
// restart a decoder. Accept H.264 IDR or H.265 BLA/IDR/CRA pictures.
bool IsRandomAccess(GstBuffer* buffer, bool h265) {
  if (GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DELTA_UNIT)) return false;
  GstMapInfo m{};
  if (!gst_buffer_map(buffer, &m, GST_MAP_READ)) return false;
  bool found = false;
  for (gsize i = 0; i + 3 < m.size; ++i) {
    if (m.data[i] || m.data[i + 1] || m.data[i + 2] != 1) continue;
    const guint type = h265 ? (m.data[i + 3] >> 1) & 63 : m.data[i + 3] & 31;
    if (h265 ? (type >= 16 && type <= 21) : type == 5) {
      found = true;
      break;
    }
  }
  gst_buffer_unmap(buffer, &m);
  return found;
}

GstPadProbeReturn RecoverClient(GstPad*, GstPadProbeInfo* info, gpointer user) {
  auto& client = *static_cast<ClientRecovery*>(user);
  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  const auto send = [&]() {
    if (PacePreview()) {
      buffer = gst_buffer_make_writable(buffer);
      GST_PAD_PROBE_INFO_DATA(info) = buffer;
      const auto pts = client.pacer.Next(GST_BUFFER_PTS(buffer) / GST_USECOND);
      GST_BUFFER_PTS(buffer) = GST_BUFFER_DTS(buffer) = pts * GST_USECOND;
      GST_BUFFER_DURATION(buffer) = GST_CLOCK_TIME_NONE;
    }
    return GST_PAD_PROBE_OK;
  };
  if (!client.waiting_since && !GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DISCONT))
    return send();
  const gint64 now = g_get_monotonic_time();
  if (!client.waiting_since) client.waiting_since = now;
  if (!IsRandomAccess(buffer, client.source->h265)) {
    ++client.skipped;
    client.source->Queue(KeyframePolicy::Reason::Join);
    return GST_PAD_PROBE_DROP;
  }
  buffer = gst_buffer_make_writable(buffer);
  GST_PAD_PROBE_INFO_DATA(info) = buffer;
  GST_BUFFER_FLAG_SET(buffer, GST_BUFFER_FLAG_DISCONT);
  fprintf(stderr, "[annotated-rtsp] %s random access sent wait_ms=%" G_GINT64_FORMAT
          " skipped=%u at_us=%" G_GINT64_FORMAT "\n", client.source->cam.c_str(),
          (now - client.waiting_since) / 1000, client.skipped, now);
  client.waiting_since = 0;
  client.skipped = 0;
  return send();
}

// Per-camera feed: one branch (tee_webrtc src pad -> queue -> appsink) plus
// the fan-out state shared with the RTSP media (client) pipelines.
struct CameraFeed {
  std::string cam;
  GstElement* tee     = nullptr;  // owned ref (tee_webrtc_<cam>)
  GstElement* queue   = nullptr;  // pipeline child (borrowed)
  GstElement* appsink = nullptr;  // pipeline child (borrowed)
  GstPad*     tee_pad = nullptr;  // owned ref (requested tee src pad)

  // One entry per RTSP client appsrc. Output timestamps are rebased to the
  // client's own first sample: a live appsrc paces buffers on PTS vs. its
  // pipeline running time, so pushing mid-stream PTS verbatim would stall the
  // client for the whole stream offset (~seconds) before the first frame.
  struct LiveClient {
    GstElement* src = nullptr;  // owned ref (this entry's own reference)
    GstClockTime base_pts = GST_CLOCK_TIME_NONE;
  };
  std::mutex mu;
  std::vector<LiveClient> live_appsrcs;
  std::shared_ptr<KeyframeSource> keyframes;

  guint64 pushed  = 0;
  guint64 dropped = 0;
};

// One per RTSP client media. Holds its OWN reference on the client's appsrc
// (one reference per owner: the fan-out list holds another) until the media is
// unprepared (or finalized, whichever comes first).
struct UnprepareCtx {
  CameraFeed* feed = nullptr;
  GstElement* appsrc = nullptr;  // ctx-owned ref until released
  bool released = false;
};

void ReleaseAppsrc(UnprepareCtx* ctx) {
  if (ctx->released) return;
  ctx->released = true;
  if (ctx->feed) {
    std::lock_guard<std::mutex> lk(ctx->feed->mu);
    auto& v = ctx->feed->live_appsrcs;
    for (auto it = v.begin(); it != v.end(); ++it) {
      if (it->src == ctx->appsrc) {
        gst_object_unref(it->src);  // release the list entry's own reference
        v.erase(it);
        break;
      }
    }
  }
  if (ctx->appsrc) {
    gst_object_unref(ctx->appsrc);  // release ctx's own reference
    ctx->appsrc = nullptr;
  }
}

void OnUnprepareCtxDestroy(gpointer data, GClosure*) {
  auto* ctx = static_cast<UnprepareCtx*>(data);
  ReleaseAppsrc(ctx);  // no-op when "unprepared" already ran
  delete ctx;
}

void OnMediaUnprepared(GstRTSPMedia* /*media*/, gpointer user) {
  ReleaseAppsrc(static_cast<UnprepareCtx*>(user));
}

// Install the recovery gate before exposing the new appsrc to the producer.
void OnMediaConfigure(GstRTSPMediaFactory* /*factory*/, GstRTSPMedia* media,
                      gpointer user) {
  auto* feed = static_cast<CameraFeed*>(user);

  GstElement* element = gst_rtsp_media_get_element(media);  // transfer full
  if (!element) return;
  GstElement* src = gst_bin_get_by_name(GST_BIN(element), "src");  // full ref
  gst_object_unref(element);
  if (!src) {
    fprintf(stderr, "[annotated-rtsp] %s: media has no appsrc\n",
            feed->cam.c_str());
    return;
  }

  GstPad* out = gst_element_get_static_pad(src, "src");
  gst_pad_add_probe(out, GST_PAD_PROBE_TYPE_BUFFER, RecoverClient,
                    new ClientRecovery{feed->keyframes},
                    [](gpointer p) { delete static_cast<ClientRecovery*>(p); });
  gst_object_unref(out);
  {
    std::lock_guard<std::mutex> lk(feed->mu);
    CameraFeed::LiveClient lc;
    lc.src = src;
    feed->live_appsrcs.push_back(lc);
  }

  // ctx holds its own reference: exactly one owner per reference.
  auto* ctx = new UnprepareCtx{feed, GST_ELEMENT(gst_object_ref(src)), false};
  g_signal_connect_data(G_OBJECT(media), "unprepared",
                        G_CALLBACK(OnMediaUnprepared), ctx,
                        (GClosureNotify)OnUnprepareCtxDestroy, (GConnectFlags)0);

  fprintf(stderr, "[annotated-rtsp] %s: client media configured\n",
          feed->cam.c_str());
}

GstFlowReturn OnNewSample(GstAppSink* sink, gpointer user) {
  auto* feed = static_cast<CameraFeed*>(user);
  GstSample* sample = gst_app_sink_pull_sample(sink);
  if (!sample) return GST_FLOW_ERROR;
  GstBuffer* buf = gst_sample_get_buffer(sample);
  if (buf) {
    if (IsRandomAccess(buf, feed->keyframes->h265)) feed->keyframes->Observe();
    // Prepare (under the lock) then push (outside the lock, CP.22).
    std::vector<std::pair<GstElement*, GstBuffer*>> pushes;  // (owned ref, owned buf)
    {
      std::lock_guard<std::mutex> lk(feed->mu);
      const GstClockTime pts =
          GST_BUFFER_PTS_IS_VALID(buf) ? GST_BUFFER_PTS(buf)
                                       : GST_CLOCK_TIME_NONE;
      // Never retain hardware encoder buffers in the playout reserve.
      // Copy the compressed access unit just once for all paced viewers.
      GstBuffer* payload = nullptr;
      if (PacePreview() && !feed->live_appsrcs.empty()) {
        const gsize size = gst_buffer_get_size(buf);
        gpointer bytes = g_malloc(size);
        if (gst_buffer_extract(buf, 0, bytes, size) == size && size) {
          payload = gst_buffer_new_wrapped(bytes, size);
          gst_buffer_copy_into(payload, buf, GST_BUFFER_COPY_FLAGS, 0, -1);
          GST_BUFFER_PTS(payload) = g_get_monotonic_time() * GST_USECOND;
        } else {
          g_free(bytes);
          feed->keyframes->Queue(KeyframePolicy::Reason::Join);
        }
      }
      for (auto& lc : feed->live_appsrcs) {
        if (PacePreview() && !payload) break;
        GstBuffer* copy = payload ? gst_buffer_ref(payload) : gst_buffer_make_writable(gst_buffer_ref(buf));
        if (!payload && pts != GST_CLOCK_TIME_NONE) {
          if (lc.base_pts == GST_CLOCK_TIME_NONE || pts < lc.base_pts) {
            // First sample for this client, or the upstream clock jumped
            // backwards (decoder/stream restart): re-base, so the unsigned
            // subtraction can never underflow into a huge future timestamp.
            lc.base_pts = pts;
          }
          GST_BUFFER_PTS(copy) = pts - lc.base_pts;
          if (GST_BUFFER_DTS_IS_VALID(copy) &&
              GST_BUFFER_DTS(copy) >= lc.base_pts)
            GST_BUFFER_DTS(copy) = GST_BUFFER_DTS(copy) - lc.base_pts;
          else if (GST_BUFFER_DTS_IS_VALID(copy))
            GST_BUFFER_DTS(copy) = GST_BUFFER_PTS(copy);
        }
        pushes.emplace_back(GST_ELEMENT(gst_object_ref(lc.src)), copy);
      }
      if (payload) gst_buffer_unref(payload);
    }
    for (auto& p : pushes) {
      // push_buffer() takes ownership of the buffer ref, success or not.
      GstFlowReturn r = gst_app_src_push_buffer(GST_APP_SRC(p.first), p.second);
      if (r != GST_FLOW_OK) feed->dropped++;
      else                   feed->pushed++;
      gst_object_unref(p.first);  // the temporary client ref
    }
  }
  gst_sample_unref(sample);
  return GST_FLOW_OK;
}

GstRTSPFilterResult CloseClientCb(GstRTSPServer* /*server*/,
                                  GstRTSPClient* client, gpointer /*user*/) {
  gst_rtsp_client_close(client);
  return GST_RTSP_FILTER_KEEP;  // closed now; keep iterating over the rest
}

}  // namespace

// ---------------------------------------------------------------------------
// Impl (kept out of the header)
// ---------------------------------------------------------------------------
struct AnnotatedRtspServer::Impl {
  Options        options;
  bool           running          = false;
  GstElement*    pipeline         = nullptr;  // borrowed (pipeline owns it)
  GstRTSPServer* server           = nullptr;  // owned ref
  guint          server_source_id = 0;        // gst_rtsp_server_attach() id
  std::unordered_map<std::string, std::unique_ptr<CameraFeed>> feeds;

  int feedback_fd = -1;
  guint timer = 0;

  // Same main context as the RTSP server. Never block a streaming pad on I/O.
  void StartFeedback() {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(18556);
    feedback_fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (feedback_fd < 0 || bind(feedback_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr))) {
      if (feedback_fd >= 0) close(feedback_fd);
      feedback_fd = -1;
      fprintf(stderr, "[annotated-rtsp] feedback unavailable; using timed IDR only\n");
    }
    timer = g_timeout_add(40, [](gpointer data) -> gboolean {
      static_cast<Impl*>(data)->Tick();
      return G_SOURCE_CONTINUE;
    }, this);
  }

  void Tick() {
    for (int i = 0; feedback_fd >= 0 && i < 64; ++i) {
      char packet[128];
      const auto n = recv(feedback_fd, packet, sizeof(packet), MSG_TRUNC);
      if (n < 0) break;
      if (n < 2 || n > static_cast<ssize_t>(sizeof(packet)) ||
          (packet[0] != 'C' && packet[0] != 'P')) continue;
      auto it = feeds.find(std::string(packet + 1, n - 1));
      if (it != feeds.end()) it->second->keyframes->Queue(
          packet[0] == 'C' ? KeyframePolicy::Reason::Connected : KeyframePolicy::Reason::Pli);
    }
    for (auto& entry : feeds) {
      auto& feed = *entry.second;
      bool reading;
      {
        std::lock_guard<std::mutex> lock(feed.mu);
        reading = !feed.live_appsrcs.empty();
      }
      feed.keyframes->Tick(reading);
    }
  }
};

AnnotatedRtspServer::AnnotatedRtspServer() : impl_(std::make_unique<Impl>()) {}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

AnnotatedRtspServer::~AnnotatedRtspServer() { Stop(); }

bool AnnotatedRtspServer::IsRunning() const {
  return impl_ && impl_->running;
}

pipeline::Status AnnotatedRtspServer::Start(GstElement* pipeline,
                                            pipeline::RuntimeRegistry* registry,
                                            const Options& options) {
  Impl& self = *impl_;
  if (self.running)
    return pipeline::Status::Error("ARTSP_ALREADY_RUNNING", "already running");
  if (!pipeline || !registry)
    return pipeline::Status::Error("ARTSP_BAD_ARGS", "pipeline/registry is null");

  for (const auto& entry : registry->webrtc_tee_by_camera) {
    const auto codec = registry->annotated_codec_by_camera.find(entry.first);
    if (codec == registry->annotated_codec_by_camera.end() ||
        !pipeline::GetCodecProfile(codec->second))
      return pipeline::Status::Error("ARTSP_CODEC_UNKNOWN", entry.first);
  }

  self.options  = options;
  self.pipeline = pipeline;

  GstRTSPServer* server = gst_rtsp_server_new();
  if (!server)
    return pipeline::Status::Error("ARTSP_SERVER_FAILED", "gst_rtsp_server_new failed");
  g_object_set(server, "address", self.options.bind_address.c_str(), nullptr);
  const std::string port_str = std::to_string(self.options.port);
  g_object_set(server, "service", port_str.c_str(), nullptr);

  GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(server);
  if (!mounts) {
    gst_object_unref(server);
    return pipeline::Status::Error("ARTSP_MOUNTS_FAILED", "no mount points");
  }

  const guint queue_buffers = self.options.queue_buffers > 0
                                  ? static_cast<guint>(self.options.queue_buffers)
                                  : kBranchQueueDefault;

  for (const auto& entry : registry->webrtc_tee_by_camera) {
    const pipeline::CameraId& cam = entry.first;
    GstElement* tee = entry.second;
    if (!tee) continue;
    const auto* profile = pipeline::GetCodecProfile(
        registry->annotated_codec_by_camera.at(cam));

    auto feed      = std::make_unique<CameraFeed>();
    feed->cam      = cam;
    feed->tee      = GST_ELEMENT(gst_object_ref(tee));

    const std::string qname  = "q_artsp_"  + cam;
    const std::string asname = "as_artsp_" + cam;
    GstElement* q  = gst_element_factory_make("queue", qname.c_str());
    GstElement* as = gst_element_factory_make("appsink", asname.c_str());
    if (!q || !as) {
      if (q) gst_object_unref(q);
      if (as) gst_object_unref(as);
      gst_object_unref(mounts);
      gst_object_unref(server);
      gst_object_unref(feed->tee);
      return pipeline::Status::Error("ARTSP_ELEM_FAILED",
                                     cam + ": queue/appsink make failed");
    }
    g_object_set(q, "max-size-buffers", queue_buffers, "max-size-bytes", (guint)0,
                 "max-size-time", (guint64)0, "leaky", 2 /*downstream*/, nullptr);
    g_object_set(as, "emit-signals", TRUE, "sync", FALSE, "async", FALSE,
                 "max-buffers", static_cast<guint>(kAppsinkMaxBuffers),
                 "drop", FALSE, nullptr);

    gst_bin_add_many(GST_BIN(self.pipeline), q, as, nullptr);
    feed->queue   = q;
    feed->appsink = as;
    g_signal_connect(as, "new-sample", G_CALLBACK(OnNewSample), feed.get());

    if (!gst_element_link(q, as)) {
      gst_bin_remove(GST_BIN(self.pipeline), q);
      gst_bin_remove(GST_BIN(self.pipeline), as);
      gst_object_unref(feed->tee);
      gst_object_unref(mounts);
      gst_object_unref(server);
      return pipeline::Status::Error("ARTSP_LINK_FAILED", cam + ": queue->appsink");
    }

    GstPad* tee_pad = gst_element_request_pad_simple(tee, "src_%u");
    GstPad* q_sink  = tee_pad ? gst_element_get_static_pad(q, "sink") : nullptr;
    if (!tee_pad || !q_sink || gst_pad_link(tee_pad, q_sink) != GST_PAD_LINK_OK) {
      if (q_sink) gst_object_unref(q_sink);
      if (tee_pad) {
        gst_element_release_request_pad(tee, tee_pad);
        gst_object_unref(tee_pad);
      }
      gst_bin_remove(GST_BIN(self.pipeline), q);
      gst_bin_remove(GST_BIN(self.pipeline), as);
      gst_object_unref(feed->tee);
      gst_object_unref(mounts);
      gst_object_unref(server);
      return pipeline::Status::Error("ARTSP_LINK_FAILED", cam + ": tee->queue");
    }
    gst_object_unref(q_sink);
    feed->tee_pad = tee_pad;  // owned

    feed->keyframes = std::make_shared<KeyframeSource>(tee_pad, cam,
        registry->annotated_codec_by_camera.at(cam) == pipeline::CodecType::kH265);

    gst_element_sync_state_with_parent(q);
    gst_element_sync_state_with_parent(as);

    // RTSP media factory: one media per client (not shared). The launch
    // pipeline pulls from our fan-out appsrc; H.264/H.265 byte-stream AU in,
    // RTP/H.264 or RTP/H.265 out on pay0.
    GstRTSPMediaFactory* factory = gst_rtsp_media_factory_new();
    const std::string launch = std::string("( appsrc name=src is-live=true format=time caps=") +
        profile->caps_name + ",stream-format=byte-stream,alignment=au " +
        (PacePreview() ? "max-buffers=32 max-bytes=4194304 max-time=0 leaky-type=downstream ! clocksync sync-to-first=true ! "
                       : "max-buffers=8 max-bytes=4194304 max-time=0 leaky-type=downstream ! ") + profile->parse +
        " config-interval=-1 ! " + profile->rtp_pay + " name=pay0 pt=96 )";
    gst_rtsp_media_factory_set_launch(factory, launch.c_str());
    gst_rtsp_media_factory_set_shared(factory, FALSE);
    g_signal_connect(factory, "media-configure", G_CALLBACK(OnMediaConfigure),
                     feed.get());
    const std::string path = self.options.mount_prefix + cam;
    gst_rtsp_mount_points_add_factory(mounts, path.c_str(), factory);  // takes the ref

    fprintf(stderr, "[annotated-rtsp] %s codec=%s mounted at rtsp://%s:%d%s\n",
            cam.c_str(), profile->name, self.options.bind_address.c_str(), self.options.port,
            path.c_str());
    self.feeds.emplace(cam, std::move(feed));
  }

  gst_object_unref(mounts);

  if (self.feeds.empty()) {
    gst_object_unref(server);
    return pipeline::Status::Error(
        "ARTSP_NO_FEEDS",
        "no tee_webrtc_<cam> in registry (annotated mode needs static encode chains)");
  }

  self.server = server;
  // Serve on the process' default GMainContext: the main run loop already
  // iterates it, so no second loop/thread is created (by design).
  self.server_source_id = gst_rtsp_server_attach(self.server, nullptr);
  if (self.server_source_id == 0) {
    Stop();  // unwind feeds + server
    return pipeline::Status::Error("ARTSP_ATTACH_FAILED",
                                   "gst_rtsp_server_attach returned 0");
  }
  self.StartFeedback();
  self.running = true;
  fprintf(stderr,
          "[annotated-rtsp] server up: %zu camera(s) on rtsp://%s:%s%s<camera_id>\n",
          self.feeds.size(), self.options.bind_address.c_str(), port_str.c_str(),
          self.options.mount_prefix.c_str());
  return pipeline::Status::Ok();
}

void AnnotatedRtspServer::Stop() {
  if (!impl_) return;
  Impl& self = *impl_;
  if (!self.running && !self.server && self.feeds.empty()) return;

  if (self.timer) g_source_remove(self.timer);
  self.timer = 0;
  if (self.feedback_fd >= 0) close(self.feedback_fd);
  self.feedback_fd = -1;
  // 1) Stop serving: close live clients, unpublish mount points, detach the
  //    server sources from the GMainContext, then drop the last server ref.
  if (self.server) {
    gst_rtsp_server_client_filter(self.server, CloseClientCb, nullptr);
    GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(self.server);
    if (mounts) {
      for (const auto& e : self.feeds) {
        const std::string path = self.options.mount_prefix + e.first;
        gst_rtsp_mount_points_remove_factory(mounts, path.c_str());
      }
      gst_object_unref(mounts);
    }
    if (self.server_source_id) {
      g_source_remove(self.server_source_id);
      self.server_source_id = 0;
    }
    gst_object_unref(self.server);
    self.server = nullptr;
  }

  // 2) Unload the per-camera branches (tee pad released last). This runs on
  //    the main thread after the run loop exited, with all media factories
  //    gone, so no callback can fire concurrently here.
  for (auto& e : self.feeds) {
    CameraFeed& f = *e.second;
    {
      std::lock_guard<std::mutex> lk(f.mu);
      // Release the list's references. A client whose media never went
      // through "unprepared" keeps its ctx-owned reference; that one is
      // released by ReleaseAppsrc if the signal still fires, or bounded-leaks
      // at process exit otherwise (never a double-unref).
      for (auto& lc : f.live_appsrcs) gst_object_unref(lc.src);
      f.live_appsrcs.clear();
    }
    if (f.appsink) {
      g_signal_handlers_disconnect_by_func(f.appsink, (gpointer)OnNewSample, &f);
    }
    if (f.tee_pad) {
      GstPad* peer = gst_pad_get_peer(f.tee_pad);
      if (peer) {
        gst_pad_unlink(f.tee_pad, peer);
        gst_object_unref(peer);
      }
    }
    auto bounded_remove = [&self](GstElement* el) {
      if (!el) return;
      gst_element_set_locked_state(el, TRUE);
      gst_element_set_state(el, GST_STATE_NULL);
      gst_element_get_state(el, nullptr, nullptr, 200 * GST_MSECOND);
      if (GST_OBJECT_PARENT(el) == GST_OBJECT(self.pipeline)) {
        gst_bin_remove(GST_BIN(self.pipeline), el);
      } else {
        gst_object_unref(el);
      }
    };
    bounded_remove(f.appsink);
    bounded_remove(f.queue);
    if (f.tee_pad) {
      if (f.tee) gst_element_release_request_pad(f.tee, f.tee_pad);
      gst_object_unref(f.tee_pad);
      f.tee_pad = nullptr;
    }
    if (f.tee) {
      gst_object_unref(f.tee);
      f.tee = nullptr;
    }
    fprintf(stderr,
            "[annotated-rtsp] %s stopped (pushed=%" G_GUINT64_FORMAT
            " dropped=%" G_GUINT64_FORMAT ")\n",
            f.cam.c_str(), f.pushed, f.dropped);
  }
  self.feeds.clear();
  self.running  = false;
  self.pipeline = nullptr;
}

}  // namespace aibox::media
