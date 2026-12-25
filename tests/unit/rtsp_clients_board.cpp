// Board-only integration test. No camera input, no changes to live media.
// Compile with -ffunction-sections -Wl,--gc-sections and supply one Annex-B IDR.
// Inject faults only into the second reader's appsrc, behind the encode tee.
#include "../../src/media/AnnotatedRtspServer.cpp"
#include <fstream>
#include <iterator>

namespace aibox::media {
struct Fixture {
  CameraFeed feed;
  std::vector<char> idr;
  int ticks = 0;
  Stats target;
  GMainLoop* loop;
};
gboolean Produce(gpointer data) {
  auto& f = *static_cast<Fixture*>(data);
  if (++f.ticks >= 240) {
    g_main_loop_quit(f.loop);
    return G_SOURCE_REMOVE;
  }
  std::vector<CameraFeed::LiveClient> peers;
  {
    std::lock_guard<std::mutex> l(f.feed.mu);
    peers = f.feed.live_appsrcs;
    for (auto& p : peers) gst_object_ref(p.src);
  }
  if (!f.target && peers.size() >= 2) f.target = peers.back().stats;
  for (auto& p : peers) {
    const auto n = p.stats->submitted++;
    const bool bad = p.stats == f.target;
    auto* b = gst_buffer_new_allocate(nullptr, f.idr.size(), nullptr);
    gst_buffer_fill(b, 0, f.idr.data(), f.idr.size());
    GST_BUFFER_OFFSET(b) = n;
    GST_BUFFER_PTS(b) = GST_BUFFER_DTS(b) = (n == 15 ? 3 : n) * GST_SECOND / 10;
    if (bad && n >= 40) GST_BUFFER_FLAG_SET(b, GST_BUFFER_FLAG_CORRUPTED);
    gst_app_src_push_buffer(GST_APP_SRC(p.src), b);
    gst_object_unref(p.src);
  }
  if (f.ticks % 20 == 0) SampleClients(f.feed, g_get_monotonic_time());
  return G_SOURCE_CONTINUE;
}
int Test(const char* file) {
  Fixture f;
  std::ifstream input(file, std::ios::binary);
  f.idr.assign(std::istreambuf_iterator<char>(input), {});
  if (f.idr.empty()) return 2;
  f.feed.cam = "test-only";
  GstPad* pad = gst_pad_new("dummy", GST_PAD_SRC);
  f.feed.keyframes = std::make_shared<KeyframeSource>(pad, f.feed.cam, false);
  gst_object_unref(pad);
  auto* server = gst_rtsp_server_new();
  gst_rtsp_server_set_address(server, "127.0.0.1");
  gst_rtsp_server_set_service(server, "19875");
  auto* mounts = gst_rtsp_server_get_mount_points(server);
  auto* factory = gst_rtsp_media_factory_new();
  gst_rtsp_media_factory_set_launch(factory, "( appsrc name=src is-live=true block=false format=time "
    "caps=video/x-h264,stream-format=byte-stream,alignment=au max-buffers=8 leaky-type=downstream "
    "! h264parse config-interval=-1 ! rtph264pay name=pay0 pt=96 )");
  g_signal_connect(factory, "media-configure", G_CALLBACK(OnMediaConfigure), &f.feed);
  gst_rtsp_mount_points_add_factory(mounts, "/health", factory);
  gst_object_unref(mounts);
  guint source = gst_rtsp_server_attach(server, nullptr);
  if (!source) return 3;
  f.loop = g_main_loop_new(nullptr, FALSE);
  g_timeout_add(100, Produce, &f);
  g_main_loop_run(f.loop);
  gst_rtsp_server_client_filter(server, CloseClientCb, nullptr);
  g_source_remove(source);
  gst_object_unref(server);
  g_main_loop_unref(f.loop);
  return f.target && f.target->closing && f.target->corrupt > 40 ? 0 : 1;
}
}  // namespace aibox::media
int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  return argc == 2 ? aibox::media::Test(argv[1]) : 2;
}
