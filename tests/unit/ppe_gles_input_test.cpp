#include "aibox/pipeline/PpeGlesInput.hpp"
#include "aibox/pipeline/PpeTracking.hpp"

#include "../../plugins/trackidoverlay/overlay_memory.hpp"
#include <gst/allocators/gstdmabuf.h>
#include <gst/check/gstharness.h>
#include <gst/video/video.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void Check(bool ok, const char* why) {
  if (!ok) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

// Run on a QTI board. Cross a flush/segment boundary repeatedly without
// disturbing production RTSP. Alternating levels expose stale cached images.
static void ExerciseGles() {
  auto* conv = gst_element_factory_make("qtimlvconverter", nullptr);
  Check(conv, "GLES converter");
  gst_util_set_object_arg(G_OBJECT(conv), "engine", "gles");
  gst_util_set_object_arg(G_OBJECT(conv), "image-disposition", "top-left");
  gst_util_set_object_arg(G_OBJECT(conv), "subpixel-layout", "reverse");
  gst_util_set_object_arg(G_OBJECT(conv), "mode", "image-batch-non-cumulative");
  auto* h = gst_harness_new_with_element(conv, "sink", "src");
  gst_object_unref(conv);
  gst_harness_set_sink_caps_str(h,
      "neural-network/tensors,type=UINT16,dimensions=<<1,640,640,3>>");
  gst_harness_set_src_caps_str(h,
      "video/x-raw,format=NV12,width=1920,height=1080,framerate=25/1,colorimetry=bt709");
  GstBuffer* frames[2]{};
  for (int i = 0; i < 300; ++i) {
    if (i && i % 25 == 0) {
      for (auto& f : frames) gst_clear_buffer(&f);
      Check(gst_harness_push_event(h, gst_event_new_flush_start()), "flush start");
      Check(gst_harness_push_event(h, gst_event_new_flush_stop(TRUE)), "flush stop");
      GstSegment segment;
      gst_segment_init(&segment, GST_FORMAT_TIME);
      Check(gst_harness_push_event(h, gst_event_new_segment(&segment)), "segment");
    }
    const int pitch = i % 2 ? 1920 : 2048;
    gsize offsets[4] = {0, 1088u * pitch};
    int strides[4] = {pitch, pitch};
    const bool white = i % 2;
    auto& in = frames[i % 2];
    if (!in) {
      in = gst_buffer_new();
      gst_buffer_append_memory(in, aibox::overlay::AllocateDmaMemory(offsets[1] + 544 * pitch));
      gst_buffer_add_video_meta_full(in, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12,
                                     1920, 1080, 2, offsets, strides);
      gst_buffer_memset(in, 0, white ? 235 : 16, offsets[1]);
      gst_buffer_memset(in, offsets[1], 128, 544 * pitch);
    }
    Check(gst_buffer_is_writable(in), "converter retained input");
    const GstClockTime pts = (i % 25) * (GST_SECOND / 25);
    GST_BUFFER_PTS(in) = pts;
    GST_BUFFER_DURATION(in) = GST_SECOND / 25;
    Check(gst_harness_push(h, gst_buffer_ref(in)) == GST_FLOW_OK, "submit GLES");
    GstBuffer* out = gst_harness_pull(h);
    Check(out && GST_BUFFER_PTS(out) == pts && gst_buffer_get_size(out) == 640 * 640 * 6,
          "GLES output layout or PTS");
    guint16 bgr[3]{};
    Check(gst_buffer_extract(out, (180 * 640 + 320) * 6, bgr, sizeof(bgr)) == sizeof(bgr),
          "read tensor");
    for (auto v : bgr) Check(white ? v > 60000 : v < 5000, "wrong frame after reuse");
    gst_buffer_unref(out);
    g_usleep(10000);
  }
  for (auto& f : frames) gst_clear_buffer(&f);
  gst_harness_teardown(h);
  std::puts("GLES OK: 300 tensors, 11 flushes, PTS and levels checked");
}

static void ExerciseOverlay() {
  using namespace aibox::pipeline;
  auto* h = gst_harness_new("qtivoverlay");
  Check(h && AttachTrackedGlesOverlay(h->element), "qtivoverlay staging");
  gst_harness_set_src_caps_str(h,
      "video/x-raw,format=NV12,width=1920,height=1080,framerate=25/1,colorimetry=bt709");
  guint64 sums[3]{};
  guint64 caption = 0;
  for (int i = 0; i < 90; ++i) {
    const int pitch = i % 2 ? 2048 : 1920;
    gsize offsets[4] = {16, 16 + 1088u * pitch};
    gint strides[4] = {pitch, pitch};
    auto* in = gst_buffer_new_allocate(nullptr, offsets[1] + pitch * 544, nullptr);
    gst_buffer_add_video_meta_full(in, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12,
                                   1920, 1080, 2, offsets, strides);
    gst_buffer_memset(in, 0, 128, gst_buffer_get_size(in));
    GST_BUFFER_PTS(in) = i * (GST_SECOND / 25);
    auto* roi = gst_buffer_add_video_region_of_interest_meta(in, "human", 160, 240, 330, 560);
    gst_video_region_of_interest_meta_add_param(roi, gst_structure_new("ObjectDetection",
        "color", G_TYPE_UINT, 0xff0000ffu, "confidence", G_TYPE_DOUBLE, 0.9, nullptr));
    gst_video_region_of_interest_meta_add_param(roi, gst_structure_new(kPpeTrackRoiParam,
        kPpeTrackIdField, G_TYPE_UINT, 999u,
        kBoxPersonIdField, G_TYPE_UINT64, guint64(i % 3 == 1 ? 123 : 0),
        kBoxTemporaryIdField, G_TYPE_UINT64, guint64(i % 3 ? 123 : 0), nullptr));
    gst_buffer_add_video_region_of_interest_meta(in, "bad", 2, 5, 0, 1);
    auto* narrow = gst_buffer_add_video_region_of_interest_meta(in, "human", 800, 500, 24, 60);
    gst_video_region_of_interest_meta_add_param(narrow, gst_structure_new("ObjectDetection",
        "color", G_TYPE_UINT, 0xff0000ffu, "confidence", G_TYPE_DOUBLE, 0.9, nullptr));
    gst_video_region_of_interest_meta_add_param(narrow, gst_structure_new(kPpeTrackRoiParam,
        kBoxTemporaryIdField, G_TYPE_UINT64, guint64(12345), nullptr));
    auto* out = gst_harness_push_and_pull(h, in);
    Check(out == in && GST_BUFFER_PTS(out) == i * (GST_SECOND / 25) &&
          gst_buffer_get_n_meta(out, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE) == 3 &&
          roi->roi_type == g_quark_from_static_string("human") &&
          !gst_structure_has_field(gst_video_region_of_interest_meta_get_param(
              roi, "ObjectDetection"), "tracking-id"), "original metadata");
    GstMapInfo map{};
    Check(gst_buffer_map(out, &map, GST_MAP_READ), "map output");
    guint64 sum = 0;
    guint64 above = 0;
    for (int y = 140; y < 240; ++y)
      for (int x = 100; x < 620; ++x) above += map.data[16 + y * pitch + x];
    if (!i) caption = above;
    Check(above == caption, "class caption must not include ID");
    Check(map.data[16 + 503 * pitch + 803] == 235 &&
          map.data[16 + 513 * pitch + 819] == 235 &&
          map.data[16 + 513 * pitch + 830] == 128, "T12345 wraps within narrow box");
    for (int y = 242; y < 272; ++y)
      for (int x = 162; x < 258; ++x) sum += map.data[16 + y * pitch + x];
    if (i % 3) {
      const auto* row = map.data + 16 + 243 * pitch;
      Check(row[171] == 235 && row[162] != 235, "white digit inside top left");
      Check(row[163] == (i % 3 == 1 ? 128 : 235), "formal 1 vs temporary T");
    }
    Check(map.data[0] == 128 && map.data[offsets[1]-1] == 128 &&
          map.data[16 + 400 * pitch + 160] != 128, "box and padding");
    gst_buffer_unmap(out, &map);
    if (i < 3) sums[i] = sum;
    else Check(sum == sums[i % 3], "caption stability across slot reuse");
    gst_buffer_unref(out);
  }
  Check(sums[0] != sums[1] && sums[1] != sums[2] && sums[0] != sums[2], "ID captions");
  gst_harness_teardown(h);
  std::puts("qtivoverlay OK: 90 frames, boxes, confirmed and temporary labels, original metadata");
}

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  if (access("/dev/dma_heap/system", R_OK) && access("/dev/dma_heap/qcom,system", R_OK))
    return 77;
  if (argc == 2 && std::strcmp(argv[1], "--overlay") == 0) {
    ExerciseOverlay();
    return 0;
  }
  Check(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--gles") == 0), "expected --gles or --overlay");
  auto* factory = gst_element_factory_find("qtimlvconverter");
  if (!factory) return 77;
  gst_object_unref(factory);
  ExerciseGles();
  return 0;
}
