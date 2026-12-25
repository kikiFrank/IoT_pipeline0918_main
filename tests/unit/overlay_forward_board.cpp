// Standalone 165 test, using the real DMA heap. No decoder, GPU or camera required.
#include "../../src/pipeline/PpeGlesInput.cpp"
#include "../../plugins/qtifaceinfer/gst_plugin/gstfacedetectionmeta.h"
#include <cassert>
#include <cstdio>

int main(int argc, char** argv) {
  using namespace aibox::pipeline;
  gst_init(&argc, &argv);
  g_setenv("AIBOX_OVERLAY_FORWARD", "1", TRUE);
  auto* pad = gst_pad_new("input", GST_PAD_SRC);
  assert(gst_pad_set_active(pad, TRUE));
  Input in;
  const bool early = g_getenv("AIBOX_TEST_EARLY") != nullptr;
  for (auto width : {640u, 652u, 1920u}) {
    const guint height = width == 1920 ? 1080 : 360;
    auto* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "NV12",
                                   "width", G_TYPE_INT, int(width), "height", G_TYPE_INT, int(height), nullptr);
    assert(gst_pad_set_caps(pad, caps));
    gst_caps_unref(caps);
    std::vector<GstBuffer*> held;
    for (unsigned n = 0; n < kOutputSlots + 2; ++n) {
      auto* src = gst_buffer_new();
      gst_buffer_append_memory(src, aibox::overlay::AllocateDmaMemory(width * height * 3 / 2));
      gst_buffer_memset(src, 0, 80+n, gst_buffer_get_size(src));
      gst_buffer_add_video_meta(src, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_NV12, width, height);
      GST_BUFFER_PTS(src) = n*GST_SECOND;
      GST_BUFFER_DTS(src) = n*GST_SECOND;
      GST_BUFFER_OFFSET(src) = n;
      assert(gst_buffer_add_aibox_frame_meta(src, "cam-test", n, "a", "g", 0, GST_BUFFER_PTS(src)));
      auto* status = gst_buffer_add_face_result_state_meta(src);
      status->applied_video_frame_id = n;
      status->result_status = FACE_RESULT_STATE_VALID_FACES;
      auto* det = gst_buffer_add_face_detection_meta(src);
      det->n_faces = 1;
      det->faces[0].score = .75f;
      for (int i = 0; i < 61; ++i) {
        auto* roi = gst_buffer_add_video_region_of_interest_meta(src, "human", 20, 20, 90, 120);
        gst_video_region_of_interest_meta_add_param(roi,
            gst_structure_new("ObjectDetection", "color", G_TYPE_UINT, 255u, nullptr));
        gst_video_region_of_interest_meta_add_param(roi,
            gst_structure_new(kPpeTrackRoiParam, kBoxTemporaryIdField, G_TYPE_UINT64, guint64(72), nullptr));
      }
      auto* slot = in.Copy(pad, src, early);
      if (n == kOutputSlots) {
        assert(!slot);
        gst_buffer_unref(held.back());
        held.pop_back();
        gst_buffer_unref(src);
        continue;
      }
      if (early && slot) {
        gst_mini_object_set_qdata(GST_MINI_OBJECT(slot), EarlyKey(), in.render_memory, nullptr);
        RenderEarly(slot, true);
      }
      assert(slot && gst_buffer_get_n_meta(slot, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE) == 50);
      auto* mem = gst_buffer_peek_memory(slot, 0);
      if (early) RenderEarly(slot, false);
      else in.Publish(src, slot);
      assert(gst_buffer_peek_memory(slot, 0) == mem);
      assert(gst_buffer_get_face_result_state_meta(slot)->applied_video_frame_id == n);
      assert(gst_buffer_get_face_detection_meta(slot)->faces[0].score == .75f);
      assert(gst_buffer_get_n_meta(slot, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE) == 61);
      assert(gst_buffer_get_n_meta(slot, GST_VIDEO_META_API_TYPE) == 1);
      assert(gst_buffer_get_video_meta(slot)->offset[1] == in.uv);
      // Independent reference, using only source pixels and the ID renderer.
      GstMapInfo original{};
      assert(gst_buffer_map(src, &original, GST_MAP_READWRITE));
      DrawIds(src, original.data, width, width, height);
      gst_buffer_unmap(src, &original);
      GstMapInfo a{}, b{};
      assert(gst_buffer_map(src, &a, GST_MAP_READ) && gst_buffer_map(slot, &b, GST_MAP_READ));
      for (guint y = 0; y < height * 3 / 2; ++y) {
        auto off = y < height ? y * in.pitch : in.uv + (y-height)*in.pitch;
        assert(!std::memcmp(a.data + width*y, b.data + off, width));
      }
      gst_buffer_unmap(src, &a);
      gst_buffer_unmap(slot, &b);
      gst_buffer_unref(src);
      held.push_back(slot);
    }
    for (auto* b : held) gst_buffer_unref(b);
    std::printf("PASS %u x %u: NV12, ID, ROI 50/61, face state, DONTWAIT, reuse\n",width,height);
  }
  gst_pad_set_active(pad, FALSE);
  gst_object_unref(pad);
}
