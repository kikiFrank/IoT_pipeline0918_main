#include "aibox/pipeline/PpeTracking.hpp"
#include "gstaiboxframemeta.h"
#include "ppe-tracker-roi.h"

#include <gst/video/video.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace aibox::pipeline;

namespace {

void Check(bool condition, const char* message) {
  if (condition) return;
  std::fprintf(stderr, "PPE tracking test failed: %s\n", message);
  std::exit(1);
}

struct Observation {
  unsigned calls = 0;
  uint64_t epoch = 0;
  std::vector<PpeTrackedPerson> people;
  unsigned public_boxes = 0;
  guint public_id = 0;
};

GstFlowReturn Receive(GstPad* pad, GstObject*, GstBuffer* buffer) {
  auto& out = *static_cast<Observation*>(gst_pad_get_element_private(pad));
  gpointer state = nullptr;
  while (auto* meta = gst_buffer_iterate_meta_filtered(
             buffer, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE)) {
    auto* roi = reinterpret_cast<GstVideoRegionOfInterestMeta*>(meta);
    Check(roi->roi_type != g_quark_from_static_string(kPpeTrackerOnlyRoi),
          "private detection reached the public buffer");
    ++out.public_boxes;
    auto* track = gst_video_region_of_interest_meta_get_param(roi, kPpeTrackRoiParam);
    if (track) {
      Check(roi->x == 100 && roi->id == 7 &&
            gst_structure_get_uint(track, kPpeTrackIdField, &out.public_id),
            "the wrong ROI received a tracking ID");
    }
  }
  gst_buffer_unref(buffer);
  return GST_FLOW_OK;
}

void AddBox(GstBuffer* buffer, const char* label, guint x, double percent) {
  auto* roi = gst_buffer_add_video_region_of_interest_meta(buffer, label, x, 50, 80, 180);
  roi->id = x == 100 ? 7 : 4;
  gst_video_region_of_interest_meta_add_param(roi, gst_structure_new(
      "ObjectDetection", "confidence", G_TYPE_DOUBLE, percent, nullptr));
}

void Run(bool enabled) {
  auto* mux = gst_bin_new(nullptr);
  auto* source = gst_pad_new("src", GST_PAD_SRC);
  auto* sink = gst_pad_new("receive", GST_PAD_SINK);
  Observation out;
  gst_pad_set_element_private(sink, &out);
  gst_pad_set_chain_function(sink, Receive);
  Check(gst_element_add_pad(mux, source) && gst_pad_set_active(source, TRUE) &&
        gst_pad_set_active(sink, TRUE) && gst_pad_link(source, sink) == GST_PAD_LINK_OK,
        "set up pads");
  std::string error;
  PpeFrameCallback callback;
  if (enabled) {
    callback = [&](const std::string& camera, uint64_t frame_id, GstClockTime pts,
                   uint32_t width, uint32_t height, const std::vector<PpeTrackedPerson>& people,
                   GstBuffer* buffer, uint64_t epoch) {
      const auto* route = gst_buffer_get_aibox_frame_meta(buffer);
      Check(route && camera == route->camera_id && route->frame_id == frame_id &&
            pts == route->pts && width == 640 && height == 360 && epoch != 0,
            "callback must describe the current frame");
      ++out.calls;
      out.epoch = epoch;
      out.people = people;
    };
  }
  const bool attached = AttachPpeTracking(mux, {"A", "B"}, &error, callback, 8);
  Check(attached, error.c_str());
  auto* caps = gst_caps_from_string("video/x-raw,format=NV12,width=640,height=360,framerate=8/1");
  GstSegment segment;
  gst_segment_init(&segment, GST_FORMAT_TIME);
  Check(gst_pad_push_event(source, gst_event_new_stream_start("test")) &&
        gst_pad_push_event(source, gst_event_new_caps(caps)) &&
        gst_pad_push_event(source, gst_event_new_segment(&segment)), "stream start");
  gst_caps_unref(caps);

  auto push = [&](const char* camera, uint64_t id, double percent, bool extra = false) {
    out = {};
    auto* buffer = gst_buffer_new();
    GST_BUFFER_PTS(buffer) = id * GST_SECOND / 8;
    gst_buffer_add_aibox_frame_meta(buffer, camera, id, "ppe", "group", 0, GST_BUFFER_PTS(buffer));
    if (extra) {
      AddBox(buffer, kPpeTrackerOnlyRoi, 400, 15.0);
      AddBox(buffer, "head", 130, 95.0);
    }
    if (percent > 0)
      AddBox(buffer, percent >= 70 ? "gesture" : kPpeTrackerOnlyRoi, 100, percent);
    // Simulate another branch holding this frame across the tracking probe.
    auto* held = gst_buffer_ref(buffer);
    Check(gst_pad_push(source, buffer) == GST_FLOW_OK, "push frame");
    gst_buffer_unref(held);
    Check(out.public_boxes == unsigned(percent >= 70) + unsigned(extra), "public ROI count");
  };

  push("A", 1, 50);
  const auto epoch = out.epoch;
  guint initial_id = 0;
  if (enabled) {
    Check(out.calls == 1 && out.people.size() == 1 && out.people[0].track_id != 0 &&
          out.people[0].confidence == 0.5f, "0.5 initializes one track");
    initial_id = out.people[0].track_id;
    push("A", 2, 10);
    Check(out.people.size() == 1 && out.people[0].track_id == initial_id &&
          std::abs(out.people[0].confidence - 0.1f) < 0.001f, "0.1 keeps a match");
    push("B", 1, 20);
    Check(out.calls == 1 && out.epoch != epoch && out.people.empty(),
          "low score cannot start a second camera track");
    push("A", 2, 35);
    Check(out.calls == 0, "duplicate frame");
    push("A", 3, 9);
    Check(out.calls == 1 && out.people.empty(), "below 0.1 is ignored");
  }
  push("A", 4, 70, true);
  Check(out.public_id != 0, "public ROI has ID");
  if (enabled) {
    Check(out.public_id == initial_id && out.epoch == epoch && out.people.size() == 1 &&
          out.people[0].track_id == initial_id, "same ID on callback and public ROI");
    for (unsigned i = 5; i <= 28; ++i) {
      push("A", i, 0);
      Check(out.calls == 1 && out.people.empty(), "lost tracks cannot supply stale crops");
    }
    push("A", 29, 88);
    Check(out.public_id == initial_id, "24 misses remain recoverable at 8 Hz");
    for (unsigned i = 30; i <= 54; ++i) push("A", i, 0);
    push("A", 55, 88);
    Check(out.public_id && out.public_id != initial_id, "25 misses retire the old track");
    push("A", 1, 88);
    Check(out.epoch && out.epoch != epoch, "frame rewind resets the camera epoch");
    // Synthetic post-occlusion competition. A lost track has perfect IoU
    // but the uninterrupted track is only two pixels away.
    const auto competing = [&](guint frame, std::initializer_list<guint> xs) {
      out = {};
      auto* buffer = gst_buffer_new();
      GST_BUFFER_PTS(buffer) = frame * GST_SECOND / 8;
      gst_buffer_add_aibox_frame_meta(buffer, "B", frame, "ppe", "group", 0, GST_BUFFER_PTS(buffer));
      for (auto x : xs) AddBox(buffer, kPpeTrackerOnlyRoi, x, 65);
      Check(gst_pad_push(source, buffer) == GST_FLOW_OK, "competing frame");
      Check(out.people.size() == xs.size(), "one owner per detection");
    };
    competing(2, {100,102});
    competing(3, {100,102});
    competing(4, {102});
    const auto live = out.people.front().track_id;
    competing(5, {100});
    Check(out.people.front().track_id == live, "lost prediction cannot steal a strong live match");
  }
  gst_pad_unlink(source, sink);
  gst_pad_set_active(sink, FALSE);
  gst_pad_set_active(source, FALSE);
  gst_object_unref(sink);
  gst_object_unref(mux);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  g_setenv("AIBOX_PPE_TRACKER_PLUGIN", argv[1], TRUE);
  gst_init(&argc, &argv);
  GstElement* official = nullptr;
  if (argc == 3) {
    auto* plugin = gst_plugin_load_file(argv[2], nullptr);
    Check(plugin != nullptr, "load official tracker for coexistence test");
    official = gst_element_factory_make("qtiobjtracker", nullptr);
    gst_object_unref(plugin);
    Check(official != nullptr, "create official tracker");
  }
  Run(true);
  Run(false);
  auto* custom = gst_element_factory_make("aiboxppetracker", nullptr);
  Check(custom != nullptr, "create custom tracker by its own factory name");
  if (official) {
    Check(G_OBJECT_TYPE(custom) != G_OBJECT_TYPE(official), "independent tracker types");
    gst_object_unref(official);
  }
  gst_object_unref(custom);
}
