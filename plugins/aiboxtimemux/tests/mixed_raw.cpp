#include <gst/app/gstappsink.h>
#include "gstaiboxframemeta.h"

// Feed two raw pads directly so the test does not require a decoder or SDK.
static void StartCamera(GstPad* pad, const char* id, GstCaps* caps) {
  g_assert_true(gst_pad_query_accept_caps(pad, caps));
  g_assert_true(gst_pad_send_event(pad, gst_event_new_stream_start(id)));
  g_assert_true(gst_pad_send_event(pad, gst_event_new_caps(caps)));
  GstSegment segment;
  gst_segment_init(&segment, GST_FORMAT_TIME);
  g_assert_true(gst_pad_send_event(pad, gst_event_new_segment(&segment)));
}

static void RoundTrip(GstPad* pad, GstAppSink* sink, const char* camera, guint slot,
                      guint64 frame_id, GstCaps* expected) {
  const auto pts = frame_id * GST_MSECOND;
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
  GST_BUFFER_PTS(buffer) = pts;
  g_assert_nonnull(gst_buffer_add_aibox_frame_meta(buffer, camera, frame_id, "", "", 0, pts));
  GstMemory* memory = gst_buffer_get_memory(buffer, 0);
  g_assert_cmpint(gst_pad_chain(pad, buffer), ==, GST_FLOW_OK);
  GstSample* sample = gst_app_sink_try_pull_sample(sink, GST_SECOND);
  g_assert_nonnull(sample);
  g_assert_true(gst_structure_has_name(gst_caps_get_structure(gst_sample_get_caps(sample), 0),
                                        "application/x-aibox-frame"));
  auto* out = gst_sample_get_buffer(sample);
  auto* meta = gst_buffer_get_aibox_frame_meta(out);
  g_assert_nonnull(meta);
  g_assert_cmpstr(meta->camera_id, ==, camera);
  g_assert_cmpuint(meta->mux_slot_id, ==, slot);
  g_assert_cmpuint(meta->frame_id, ==, frame_id);
  g_assert_cmpuint(meta->pts, ==, pts);
  g_assert_true(gst_caps_is_equal(expected, meta->source_raw_caps));
  g_assert_true(gst_buffer_peek_memory(out, 0) == memory);
  gst_memory_unref(memory);
  gst_sample_unref(sample);
}

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  g_assert_cmpint(argc, ==, 2);
  GstPlugin* plugin = gst_plugin_load_file(argv[1], nullptr);
  g_assert_nonnull(plugin);
  GstElement* pipeline = gst_pipeline_new(nullptr);
  GstElement* mux = gst_element_factory_make("aiboxtimemux", nullptr);
  GstElement* sink = gst_element_factory_make("appsink", nullptr);
  gst_util_set_object_arg(G_OBJECT(mux), "caps-mode", "mixed_raw");
  g_object_set(sink, "sync", FALSE, "async", FALSE, nullptr);
  gst_bin_add_many(GST_BIN(pipeline), mux, sink, nullptr);
  g_assert_true(gst_element_link(mux, sink));
  auto* pad_template = gst_element_class_get_pad_template(GST_ELEMENT_GET_CLASS(mux), "sink_%u");
  auto* a = gst_element_request_pad(mux, pad_template, nullptr, nullptr);
  auto* b = gst_element_request_pad(mux, pad_template, nullptr, nullptr);
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
  auto* initial = gst_caps_from_string("video/x-raw,format=NV12,width=1920,height=1080");
  auto* other = gst_caps_from_string("video/x-raw(memory:GBM),format=NV12,width=854,height=480");
  auto* changed = gst_caps_from_string("video/x-raw,format=NV12,width=1024,height=768");
  auto* odd = gst_caps_from_string("video/x-raw,format=NV12,width=641,height=480");
  g_assert_false(gst_pad_query_accept_caps(a, odd));
  StartCamera(a, "a", initial);
  StartCamera(b, "b", other);
  RoundTrip(a, GST_APP_SINK(sink), "a", 0, 1, initial);
  RoundTrip(b, GST_APP_SINK(sink), "b", 1, 1, other);
  g_assert_true(gst_pad_send_event(a, gst_event_new_eos()));
  RoundTrip(b, GST_APP_SINK(sink), "b", 1, 2, other);
  StartCamera(a, "a-reconnected", changed);
  RoundTrip(a, GST_APP_SINK(sink), "a", 0, 2, changed);
  RoundTrip(b, GST_APP_SINK(sink), "b", 1, 3, other);
  gst_caps_unref(odd);
  gst_caps_unref(changed);
  gst_caps_unref(other);
  gst_caps_unref(initial);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_element_release_request_pad(mux, a);
  gst_element_release_request_pad(mux, b);
  gst_object_unref(a);
  gst_object_unref(b);
  gst_object_unref(pipeline);
  gst_object_unref(plugin);
}
