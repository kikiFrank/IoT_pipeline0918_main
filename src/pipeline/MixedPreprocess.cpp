#include "aibox/pipeline/MixedPreprocess.hpp"
#include "../../plugins/aiboxframemeta_common/gstaiboxframemeta.h"

#include <map>
#include <memory>
#include <mutex>

namespace aibox::pipeline {
namespace {

struct RawRouter {
  GstElement parent;
  GstPad* outputs[16];
  guint count;
};
struct RawRouterClass { GstElementClass parent; };
G_DEFINE_TYPE(RawRouter, raw_router, GST_TYPE_ELEMENT)

GstFlowReturn Dispatch(GstPad* sink, GstObject* parent, GstBuffer* buffer) {
  auto* router = reinterpret_cast<RawRouter*>(parent);
  // FrameMeta is registered by the shared plugin, not linked into the app.
  static const auto* info = gst_meta_get_info("GstAiboxFrameMeta");
  auto* meta = info ? reinterpret_cast<GstAiboxFrameMeta*>(
      gst_buffer_get_meta(buffer, info->api)) : nullptr;
  auto* out = meta && meta->mux_slot_id < router->count ? router->outputs[meta->mux_slot_id] : nullptr;
  if (!out || !meta->source_raw_caps ||
      g_strcmp0(meta->camera_id, static_cast<const char*>(gst_pad_get_element_private(out)))) {
    GST_ELEMENT_ERROR(router, STREAM, FAILED, ("Invalid camera, slot or CAPS from TimeMux"), (nullptr));
    gst_buffer_unref(buffer);
    return GST_FLOW_ERROR;
  }

  // The mixed input caps never go to the vendor converters. Each branch
  // negotiates its own raw caps on first use and after a resolution change.
  g_autoptr(GstCaps) old = gst_pad_get_current_caps(out);
  if ((!old || !gst_caps_is_equal(old, meta->source_raw_caps)) &&
      !gst_pad_push_event(out, gst_event_new_caps(meta->source_raw_caps))) {
    gst_buffer_unref(buffer);
    return GST_FLOW_NOT_NEGOTIATED;
  }
  if (g_object_get_data(G_OBJECT(out), "need-segment")) {
    auto* segment = gst_pad_get_sticky_event(sink, GST_EVENT_SEGMENT, 0);
    if (!segment || !gst_pad_push_event(out, segment)) {
      gst_buffer_unref(buffer);
      return GST_FLOW_NOT_NEGOTIATED;
    }
    g_object_set_data(G_OBJECT(out), "need-segment", nullptr);
  }
  return gst_pad_push(out, buffer);
}

gboolean RouteEvent(GstPad* pad, GstObject* parent, GstEvent* event) {
  auto* router = reinterpret_cast<RawRouter*>(parent);
  switch (GST_EVENT_TYPE(event)) {
    case GST_EVENT_CAPS:
      gst_event_unref(event);
      return TRUE;
    case GST_EVENT_SEGMENT:
      // SEGMENT must follow this slot's CAPS, even for late cameras.
      for (guint i = 0; i < router->count; ++i)
        g_object_set_data(G_OBJECT(router->outputs[i]), "need-segment", GINT_TO_POINTER(1));
      gst_event_unref(event);
      return TRUE;
    default:
      return gst_pad_event_default(pad, parent, event);
  }
}

void raw_router_class_init(RawRouterClass* klass) {
  auto* element = GST_ELEMENT_CLASS(klass);
  static GstStaticPadTemplate sink = GST_STATIC_PAD_TEMPLATE(
      "sink", GST_PAD_SINK, GST_PAD_ALWAYS, GST_STATIC_CAPS("application/x-aibox-frame"));
  static GstStaticPadTemplate src = GST_STATIC_PAD_TEMPLATE(
      "src_%u", GST_PAD_SRC, GST_PAD_SOMETIMES, GST_STATIC_CAPS("video/x-raw(ANY),format=NV12"));
  gst_element_class_add_static_pad_template(element, &sink);
  gst_element_class_add_static_pad_template(element, &src);
  gst_element_class_set_static_metadata(element, "Scheduled camera router", "Generic",
                                        "Restore per-camera raw caps", "AIBox");
}

void raw_router_init(RawRouter* self) {
  auto* templ = gst_element_class_get_pad_template(GST_ELEMENT_GET_CLASS(self), "sink");
  auto* sink = gst_pad_new_from_template(templ, "sink");
  gst_pad_set_chain_function(sink, Dispatch);
  gst_pad_set_event_function(sink, RouteEvent);
  gst_element_add_pad(GST_ELEMENT(self), sink);
}

struct Conversion {
  GstBuffer* raw = nullptr;
  ~Conversion() { gst_clear_buffer(&raw); }
};

struct PendingFrames {
  std::mutex lock;
  std::map<GstClockTime, GstBuffer*> pending;
  GstClockTime last = 0;
  guint64 routed = 0;
  bool tensor_started = false;
  void Clear() {
    tensor_started = false;
    for (auto& item : pending) gst_buffer_unref(item.second);
    pending.clear();
  }
  ~PendingFrames() { Clear(); }
};

void ReleaseFrame(gpointer ptr) { gst_buffer_unref(GST_BUFFER(ptr)); }

// Only full-frame, synchronous 1:1 converters are admitted. Each branch owns
// its own decoder reference until its tensor arrives at the funnel.
GstPadProbeReturn ConvertFrame(GstPad* pad, GstPadProbeInfo* info, gpointer data) {
  auto& raw = (*static_cast<std::shared_ptr<Conversion>*>(data))->raw;
  if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) {
    if (GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info)) == GST_EVENT_FLUSH_STOP)
      gst_clear_buffer(&raw);
    return GST_PAD_PROBE_OK;
  }
  auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (GST_PAD_DIRECTION(pad) == GST_PAD_SINK) {
    if (raw) g_printerr("[MIXED_PAIR] missing tensor on %s\n", GST_OBJECT_NAME(GST_PAD_PARENT(pad)));
    gst_buffer_replace(&raw, buffer);
  } else {
    if (!raw || GST_BUFFER_PTS(raw) != GST_BUFFER_PTS(buffer) || raw == buffer) {
      g_printerr("[MIXED_PAIR] mismatched converter output\n");
      gst_clear_buffer(&raw);
      return GST_PAD_PROBE_DROP;
    }
    gst_mini_object_set_qdata(GST_MINI_OBJECT(buffer),
        g_quark_from_static_string("aibox-converting-frame"), raw, ReleaseFrame);
    raw = nullptr;
  }
  return GST_PAD_PROBE_OK;
}

// The funnel serializes pushes, including concurrent inputs from a preceding
// stage. Allocate transport timestamps here, in actual QNN submission order.
GstPadProbeReturn PairFrame(GstPad* pad, GstPadProbeInfo* info, gpointer data) {
  auto& state = **static_cast<std::shared_ptr<PendingFrames>*>(data);
  std::lock_guard<std::mutex> guard(state.lock);
  if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) {
    const auto type = GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info));
    if (type == GST_EVENT_FLUSH_STOP)
      state.Clear();
    // All per-camera converters in this stage emit the same fixed tensor.
    // The queue/QNN must see one stream, including after a flush.
    if (state.tensor_started && g_object_get_data(G_OBJECT(pad), "mixed-tensor") &&
        (type == GST_EVENT_STREAM_START || type == GST_EVENT_CAPS || type == GST_EVENT_SEGMENT))
      return GST_PAD_PROBE_DROP;
    return GST_PAD_PROBE_OK;
  }
  auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (g_object_get_data(G_OBJECT(pad), "mixed-tensor")) {
    state.tensor_started = true;
    auto* raw = static_cast<GstBuffer*>(gst_mini_object_steal_qdata(
        GST_MINI_OBJECT(buffer), g_quark_from_static_string("aibox-converting-frame")));
    if (!raw) {
      g_printerr("[MIXED_PAIR] tensor without camera frame\n");
      return GST_PAD_PROBE_DROP;
    }
    const auto pts = GST_BUFFER_PTS(raw);
    state.last = std::max(state.last + 1, GST_CLOCK_TIME_IS_VALID(pts) ? pts : 0);
    auto* writable = gst_buffer_make_writable(buffer);
    GST_PAD_PROBE_INFO_DATA(info) = writable;
    GST_BUFFER_PTS(writable) = state.last;
    state.pending.emplace(state.last, raw);
    // One shared non-leaky queue and batch-one QNN. This bounds in-flight
    // decoder references in case of backend failure, not the camera count.
    if (state.pending.size() > 8) {
      g_printerr("[MIXED_PAIR] missing result, evicting oldest frame\n");
      gst_buffer_unref(state.pending.begin()->second);
      state.pending.erase(state.pending.begin());
    }
    return GST_PAD_PROBE_OK;
  }
  auto it = state.pending.find(GST_BUFFER_PTS(buffer));
  if (it == state.pending.end()) {
    g_printerr("[MIXED_PAIR] unmatched tensor timestamp %" G_GUINT64_FORMAT "\n", GST_BUFFER_PTS(buffer));
    return GST_PAD_PROBE_DROP;
  }
  GstBuffer* raw = it->second;
  state.pending.erase(it);
  auto* writable = gst_buffer_make_writable(buffer);
  GST_PAD_PROBE_INFO_DATA(info) = writable;
  GST_BUFFER_PTS(writable) = GST_BUFFER_PTS(raw);
  GST_BUFFER_DTS(writable) = GST_BUFFER_DTS(raw);
  gst_mini_object_set_qdata(GST_MINI_OBJECT(writable),
      g_quark_from_static_string("aibox-paired-frame"), raw, ReleaseFrame);
  if (++state.routed % 500 == 1)
    g_printerr("[MIXED_ROUTE] pad=%s:%s pairs=%" G_GUINT64_FORMAT " pending=%zu\n",
               GST_DEBUG_PAD_NAME(pad), state.routed, state.pending.size());
  return GST_PAD_PROBE_OK;
}

template <typename T>
bool Probe(GstElement* elem, const char* name, GstPadProbeCallback callback,
           const std::shared_ptr<T>& state, bool tensor = false) {
  g_autoptr(GstPad) pad = gst_element_get_static_pad(elem, name);
  if (!pad) return false;
  if (tensor) g_object_set_data(G_OBJECT(pad), "mixed-tensor", GINT_TO_POINTER(1));
  auto mask = static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
      GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM | GST_PAD_PROBE_TYPE_EVENT_FLUSH);
  return gst_pad_add_probe(pad, mask, callback, new std::shared_ptr<T>(state),
      [](gpointer ptr) { delete static_cast<std::shared_ptr<T>*>(ptr); }) != 0;
}
}  // namespace

GstElement* NewRawRouter(const std::string& name, const std::vector<std::string>& cameras) {
  if (cameras.empty() || cameras.size() > 16) return nullptr;
  auto* router = static_cast<RawRouter*>(g_object_new(raw_router_get_type(), "name", name.c_str(), nullptr));
  auto* templ = gst_element_class_get_pad_template(GST_ELEMENT_GET_CLASS(router), "src_%u");
  for (const auto& camera : cameras) {
    auto* pad = gst_pad_new_from_template(templ, ("src_" + std::to_string(router->count)).c_str());
    auto* id = g_strdup(camera.c_str());
    g_object_set_data_full(G_OBJECT(pad), "camera-id", id, g_free);
    gst_pad_set_element_private(pad, id);
    router->outputs[router->count++] = pad;
    gst_element_add_pad(GST_ELEMENT(router), pad);
  }
  return GST_ELEMENT(router);
}

bool AttachMixedPairing(const std::vector<GstElement*>& converters, GstElement* funnel,
                        GstElement* post) {
  auto state = std::make_shared<PendingFrames>();
  for (auto* converter : converters) {
    auto slot = std::make_shared<Conversion>();
    if (!Probe(converter, "sink", ConvertFrame, slot) ||
        !Probe(converter, "src", ConvertFrame, slot)) return false;
  }
  return Probe(funnel, "src", PairFrame, state, true) && Probe(post, "src", PairFrame, state);
}
}  // namespace aibox::pipeline
