#include "aibox/pipeline/AppSinkCallbacks.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>
#ifdef HAVE_QTI_CLASSIFICATION_META
#include <gst/video/gstvideoclassificationmeta.h>
#endif

#include "aibox/aggregator/ResultAggregator.hpp"
#include "aibox/detection/CaptureTimestampTracker.hpp"
#include "aibox/detection/Uuid.hpp"
#include "aibox/media/AnomalySnapshotService.hpp"
#include "aibox/media/FrameSnapshotCache.hpp"
#include "../../plugins/aiboxframemeta_common/gstaiboxframemeta.h"

namespace aibox::pipeline {

// Cumulative across terminal threads. Measure only mapping, allocation and
// packing, excluding the cache lock, eviction and any later JPEG work.
static void RecordSnapshotCopy(gint64 start_us, bool ok, gsize size, bool reused,
                               bool render, bool fallback) {
  const gint64 now = g_get_monotonic_time();
  static std::atomic<gint64> next_report{now + 10 * G_USEC_PER_SEC};
  static std::atomic<guint64> copies{0}, bytes{0}, copy_us{0}, failures{0}, hits{0};
  static std::atomic<guint64> refs{0}, ref_bytes{0}, ref_us{0}, fallbacks{0};
  constexpr auto relaxed = std::memory_order_relaxed;
  if (fallback) fallbacks.fetch_add(1, relaxed);
  if (render) {
    refs.fetch_add(1, relaxed);
    ref_bytes.fetch_add(size, relaxed);
    ref_us.fetch_add(now - start_us, relaxed);
  } else if (ok) {
    if (reused) hits.fetch_add(1, relaxed);
    copies.fetch_add(1, relaxed);
    bytes.fetch_add(size, relaxed);
    copy_us.fetch_add(now - start_us, relaxed);
  } else {
    failures.fetch_add(1, relaxed);
  }
  auto due = next_report.load(relaxed);
  if (now >= due && next_report.compare_exchange_strong(
                        due, now + 10 * G_USEC_PER_SEC, relaxed)) {
    fprintf(stderr, "[COPY_STATS] stage=snapshot_cache mono_us=%" G_GINT64_FORMAT
            " copies=%" G_GUINT64_FORMAT " bytes=%" G_GUINT64_FORMAT
            " copy_us=%" G_GUINT64_FORMAT " failures=%" G_GUINT64_FORMAT
            " reused=%" G_GUINT64_FORMAT " render_refs=%" G_GUINT64_FORMAT
            " render_bytes=%" G_GUINT64_FORMAT " ref_us=%" G_GUINT64_FORMAT
            " fallback=%" G_GUINT64_FORMAT "\n",
            now, copies.load(relaxed), bytes.load(relaxed), copy_us.load(relaxed),
            failures.load(relaxed), hits.load(relaxed), refs.load(relaxed),
            ref_bytes.load(relaxed), ref_us.load(relaxed), fallbacks.load(relaxed));
  }
}

// ===================================================================
// Find and extract fields from GstAiboxFrameMeta using GstMeta API.
// ===================================================================
static GstAiboxFrameMeta* lookup_frame_meta(GstBuffer* buf) {
  GType api = g_type_from_name("GstAiboxFrameMetaAPI");
  if (!api) return nullptr;
  return (GstAiboxFrameMeta*)gst_buffer_get_meta(buf, api);
}

static void get_frame_meta_fields(GstBuffer* buf,
    const gchar** out_cam, guint64* out_fid, GstClockTime* out_pts) {
  *out_cam = "?";
  *out_fid = 0;
  *out_pts = GST_CLOCK_TIME_NONE;
  GstAiboxFrameMeta* fm = lookup_frame_meta(buf);
  if (!fm) return;
  *out_cam = fm->camera_id ? fm->camera_id : "?";
  *out_fid = fm->frame_id;
  *out_pts = fm->pts;
}

struct FrameMetaView {
  const gchar* camera_id = "?";
  const gchar* algorithm_group_id = "";
  const gchar* time_mux_group_id = "";
  guint        mux_slot_id = 0;
  guint64      frame_id = 0;
  GstClockTime pts = GST_CLOCK_TIME_NONE;
  bool         found = false;
};

static FrameMetaView read_frame_meta_full(GstBuffer* buf) {
  FrameMetaView v;
  GstAiboxFrameMeta* fm = lookup_frame_meta(buf);
  if (!fm) return v;
  v.found = true;
  v.camera_id          = fm->camera_id ? fm->camera_id : "?";
  v.algorithm_group_id = fm->algorithm_group_id ? fm->algorithm_group_id : "";
  v.time_mux_group_id  = fm->time_mux_group_id ? fm->time_mux_group_id : "";
  v.mux_slot_id        = fm->mux_slot_id;
  v.frame_id           = fm->frame_id;
  v.pts                = fm->pts;
  return v;
}


// Parse one ROI meta's nested params into confidence/color of a Detection.
static void fill_detection_params(GstVideoRegionOfInterestMeta* roi,
                                  aibox::aggregator::Detection* det) {
  for (GList* p = roi->params; p; p = p->next) {
    GstStructure* s = (GstStructure*)p->data;
    if (!s) continue;
    // confidence may be serialized as double (post-metamux) or float
    gdouble cd = 0.0;
    gfloat  cf = 0.0f;
    if (gst_structure_get_double(s, "confidence", &cd)) {
      det->confidence = (float)cd;
    } else if (gst_structure_get(s, "confidence", G_TYPE_FLOAT, &cf, NULL)) {
      det->confidence = cf;
    }
    guint color = 0;
    if (gst_structure_get_uint(s, "color", &color)) {
      det->has_color = true;
      det->color = color;
    }
  }
}

// ===================================================================
// OnTerminalSamplePrint 鈥?Phase 1 verification for chained-metamux terminal.
// The buffer is a VIDEO frame (NV12) with GstAiboxFrameMeta + all stages'
// GstVideoRegionOfInterestMeta fused by metamux (NOT a text/x-raw payload).
// ===================================================================
GstFlowReturn OnTerminalSamplePrint(GstAppSink* sink, gpointer user_data) {
  (void)user_data;
  static guint64 call_count = 0;
  ++call_count;

  GstSample* sample = gst_app_sink_pull_sample(sink);
  if (!sample) return GST_FLOW_OK;
  GstBuffer* buf = gst_sample_get_buffer(sample);
  if (!buf) { gst_sample_unref(sample); return GST_FLOW_OK; }

  const gchar* camera_id;
  guint64 frame_id;
  GstClockTime pts;
  get_frame_meta_fields(buf, &camera_id, &frame_id, &pts);

  // Iterate every ROI meta (all stages fused onto this one buffer)
  guint roi_count = 0;
  gpointer state = nullptr;
  GstMeta* m;
  // Only dump per-ROI detail for the first few frames to limit log volume.
  const gboolean verbose = (call_count <= 3);
  while ((m = gst_buffer_iterate_meta_filtered(
              buf, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE))) {
    GstVideoRegionOfInterestMeta* roi = (GstVideoRegionOfInterestMeta*)m;
    ++roi_count;
    if (verbose) {
      fprintf(stderr, "[TERMINAL]   ROI #%u type=%s box=(%u,%u,%u,%u)\n",
              roi_count, g_quark_to_string(roi->roi_type),
              roi->x, roi->y, roi->w, roi->h);
      for (GList* p = roi->params; p; p = p->next) {
        gchar* ps = gst_structure_to_string((GstStructure*)p->data);
        if (ps) { fprintf(stderr, "[TERMINAL]     %s\n", ps); g_free(ps); }
      }
    }
  }

  if (verbose || (call_count % 30) == 0) {
    fprintf(stderr, "[TERMINAL] #%" G_GUINT64_FORMAT " camera=%s frame=%"
            G_GUINT64_FORMAT " pts=%" GST_TIME_FORMAT " roi_total=%u\n",
            call_count, camera_id, frame_id, GST_TIME_ARGS(pts), roi_count);
  }

  gst_sample_unref(sample);
  return GST_FLOW_OK;
}

// ===================================================================
// OnTerminalSampleToAggregator 鈥?Phase 2 extraction (replaces C++ join).
// Parse the fused terminal buffer into an AggregatedResult and Submit().
// ===================================================================
GstFlowReturn OnTerminalSampleToAggregator(GstAppSink* sink, gpointer user_data) {
  auto* context = static_cast<TerminalContext*>(user_data);

  GstSample* sample = gst_app_sink_pull_sample(sink);
  if (!sample) return GST_FLOW_OK;
  GstBuffer* buf = gst_sample_get_buffer(sample);
  if (!buf || !context) { gst_sample_unref(sample); return GST_FLOW_OK; }

  FrameMetaView fm = read_frame_meta_full(buf);

  aibox::aggregator::AggregatedResult res;
  res.camera_id          = fm.camera_id ? fm.camera_id : "?";
  res.frame_id           = fm.frame_id;
  res.pts                = (fm.pts == GST_CLOCK_TIME_NONE) ? 0 : fm.pts;
  res.algorithm_group_id = fm.algorithm_group_id ? fm.algorithm_group_id : "";
  res.time_mux_group_id  = fm.time_mux_group_id ? fm.time_mux_group_id : "";
  res.mux_slot_id        = fm.mux_slot_id;
  const auto profile = context->profiles.find({res.camera_id, res.algorithm_group_id});
  if (profile != context->profiles.end()) res.source_profile_code = profile->second;
  res.assembled_at_ms    = (uint64_t)(g_get_monotonic_time() / 1000);

  if (auto* tracker = aibox::detection::CaptureTimestampTracker::GetProcessInstance()) {
    res.capture_timestamp_ms = tracker->Take(res.camera_id, res.frame_id);
  } else {
    res.capture_timestamp_ms = (uint64_t)(g_get_real_time() / 1000);
  }
  GstCaps* caps = gst_sample_get_caps(sample);
  if (caps) {
    GstVideoInfo info;
    if (gst_video_info_from_caps(&info, caps)) {
      res.frame_width = GST_VIDEO_INFO_WIDTH(&info);
      res.frame_height = GST_VIDEO_INFO_HEIGHT(&info);
    }
  }

  gpointer state = nullptr;
  GstMeta* m;
  while ((m = gst_buffer_iterate_meta_filtered(
              buf, &state, GST_VIDEO_REGION_OF_INTEREST_META_API_TYPE))) {
    GstVideoRegionOfInterestMeta* roi = (GstVideoRegionOfInterestMeta*)m;
    aibox::aggregator::Detection det;
    det.label = roi->roi_type ? g_quark_to_string(roi->roi_type) : "";
    det.x = roi->x;
    det.y = roi->y;
    det.w = roi->w;
    det.h = roi->h;
    fill_detection_params(roi, &det);
#ifdef HAVE_QTI_CLASSIFICATION_META
    GList* classifications = gst_buffer_get_video_classification_metas_parent_id(buf, roi->id);
    for (GList* item = classifications; item; item = item->next) {
      const auto* classification = static_cast<const GstVideoClassificationMeta*>(item->data);
      if (!classification->labels || classification->labels->len == 0) continue;
      const auto& label = g_array_index(classification->labels, GstClassLabel, 0);
      det.classification_label = g_quark_to_string(label.name);
      det.classification_confidence = static_cast<float>(label.confidence);
      static guint64 color_count = 0;
      if (++color_count <= 12 || color_count % 60 == 0)
        fprintf(stderr, "[%s] camera=%s frame=%llu roi_id=%d label=%s confidence=%.3f box=%u,%u,%u,%u\n",
                g_object_get_data(G_OBJECT(sink), "aibox-roi-classification")
                    ? "ROI_CLASSIFICATION" : "ANDON_COLOR",
                fm.camera_id, static_cast<unsigned long long>(fm.frame_id), roi->id,
                det.classification_label.c_str(), det.classification_confidence,
                roi->x, roi->y, roi->w, roi->h);
      break;
    }
    g_list_free(classifications);
#endif
    det.event_id = aibox::detection::UuidV4();
    res.detections.emplace_back(std::move(det));
  }

  static guint64 term_seq = 0;
  const guint64 n = ++term_seq;
  const bool generic_classification =
      g_object_get_data(G_OBJECT(sink), "aibox-roi-classification") != nullptr;
  if (generic_classification || g_object_get_data(G_OBJECT(sink), "aibox-andon-color")) {
    size_t classified = 0;
    for (const auto& detection : res.detections)
      if (!detection.classification_label.empty()) ++classified;
    const bool mismatch = classified != res.detections.size();
    if (mismatch || n <= 12 || n % 30 == 0)
      fprintf(stderr, "[%s] camera=%s frame=%llu rois=%zu classified=%zu\n",
          generic_classification
              ? (mismatch ? "ROI_CLASSIFICATION_BINDING_ERROR" : "ROI_CLASSIFICATION_FRAME")
              : (mismatch ? "ANDON_BINDING_ERROR" : "ANDON_FRAME"), res.camera_id.c_str(),
          static_cast<unsigned long long>(res.frame_id), res.detections.size(), classified);
  }
  if (n <= 8 || (n % 30) == 0) {
    std::string labs;
    for (const auto& d : res.detections) {
      if (!labs.empty()) labs += ",";
      labs += d.label;
    }
    fprintf(stderr,
            "[TERMINAL] seq=%lu camera=%s frame=%llu rois=%zu labels=%s\n",
            static_cast<unsigned long>(n), res.camera_id.c_str(),
            static_cast<unsigned long long>(res.frame_id),
            res.detections.size(), labs.c_str());
  }

  const guint max_roi = GPOINTER_TO_UINT(
      g_object_get_data(G_OBJECT(sink), "aibox-max-roi"));
  if (max_roi > 0 && res.detections.size() > max_roi) {
    fprintf(stderr,
            "[ROI_OVERFLOW] camera=%s rois=%zu max_roi=%u — drop, no submit\n",
            res.camera_id.c_str(), res.detections.size(), max_roi);
    GST_ELEMENT_ERROR(GST_ELEMENT(sink), STREAM, FAILED,
        ("terminal ROI overflow rois=%zu max=%u", res.detections.size(),
         max_roi),
        ("do not submit overflow detections"));
    gst_sample_unref(sample);
    return GST_FLOW_ERROR;
  }

  // Status alarms also need frames without detections. Only marked private
  // render surfaces may defer their NV12 read until the alarm worker needs it.
  if (auto* cache = aibox::media::FrameSnapshotCache::GetProcessInstance()) {
    const std::string frame_id = std::to_string(res.frame_id);
    if (cache->ShouldAccept(res.camera_id, frame_id,
                            static_cast<int64_t>(res.capture_timestamp_ms))) {
      aibox::media::CachedFrame cached;
      static const bool stats = g_strcmp0(g_getenv("AIBOX_COPY_STATS"), "1") == 0;
      static const bool requested = g_strcmp0(g_getenv("AIBOX_SNAPSHOT_RENDER_REF"), "1") == 0;
      const gint64 start_us = stats || requested ? g_get_monotonic_time() : 0;
      const bool render = cache->RenderRefEnabled() &&
          aibox::media::AnomalySnapshotService::TryLeaseRender(buf, caps, cached);
      bool ok = render;
      bool reused = false;
      if (!render) {
        if (cache->SharedEnabled()) {
          const auto luma = static_cast<size_t>(res.frame_width) * res.frame_height;
          cached.packed_nv12 = cache->TakeReusablePixels(luma + luma / 2);
        }
        reused = !cached.packed_nv12.empty();
        ok = aibox::media::AnomalySnapshotService::CopySampleToPackedNv12(
            sample, cached.packed_nv12, cached.width, cached.height);
      }
      if (stats || requested)
        RecordSnapshotCopy(start_us, ok, cached.StorageBytes(), reused, render, requested && !render);
      if (ok) {
        cached.camera_id = res.camera_id;
        cached.frame_id = frame_id;
        cached.timestamp_ms = static_cast<int64_t>(res.capture_timestamp_ms);
        res.snapshot_cached = cache->Put(std::move(cached));
      }
    }
  }

  // With the alarm snapshot subscriber, detections are not independent media
  // requests. Publishing every candidate starves the same media_ready consumer
  // that binds the actual alarm. Keep the frame cache above and alarm RPC live.
  static const bool proactive = g_strcmp0(g_getenv("AIBOX_ALARM_ONLY_SNAPSHOTS"), "1") != 0;
  if (auto* svc = aibox::media::AnomalySnapshotService::GetProcessInstance(); proactive && svc) {
    const int64_t now_mono_ms =
        static_cast<int64_t>(g_get_monotonic_time() / 1000);
    svc->TryEnqueueFromFrame(res.camera_id,
                             static_cast<int64_t>(res.capture_timestamp_ms),
                             res.detections, now_mono_ms, sample);
  }

  context->aggregator.Submit(std::move(res));

  gst_sample_unref(sample);
  return GST_FLOW_OK;
}

}  // namespace aibox::pipeline
