#pragma once

#include <gst/gst.h>

#include <cstdint>
#include <optional>
#include <functional>
#include <string>
#include <vector>

namespace aibox::pipeline {

// Keep the numeric label separate from ObjectDetection, which qtivoverlay
// would render with the track ID appended to the category label.
inline constexpr char kPpeTrackRoiParam[] = "AiboxPersonTracking";
inline constexpr char kPpeTrackIdField[] = "tracking-id";
// The tracking ID stays internal. Confirmed and provisional ReID labels have separate fields.
inline constexpr char kBoxPersonIdField[] = "box-person-id";
inline constexpr char kBoxTemporaryIdField[] = "box-temporary-id";
inline guint64 DisplayTemporaryId(const GstStructure* tracking) {
  guint64 person = 0;
  if (tracking) gst_structure_get_uint64(tracking, kBoxTemporaryIdField, &person);
  return person;
}
inline guint64 DisplayPersonId(const GstStructure* tracking) {
  guint64 person = 0;
  if (tracking) gst_structure_get_uint64(tracking, kBoxPersonIdField, &person);
  return person;
}

struct PpeTrackedHead {
  uint32_t x, y, width, height;
  float confidence;
};

struct PpeTrackedPerson {
  uint32_t track_id;
  uint32_t x, y, width, height;  // Pixels in this frame, before tracker smoothing.
  float confidence;              // [0, 1]
  std::optional<PpeTrackedHead> head;
  bool foot_occluded = false;
};

// Runs synchronously on the streaming thread before OSNet. A frame with no
// current matches has an empty people list. The buffer is borrowed for this
// call only. Epoch changes when a camera's tracking session is reset.
using PpeFrameCallback = std::function<void(
    const std::string& camera_id, uint64_t frame_id, GstClockTime pts,
    uint32_t width, uint32_t height, const std::vector<PpeTrackedPerson>& people,
    GstBuffer* buffer, uint64_t epoch)>;

// Add ByteTrack IDs to the original human and gesture ROI metadata after PPE alignment.
// The probe and its per-camera trackers are owned by the PPE metamux source pad.
// With no callback the legacy tracking profile and public detections are used.
bool AttachPpeTracking(GstElement* ppe_metamux,
                       const std::vector<std::string>& cameras, std::string* error,
                       PpeFrameCallback callback = {}, unsigned tracker_fps = 8);

}  // namespace aibox::pipeline
