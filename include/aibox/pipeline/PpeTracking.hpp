#pragma once

#include <gst/gst.h>

#include <string>
#include <vector>

namespace aibox::pipeline {

// Keep the numeric label separate from ObjectDetection, which qtivoverlay
// would render with the track ID appended to the category label.
inline constexpr char kPpeTrackRoiParam[] = "AiboxPersonTracking";
inline constexpr char kPpeTrackIdField[] = "tracking-id";

// Add ByteTrack IDs to the original human and gesture ROI metadata after PPE alignment.
// The probe and its per-camera trackers are owned by the PPE metamux source pad.
bool AttachPpeTracking(GstElement* ppe_metamux,
                       const std::vector<std::string>& cameras, std::string* error);

}  // namespace aibox::pipeline
