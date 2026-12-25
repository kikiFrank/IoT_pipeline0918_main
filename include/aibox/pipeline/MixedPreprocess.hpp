#pragma once

#include <gst/gst.h>
#include <string>
#include <vector>

namespace aibox::pipeline {

// The TimeMux scheduler has already selected exactly one frame. Dispatch it
// synchronously to its camera's converter without a queue or a pixel copy.
GstElement* NewRawRouter(const std::string& name, const std::vector<std::string>& cameras);

// One converter per camera, one tensor stream and one paired post output per stage.
bool AttachMixedPairing(const std::vector<GstElement*>& converters, GstElement* funnel,
                        GstElement* post);

}  // namespace aibox::pipeline
