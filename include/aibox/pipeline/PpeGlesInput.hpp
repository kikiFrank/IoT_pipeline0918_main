#pragma once
#include <gst/gst.h>

namespace aibox::pipeline {
bool AttachRenderSplit(GstElement* face);
bool AttachTrackedGlesOverlay(GstElement* overlay);
}
