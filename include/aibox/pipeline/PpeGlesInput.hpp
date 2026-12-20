#pragma once
#include <gst/gst.h>

namespace aibox::pipeline {
bool AttachTrackedGlesOverlay(GstElement* overlay);
}
