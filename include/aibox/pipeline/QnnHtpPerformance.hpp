#pragma once

#include <memory>

#include <gst/gst.h>

namespace aibox::pipeline {

class QnnHtpPerformance {
 public:
  QnnHtpPerformance();
  ~QnnHtpPerformance();

  GstStateChangeReturn StartPipeline(GstElement* pipeline);

 private:
  struct Vote;
  std::unique_ptr<Vote> vote_;
};

}  // namespace aibox::pipeline
