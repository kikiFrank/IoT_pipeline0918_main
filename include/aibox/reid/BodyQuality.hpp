#pragma once

#include <cstdint>
#include <vector>

namespace aibox::reid {

struct BodyQuality {
    double body = 0;
    double size = 0;
    double aspect = 0;
    double sharpness = 0;
    double detection = 0;
    double occlusion_iou = 0;
};

BodyQuality EvaluateBodyQuality(unsigned width, unsigned height, double detection,
                                double occlusion, double laplacian_variance);
double BodySharpness(const std::vector<uint8_t>& rgb, unsigned width, unsigned height);

}  // namespace aibox::reid
