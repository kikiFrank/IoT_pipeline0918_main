#include "aibox/reid/BodyQuality.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace aibox::reid {

BodyQuality EvaluateBodyQuality(unsigned width, unsigned height, double detection,
                                double occlusion, double variance) {
    BodyQuality q{};
    if (!width || !height || !std::isfinite(detection) || !std::isfinite(occlusion) ||
        !std::isfinite(variance)) return q;
    q.size = std::sqrt(std::min(1., height / 192.) * std::min(1., width / 72.));
    const double aspect = double(height) / width;
    q.aspect = aspect >= 1.5 && aspect <= 4. ? 1. : aspect >= 1. && aspect <= 5.5 ? .7 : .4;
    q.sharpness = std::clamp(variance / 100., 0., 1.);
    q.detection = std::clamp(detection, 0., 1.);
    q.occlusion_iou = std::clamp(occlusion, 0., 1.);
    q.body = (.4 * q.size + .2 * q.aspect + .2 * q.sharpness + .2 * q.detection) *
             (1. - .5 * q.occlusion_iou);
    return q;
}

double BodySharpness(const std::vector<uint8_t>& rgb, unsigned width, unsigned height) {
    if (!width || !height || width > 256 || height > 256 ||
        rgb.size() != size_t{width} * height * 3) return 0.;
    const cv::Mat image(height, width, CV_8UC3, const_cast<uint8_t*>(rgb.data()));
    cv::Mat scaled, gray, laplacian;
    constexpr int normalized_height = 128;
    if (height == normalized_height) {
        scaled = image;
    } else {
        const int w = std::max(1, cvRound(width * (double(normalized_height) / height)));
        cv::resize(image, scaled, cv::Size(w, normalized_height), 0, 0, cv::INTER_AREA);
    }
    cv::cvtColor(scaled, gray, cv::COLOR_RGB2GRAY);
    cv::Laplacian(gray, laplacian, CV_64F);
    cv::Scalar mean, deviation;
    cv::meanStdDev(laplacian, mean, deviation);
    return deviation[0] * deviation[0];
}

}  // namespace aibox::reid
