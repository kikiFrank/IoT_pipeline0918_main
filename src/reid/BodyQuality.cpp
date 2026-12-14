#include "aibox/reid/BodyQuality.hpp"

#include <algorithm>
#include <cmath>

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
    // Normalize crop height as in the reference. Very wide inputs stay bounded.
    const unsigned w = std::clamp(static_cast<unsigned>(std::lround(width * 128. / height)), 1u, 256u);
    constexpr unsigned h = 128;
    std::vector<double> gray(size_t{w} * h);
    const auto luminance = [&](unsigned x, unsigned y) {
        const auto* p = rgb.data() + (size_t{y} * width + x) * 3;
        return .299 * p[0] + .587 * p[1] + .114 * p[2];
    };
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            const auto x0 = x * width / w, y0 = y * height / h;
            const auto x1 = std::max(x0 + 1, (x + 1) * width / w);
            const auto y1 = std::max(y0 + 1, (y + 1) * height / h);
            double sum = 0;
            for (auto row = y0; row < y1; ++row)
                for (auto col = x0; col < x1; ++col) sum += luminance(col, row);
            gray[y*w+x] = sum / ((x1-x0)*(y1-y0));
        }
    }
    double sum = 0, squares = 0;
    for (unsigned y = 0; y < h; ++y) {
        const auto up = y ? y-1 : 1, down = y+1 < h ? y+1 : h-2;
        for (unsigned x = 0; x < w; ++x) {
            const auto left = x ? x-1 : (w > 1 ? 1u : 0u);
            const auto right = x+1 < w ? x+1 : (w > 1 ? w-2 : 0u);
            const auto l = gray[up*w+x] + gray[down*w+x] + gray[y*w+left] + gray[y*w+right] -
                           4 * gray[y*w+x];
            sum += l;
            squares += l*l;
        }
    }
    const auto mean = sum / gray.size();
    return std::max(0., squares / gray.size() - mean*mean);
}

}  // namespace aibox::reid
