#include "aibox/reid/ActorGallery.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <numeric>
#include <sstream>
#include <utility>

namespace aibox::reid {
namespace {

bool Unit(const BodyFeature& feature) {
    const double norm2 = std::inner_product(feature.begin(), feature.end(), feature.begin(), 0.0);
    return std::abs(norm2 - 1) < .001;
}

bool Valid(FaceRect box) {
    return std::isfinite(box.x1) && std::isfinite(box.y1) && std::isfinite(box.x2) &&
           std::isfinite(box.y2) && box.x2 > box.x1 && box.y2 > box.y1;
}

}  // namespace

bool ActorGallery::Load(const std::string& path) {
    slots_ = {};
    decltype(slots_) parsed;
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        // Registration writes one exact slot/label pair and 512 space-separated floats.
        if (line.size() < 5 || line[0] < '1' || line[0] > '3' || line[1] != '\t' ||
            line[3] != '\t' || line.find('\t', 4) != std::string::npos) return false;
        const size_t slot = line[0] - '1';
        if (line[2] != "HKT"[slot]) return false;
        std::istringstream values(line.substr(4));
        values.imbue(std::locale::classic());
        BodyFeature feature;
        for (float& x : feature)
            if (!(values >> x)) return false;
        if (!(values >> std::ws).eof() || !Unit(feature)) return false;
        parsed[slot].push_back(feature);
    }
    if (!input.eof() || input.bad()) return false;
    for (const auto& slot : parsed)
        if (slot.size() < 3) return false;
    slots_ = std::move(parsed);
    return true;
}

ActorMatch ActorGallery::Match(const BodyFeature& feature) const {
    if (!Ready() || !Unit(feature)) return {};
    ActorMatch best;
    float second = -1;
    for (size_t slot = 0; slot < slots_.size(); ++slot) {
        std::array<float, 3> top{-1, -1, -1};
        for (const auto& sample : slots_[slot]) {
            float score = Cosine(sample, feature);
            for (float& entry : top)
                if (score > entry) std::swap(score, entry);
        }
        const float mean = (top[0] + top[1] + top[2]) / 3;
        if (!best.id || mean > best.score) {
            second = best.score;
            best.id = slot + 1;
            best.score = mean;
        } else {
            second = std::max(second, mean);
        }
    }
    best.margin = best.score - second;
    return best;
}

uint32_t FaceOwner(FaceRect face, const std::vector<PersonRect>& people) {
    if (!Valid(face)) return 0;
    const double area = (face.x2 - face.x1) * (face.y2 - face.y1);
    double best = -1, second = -1;
    uint32_t owner = 0;
    for (const auto& [id, box] : people) {
        if (!id || !Valid(box)) continue;
        const double w = std::min(face.x2, box.x2) - std::max(face.x1, box.x1);
        const double h = std::min(face.y2, box.y2) - std::max(face.y1, box.y1);
        if (w <= 0 || h <= 0 || w * h < .75 * area) continue;
        const double x = ((face.x1 + face.x2) * .5 - box.x1) / (box.x2 - box.x1);
        const double y = ((face.y1 + face.y2) * .5 - box.y1) / (box.y2 - box.y1);
        if (y > .5) continue;
        // Two overlapping people can both contain the entire face. Prefer a
        // plausible head position and abstain when the two scores are close.
        const double score = w * h / area - std::hypot(x - .5, y - .15);
        if (score > best) {
            second = best;
            best = score;
            owner = id;
        } else {
            second = std::max(second, score);
        }
    }
    return best - second >= .08 ? owner : 0;
}

}  // namespace aibox::reid
