#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <algorithm>
#include <cmath>

namespace aibox::adaface {

inline bool NormalizeEmbedding(const float* data, Result& result) {
    if (!data) return false;
    double norm_squared = 0.0;
    for (std::size_t i = 0; i < result.embedding.size(); ++i) {
        const double value = data[i];
        if (!std::isfinite(value)) return false;
        norm_squared += value * value;
    }
    if (norm_squared <= 0.0) return false;
    const auto inverse_norm = 1.0 / std::sqrt(norm_squared);
    std::transform(data, data + result.embedding.size(), result.embedding.begin(),
                   [inverse_norm](float value) { return static_cast<float>(value * inverse_norm); });
    return true;
}

}  // namespace aibox::adaface
