#pragma once

#include "AdaFaceProducer.hpp"
#include <limits>
#include <vector>

namespace aibox::adaface {

class InlineAdaFace {
public:
    struct Candidate {
        float x1, y1, x2, y2;
        float landmarks[5][2];
        uint32_t index;
    };

    struct ScoredResult : Result {
        // Raw model estimate, including negatives. NaN if FIQA was not enabled.
        float quality = std::numeric_limits<float>::quiet_NaN();
        // Same BGR U16 tensor used by both models. Borrowed only during ready().
        const uint16_t* aligned_bgr = nullptr;
    };
    using ResultCallback = std::function<void(const ScoredResult&)>;

    static std::shared_ptr<InlineAdaFace> Open(const char* model, uint32_t device,
                                               int sample_ms);
    ~InlineAdaFace();

    void Submit(Producer& producer, cl_command_queue queue, const FrameView& frame,
                const std::vector<Candidate>& faces, std::function<bool()> current,
                ResultCallback ready, std::function<bool(const ScoredResult&)> admit = {});

private:
    InlineAdaFace();
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace aibox::adaface
