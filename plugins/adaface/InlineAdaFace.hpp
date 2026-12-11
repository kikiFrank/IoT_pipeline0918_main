#pragma once

#include "AdaFaceProducer.hpp"
#include "FacePrecheck.hpp"
#include <vector>

namespace aibox::adaface {

class InlineAdaFace {
public:
    struct Candidate {
        float x1, y1, x2, y2;
        float landmarks[5][2];
        uint32_t index;
    };

    static std::shared_ptr<InlineAdaFace> Open(const char* model, uint32_t device,
                                               int sample_ms);
    ~InlineAdaFace();

    void Submit(Producer& producer, cl_command_queue queue, const FrameView& frame,
                const std::vector<Candidate>& faces, std::function<bool()> current,
                Producer::ResultCallback ready);

private:
    InlineAdaFace();
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace aibox::adaface
