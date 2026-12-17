#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <functional>
#include <memory>
#include <string_view>

namespace aibox::adaface {

class AdaFaceClient {
public:
    using ResultCallback = std::function<void(const Result&)>;
    // The writer borrows the given fd until it returns and waits for the GPU to
    // finish reading the frame and writing the tensor.
    using Writer = std::function<TensorWrite(uint64_t session, uint32_t slot, int fd, uint32_t bytes)>;

    static AdaFaceClient* Get(Model model = Model::AdaFace);
    ~AdaFaceClient();

    bool CanSubmit(std::string_view camera);
    bool Submit(std::string_view camera, uint64_t frame, uint64_t pts,
                int64_t sample_us, uint32_t face, Writer writer, ResultCallback result,
                bool adaptive = false);

private:
    AdaFaceClient(const char* socket, int interval_ms, Model model);
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace aibox::adaface
