#include "InlineAdaFace.hpp"

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
#include "arcface_infer/QnnInferencer.hpp"
#include "aibox/face/EmbeddingTensor.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#endif

namespace aibox::adaface {

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
namespace {
struct PixelQuality {
    double dark = 0, bright = 0, sharpness = 0;
};

PixelQuality MeasurePixels(const uint16_t* tensor, const FacePrecheck& quality,
                           uint32_t width, uint32_t height) {
    constexpr int side = 56, tensor_width = 112;
    std::array<float, side * side> luminance{};
    std::array<bool, side * side> valid{};
    unsigned pixels = 0, dark = 0, bright = 0, edges = 0;
    double sum = 0, squared = 0;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int i = y * side + x;
            if (!quality.CanSample(x + 28, y + 48, width, height)) continue;
            valid[i] = true;
            const auto* bgr = tensor + ((y + 48) * tensor_width + x + 28) * 3;
            // Current AdaFace tensor encodes BGR values 0..255 as U16 0..65535.
            luminance[i] = (0.114f*bgr[0] + 0.587f*bgr[1] + 0.299f*bgr[2]) / 257.0f;
            dark += luminance[i] <= 20.0f;
            bright += luminance[i] >= 235.0f;
            ++pixels;
        }
    }
    for (int y = 1; y < side - 1; ++y) {
        for (int x = 1; x < side - 1; ++x) {
            const int i = y * side + x;
            if (!(valid[i] && valid[i-1] && valid[i+1] && valid[i-side] && valid[i+side]))
                continue;
            const double lap = luminance[i-1] + luminance[i+1] + luminance[i-side] +
                               luminance[i+side] - 4.0*luminance[i];
            sum += lap;
            squared += lap*lap;
            ++edges;
        }
    }
    return {pixels ? double(dark)/pixels : 0, pixels ? double(bright)/pixels : 0,
            edges ? squared/edges - (sum/edges)*(sum/edges) : 0};
}
}  // namespace

struct InlineAdaFace::State {
    struct Tensor {
        uint32_t face_index = 0;
        std::unique_ptr<uint16_t[]> data;
    };
    struct Batch {
        Request frame{};
        std::vector<Tensor> inputs;
        std::function<bool()> current;
        Producer::ResultCallback ready;
    };

    arcface_infer::QnnInferencer qnn;
    Batch pending;
    std::unordered_map<std::string, int64_t> last_sample;
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    int64_t interval_us = 0;
    bool preparing = false;
    bool trace_precheck = false;
    std::atomic_bool stopped{false};

    ~State() {
        {
            std::lock_guard lock(mutex);
            stopped.store(true);
        }
        wake.notify_one();
        if (worker.joinable()) worker.join();
    }

    bool Start(const char* model, uint32_t device, int sample_ms) {
        interval_us = int64_t{sample_ms} * 1000;
        const auto* trace = std::getenv("AIBOX_ADAFACE_PRECHECK_TRACE");
        trace_precheck = trace && std::strcmp(trace, "1") == 0;
        if (!qnn.Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so", model, device) ||
            !qnn.IsNativeFaceInputCompatible()) return false;
        worker = std::thread(&State::Run, this);
        std::fprintf(stderr, "[ADAFACE_INLINE_READY] pid=%ld device=%u input=raw tensor_bytes=%u\n",
                     static_cast<long>(getpid()), device, kTensorBytes);
        return true;
    }

    bool TryBegin(const std::string& camera, int64_t sample_us) {
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock || stopped || preparing || !pending.inputs.empty()) return false;
        const auto last = last_sample.find(camera);
        if (last != last_sample.end() && sample_us >= last->second &&
            sample_us - last->second < interval_us) return false;
        last_sample[camera] = sample_us;
        preparing = true;
        return true;
    }

    void Complete(Batch batch) {
        {
            std::lock_guard lock(mutex);
            if (!stopped) pending = std::move(batch);
            preparing = false;
        }
        wake.notify_one();
    }

    void Run() {
        unsigned failures = 0;
        while (!stopped) {
            Batch batch;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stopped || !pending.inputs.empty(); });
                if (stopped) return;
                batch = std::move(pending);
                pending = {};
            }
            for (auto& tensor : batch.inputs) {
                if (stopped) return;
                if (!batch.current()) break;
                Result result{};
                result.request = batch.frame;
                result.request.face_index = tensor.face_index;
                if (qnn.ExecuteNativeInput(tensor.data.get(), kTensorBytes) &&
                    NormalizeEmbedding(qnn.GetOutputData(0), result)) {
                    try {
                        batch.ready(result);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "[ADAFACE_INLINE] metadata delivery failed: %s\n", error.what());
                    }
                } else if (failures++ == 0) {
                    std::fprintf(stderr, "[ADAFACE_INLINE] QNN execution or feature validation failed\n");
                }
            }
        }
    }
};

#else
struct InlineAdaFace::State {};
#endif

InlineAdaFace::InlineAdaFace() = default;
InlineAdaFace::~InlineAdaFace() = default;

std::shared_ptr<InlineAdaFace> InlineAdaFace::Open(const char* model, uint32_t device,
                                                   int sample_ms) {
#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    static std::mutex mutex;
    static std::weak_ptr<InlineAdaFace> instance;
    std::lock_guard lock(mutex);
    if (auto current = instance.lock()) return current;
    try {
        auto current = std::shared_ptr<InlineAdaFace>(new InlineAdaFace);
        current->state_ = std::make_unique<State>();
        if (current->state_->Start(model, device, sample_ms)) {
            instance = current;
            return current;
        }
        std::fprintf(stderr, "[ADAFACE_INLINE] initialization failed\n");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[ADAFACE_INLINE] initialization failed: %s\n", error.what());
    }
#else
    (void)model;
    (void)device;
    (void)sample_ms;
#endif
    return {};
}

void InlineAdaFace::Submit(Producer& producer, cl_command_queue queue, const FrameView& frame,
                            const std::vector<Candidate>& faces, std::function<bool()> current,
                            Producer::ResultCallback ready) {
#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    if (faces.empty() || frame.camera_id.empty() || frame.camera_id.size() >= kCameraIdSize) return;
    auto& state = *state_;
    const std::string camera(frame.camera_id);
    if (!state.TryBegin(camera, frame.sample_mono_us)) return;
    State::Batch batch;
    batch.frame.frame_id = frame.frame_id;
    batch.frame.pts_ns = frame.pts_ns;
    batch.frame.sample_mono_us = frame.sample_mono_us;
    std::memcpy(batch.frame.camera_id, camera.data(), camera.size());
    batch.current = std::move(current);
    batch.ready = std::move(ready);
    try {
        batch.inputs.reserve(faces.size());
        for (const auto& face : faces) {
            if (!batch.current()) break;
            const auto quality = CheckFace(face.x1, face.y1, face.x2, face.y2,
                                           face.landmarks, frame.width, frame.height);
            if (!quality.usable) {
                if (state.trace_precheck) {
                    std::fprintf(stderr, "[ADAFACE_PRECHECK] camera=%s frame=%llu face=%u reject=geometry\n",
                                 camera.c_str(), static_cast<unsigned long long>(frame.frame_id), face.index);
                }
                continue;
            }
            std::unique_ptr<uint16_t[]> tensor(new uint16_t[kTensorBytes / sizeof(uint16_t)]);
            const auto written = producer.ReadNativeTensor(queue, frame, face.landmarks, tensor.get());
            if (written != TensorWrite::Complete) {
                if (written == TensorWrite::Uncertain) {
                    std::fprintf(stderr, "[ADAFACE_INLINE] GPU did not confirm completion\n");
                    break;
                }
                continue;
            }
            if (state.trace_precheck) {
                const auto pixels = MeasurePixels(tensor.get(), quality, frame.width, frame.height);
                std::fprintf(stderr,
                    "[ADAFACE_PRECHECK] camera=%s frame=%llu face=%u pts=%llu fit=%.3f side=%.3f coverage=%.3f "
                    "dark=%.3f bright=%.3f sharpness=%.2f\n",
                    camera.c_str(), static_cast<unsigned long long>(frame.frame_id), face.index,
                    static_cast<unsigned long long>(frame.pts_ns),
                    quality.fit_error, quality.side, quality.coverage,
                    pixels.dark, pixels.bright, pixels.sharpness);
            }
            batch.inputs.push_back({face.index, std::move(tensor)});
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[ADAFACE_INLINE] preprocessing failed: %s\n", error.what());
    }
    // Raw frame stays in the SCRFD worker until all GPU reads have completed.
    // The HTP thread only owns the small aligned tensors.
    state.Complete(std::move(batch));
#else
    (void)producer;
    (void)queue;
    (void)frame;
    (void)faces;
    (void)current;
    (void)ready;
#endif
}

}  // namespace aibox::adaface
