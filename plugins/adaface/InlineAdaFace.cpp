#include "InlineAdaFace.hpp"

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
#include "FacePrecheck.hpp"
#include "arcface_infer/QnnInferencer.hpp"
#include "aibox/face/EmbeddingTensor.hpp"
#include "aibox/util/TimingStats.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <unistd.h>
#endif

namespace aibox::adaface {

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
namespace {
constexpr const char* kFiqaBin = "ediffiqa_t_w16a16_qcs9075_bgr_nhwc.bin";

std::string FiqaModelPath(const std::string& adaface_model) {
    const auto* configured = std::getenv("AIBOX_EDIFFIQA_MODEL");
    if (configured && *configured) return configured;
    const auto* tracking = std::getenv("AIBOX_TRACKS_ENABLED");
    if (!tracking || std::strcmp(tracking, "1") != 0) return {};
    const auto pos = adaface_model.find_last_of('/');
    const std::string path = adaface_model.substr(0, pos + 1) + kFiqaBin;
    return access(path.c_str(), F_OK) == 0 ? path : std::string{};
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
        ResultCallback ready;
        std::function<bool(const ScoredResult&)> admit;
    };

    arcface_infer::QnnInferencer qnn;
    std::unique_ptr<arcface_infer::QnnInferencer> fiqa;
    Batch pending;
    std::unordered_map<std::string, int64_t> last_sample;
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    int64_t interval_us = 0;
    bool preparing = false;
    bool trace = false;
    std::atomic_bool stopped{false};
    TimingStats fiqa_timing, adaface_timing;

    static uint64_t Us() {
        using namespace std::chrono;
        return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    }

    ~State() {
        {
            std::lock_guard lock(mutex);
            stopped.store(true);
        }
        wake.notify_one();
        if (worker.joinable()) worker.join();
        fiqa_timing.Report("face_fiqa");
        adaface_timing.Report("face_adaface");
    }

    bool Start(const char* model, uint32_t device, int sample_ms) {
        interval_us = int64_t{sample_ms} * 1000;
        const auto* trace_env = std::getenv("AIBOX_ADAFACE_META_TRACE");
        trace = trace_env && std::strcmp(trace_env, "1") == 0;
        if (!qnn.Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so", model, device) ||
            !qnn.IsNativeFaceInputCompatible()) return false;
        const std::string quality_model = FiqaModelPath(model);
        if (!quality_model.empty()) {
            fiqa = std::make_unique<arcface_infer::QnnInferencer>();
            if (!fiqa->Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so", quality_model, device) ||
                !fiqa->IsNativeFiqaCompatible()) {
                std::fprintf(stderr, "[EDIFFIQA_ERROR] incompatible or unavailable BGR model: %s\n",
                             quality_model.c_str());
                return false;
            }
            std::fprintf(stderr, "[EDIFFIQA_READY] device=%u tensor_bytes=%u model=%s\n",
                         device, kTensorBytes, quality_model.c_str());
        } else {
            std::fprintf(stderr, "[ADAFACE_INLINE] no FIQA model configured or found alongside AdaFace\n");
        }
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
        unsigned failures = 0, quality_failures = 0;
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
                ScoredResult result{};
                result.request = batch.frame;
                result.request.face_index = tensor.face_index;
                result.aligned_bgr = tensor.data.get();
                if (fiqa) {
                    const auto began = Us();
                    const auto* raw = fiqa->ExecuteNativeInput(tensor.data.get(), kTensorBytes)
                        ? fiqa->GetOutputData(0) : nullptr;
                    fiqa_timing.Add(Us() - began);
                    if (!raw || !std::isfinite(*raw)) {
                        if (quality_failures++ == 0)
                            std::fprintf(stderr, "[EDIFFIQA_ERROR] inference failed or non-finite score\n");
                        continue;
                    }
                    result.quality = *raw;
                }
                if (batch.admit && (!fiqa || !batch.admit(result))) continue;
                const auto began = Us();
                const bool valid = qnn.ExecuteNativeInput(tensor.data.get(), kTensorBytes) &&
                    NormalizeEmbedding(qnn.GetOutputData(0), result);
                adaface_timing.Add(Us() - began);
                if (valid) {
                    try {
                        if (stopped || !batch.current()) break;
                        if (trace && fiqa)
                            std::fprintf(stderr,
                                "[EDIFFIQA_RESULT] camera=%s frame=%llu face=%u raw=%.6f\n",
                                result.request.camera_id,
                                static_cast<unsigned long long>(result.request.frame_id),
                                result.request.face_index, result.quality);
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
                            ResultCallback ready, std::function<bool(const ScoredResult&)> admit) {
#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    if (!current || !ready || faces.empty() || frame.camera_id.empty() || frame.camera_id.size() >= kCameraIdSize) return;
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
    batch.admit = std::move(admit);
    try {
        batch.inputs.reserve(faces.size());
        for (const auto& face : faces) {
            if (!batch.current()) break;
            if (!ValidFaceBox(face.x1, face.y1, face.x2, face.y2, frame.width, frame.height))
                continue;
            std::unique_ptr<uint16_t[]> tensor(new uint16_t[kTensorBytes / sizeof(uint16_t)]);
            const auto written = producer.ReadNativeTensor(queue, frame, face.landmarks, tensor.get());
            if (written != TensorWrite::Complete) {
                if (written == TensorWrite::Uncertain) {
                    std::fprintf(stderr, "[ADAFACE_INLINE] GPU did not confirm completion\n");
                    break;
                }
                continue;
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
    (void)admit;
#endif
}

}  // namespace aibox::adaface
