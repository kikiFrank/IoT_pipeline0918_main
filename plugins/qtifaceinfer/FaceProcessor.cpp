/// @file FaceProcessor.cpp
/// @brief FaceProcessor 编排类实现

#include "FaceProcessor.hpp"
#include "mem_management/dma_sync_guard.hpp"

#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace face_infer {

FaceProcessor::~FaceProcessor() {
    Destroy();
}

bool FaceProcessor::Init(const FaceProcessorConfig& config) {
    if (initialized_) {
        fprintf(stderr, "[FaceProcessor] Already initialized\n");
        return false;
    }
    config_ = config;

    // ① OpenCL 加载器 (单例)
    ocl_ = OpenClLoader::Get();
    if (!ocl_) {
        fprintf(stderr, "[FaceProcessor] OpenClLoader::Get() failed\n");
        return false;
    }

    // Load the model first so OpenCL can write its native tensor format.
    fprintf(stderr, "[FaceProcessor] SCRFD HTP backend-device-id=%d\n",
            config_.backend_device_id);
    if (!scrfd_qnn_.Init(config_.qnn_backend, config_.qnn_system,
                          config_.scrfd_model, config_.backend_device_id)) {
        fprintf(stderr, "[FaceProcessor] SCRFD QnnInferencer::Init failed\n");
        return false;
    }
    scrfd_input_ = scrfd_qnn_.GetScrfdInput();
    if (scrfd_input_.format == ScrfdInput::Format::Unsupported ||
        scrfd_qnn_.GetNumOutputTensors() < scrfd_outputs_.size()) {
        fprintf(stderr, "[FaceProcessor] Unsupported SCRFD input or output count\n");
        scrfd_qnn_.Destroy();
        return false;
    }
    const bool native_u16 = scrfd_input_.format == ScrfdInput::Format::U16Nhwc;
    constexpr uint32_t channels[] = {1, 4, 10};
    for (size_t i = 0; i < scrfd_outputs_.size(); ++i) {
        const uint32_t rows = ScrfdTensorMap::anchor_count[i / 3];
        const uint32_t cols = channels[i % 3];
        const int index = native_u16 ? scrfd_qnn_.FindOutputTensor(rows, cols) : static_cast<int>(i);
        if (index < 0 || scrfd_qnn_.GetOutputTensorSize(static_cast<uint32_t>(index)) != rows * cols) {
            fprintf(stderr, "[FaceProcessor] Missing SCRFD output [%u,%u]\n", rows, cols);
            scrfd_qnn_.Destroy();
            return false;
        }
        scrfd_outputs_[i] = static_cast<uint32_t>(index);
    }
    if (!gpu_.Init(config_.opencl_kernel_path, ocl_, native_u16)) {
        fprintf(stderr, "[FaceProcessor] FacePreprocess::Init failed\n");
        scrfd_qnn_.Destroy();
        return false;
    }
    fprintf(stderr, "[FaceProcessor] SCRFD QNN initialized (%s, %u output tensors)\n",
            native_u16 ? "centered NHWC U16" : "legacy NCHW", scrfd_qnn_.GetNumOutputTensors());

    // ④ ArcFace QNN (可选)
    arcface_enabled_ = !config_.arcface_model.empty();
    if (arcface_enabled_) {
        if (!arcface_.Init(config_.qnn_backend, config_.qnn_system,
                           config_.arcface_model)) {
            fprintf(stderr, "[FaceProcessor] ArcFace Init failed, "
                            "falling back to detection-only\n");
            arcface_enabled_ = false;
        } else {
            fprintf(stderr, "[FaceProcessor] ArcFace initialized\n");
        }
    } else {
        fprintf(stderr, "[FaceProcessor] ArcFace disabled (no model path)\n");
    }

    const auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    };
    shared_input_ = enabled("AIBOX_SCRFD_MEMHANDLE");
    direct_input_ = native_u16 && !shared_input_ && enabled("AIBOX_SCRFD_DIRECT_INPUT");
    verify_shared_frames_ = shared_input_ && enabled("AIBOX_SCRFD_VERIFY_MEMHANDLE") ? 3 : 0;
    if (shared_input_ && (!native_u16 || !scrfd_qnn_.RegisterSharedInput(
            gpu_.ScrfdOutFd(), FacePreprocess::kScrfdOutputElements * sizeof(uint16_t)))) {
        fprintf(stderr, "[FaceProcessor] Requested SCRFD MEMHANDLE unavailable\n");
        arcface_.Destroy();
        scrfd_qnn_.Destroy();
        gpu_.Destroy();
        return false;
    }
    copy_stats_ = native_u16 && enabled("AIBOX_COPY_STATS");
    copies_ = {};
    if (direct_input_ || copy_stats_ || shared_input_) {
        fprintf(stderr, "[FaceProcessor] worker=%p SCRFD direct_input=%d copy_stats=%d memhandle=%d\n",
                static_cast<void*>(this), direct_input_, copy_stats_, shared_input_);
    }
    if (!native_u16)
        scrfd_cpu_copy_.resize(FacePreprocess::kScrfdOutputElements);
    else if (!direct_input_ && !shared_input_)
        scrfd_u16_copy_.resize(FacePreprocess::kScrfdOutputElements);
    if (arcface_enabled_)
        arcface_cpu_copy_.resize(FacePreprocess::kArcfaceOutputFloats);

    initialized_ = true;
    fprintf(stderr, "[FaceProcessor] Init complete (SCRFD + %s)\n",
            arcface_enabled_ ? "ArcFace" : "detection-only");
    return true;
}

std::vector<FaceResult> FaceProcessor::ProcessFrame(
        cl_mem nv12_cl, const FramePlaneInfo& plane) {

    std::vector<FaceResult> results;
    if (!initialized_) {
        throw std::runtime_error("FaceProcessor is not initialized");
    }

    // Phase A: SCRFD 全帧检测
    std::vector<FaceDetection> dets = DetectFaces(nv12_cl, plane);
    if (dets.empty()) return results;

    results.resize(dets.size());

    for (size_t i = 0; i < dets.size(); i++) {
        results[i].det = dets[i];

        // Phase B: ArcFace 嵌入提取 (如果启用)
        if (arcface_enabled_) {
            if (!ExtractEmbedding(nv12_cl, plane, dets[i],
                                  results[i].embedding)) {
                memset(results[i].embedding, 0,
                       sizeof(float) * kFaceEmbeddingDim);
            }
        } else {
            memset(results[i].embedding, 0,
                   sizeof(float) * kFaceEmbeddingDim);
        }
    }

    return results;
}

std::vector<FaceResult> FaceProcessor::ProcessAtlas(
        cl_mem nv12_cl, const FramePlaneInfo& plane,
        const std::vector<face_async::PersonBox>& people) {
    if (!initialized_) throw std::runtime_error("FaceProcessor is not initialized");
    if (people.empty()) return {};
    const auto tiles = atlas::Plan(people, plane.width, plane.height);
    if (tiles.empty()) return {};

    const auto faces = DetectFaces(nv12_cl, plane, &tiles);
    std::vector<FaceResult> results(faces.size());
    for (size_t i = 0; i < faces.size(); ++i) results[i].det = faces[i];
    atlas_people_ += people.size();
    atlas_tiles_ += tiles.size();
    atlas_faces_ += faces.size();
    if (++atlas_frames_ == 1 || atlas_frames_ % 512 == 0) {
        fprintf(stderr, "[SCRFD_ATLAS] worker=%p frames=%llu people=%llu tiles=%llu faces=%llu\n",
                static_cast<void*>(this), static_cast<unsigned long long>(atlas_frames_),
                static_cast<unsigned long long>(atlas_people_), static_cast<unsigned long long>(atlas_tiles_),
                static_cast<unsigned long long>(atlas_faces_));
    }
    return results;
}

// ---- Phase A: SCRFD ----

std::vector<FaceDetection> FaceProcessor::DetectFaces(
        cl_mem nv12_cl, const FramePlaneInfo& plane, const std::vector<atlas::Tile>* tiles) {

    std::vector<FaceDetection> dets;

    if (plane.width < 2 || plane.height < 2) throw std::runtime_error("Invalid SCRFD frame dimensions");
    const bool native_u16 = scrfd_input_.format == ScrfdInput::Format::U16Nhwc;
    const auto letterbox = MakeScrfdLetterbox(plane.width, plane.height, native_u16);
    const void* scrfd_input = gpu_.RunScrfd(nv12_cl, plane, letterbox,
        scrfd_input_.inverse_quant_scale, scrfd_input_.offset, tiles);
    if (!scrfd_input) {
        throw std::runtime_error("SCRFD OpenCL preprocessing failed");
    }

    // CPU-consume GPU output under DMA sync, then drop the lock before HTP.
    const size_t input_bytes =
        FacePreprocess::kScrfdOutputElements * (native_u16 ? sizeof(uint16_t) : sizeof(float));
    const bool verify = shared_input_ ? verify_shared_frames_ > 0 : copy_stats_ && copies_.frames == 0;
    QnnInferencer::CopyStats copy;
    uint64_t dma_us = 0;
    // RunScrfd has finished the OpenCL queue. This worker alone owns the
    // output FD and reuses it only after synchronous graphExecute returns.
    if (shared_input_ && !scrfd_qnn_.ExecuteSharedInput(gpu_.ScrfdOutFd()))
        throw std::runtime_error("SCRFD MEMHANDLE execution failed");
    if (!shared_input_ || verify) {
        // Test-only replay occurs AFTER the shared execution, so a CPU map or
        // cache flush cannot mask an OpenCL-to-HTP coherence issue.
        std::vector<std::vector<float>> reference;
        if (shared_input_) {
            for (const auto i : scrfd_outputs_) {
                const float* data = scrfd_qnn_.GetOutputData(i);
                if (!data) throw std::runtime_error("SCRFD MEMHANDLE missing output");
                reference.emplace_back(data, data + scrfd_qnn_.GetOutputTensorSize(i));
            }
        }
        void* snapshot = native_u16 ? static_cast<void*>(scrfd_u16_copy_.data())
                                   : static_cast<void*>(scrfd_cpu_copy_.data());
        if (direct_input_ || shared_input_) {
            snapshot = scrfd_qnn_.NativeU16Input(input_bytes);
            if (!snapshot) throw std::runtime_error("Invalid SCRFD U16 client buffer");
        }
        using Clock = std::chrono::steady_clock;
        const auto start = copy_stats_ ? Clock::now() : Clock::time_point{};
        if (stage_cb_) stage_cb_(face_async::FaceStage::DMA_SYNC, true);
        {
            DmaSyncGuard scrfd_cpu(gpu_.ScrfdOutFd());
            std::memcpy(snapshot, scrfd_input, input_bytes);
            if (verify && std::memcmp(snapshot, scrfd_input, input_bytes) != 0)
                throw std::runtime_error("SCRFD DMA input verification failed");
        }
        if (stage_cb_) stage_cb_(face_async::FaceStage::DMA_SYNC, false);
        if (copy_stats_) dma_us = std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - start).count();
        if (!scrfd_qnn_.Execute(snapshot, input_bytes, copy_stats_ ? &copy : nullptr))
            throw std::runtime_error("SCRFD QNN execution failed");
        if (shared_input_) {
            for (size_t i = 0; i < reference.size(); ++i) {
                const auto* raw = scrfd_qnn_.GetOutputData(scrfd_outputs_[i]);
                if (!raw || std::memcmp(reference[i].data(), raw, reference[i].size() * sizeof(float)))
                    throw std::runtime_error("SCRFD MEMHANDLE vs RAW output mismatch");
            }
            --verify_shared_frames_;
            fprintf(stderr, "[SCRFD_VERIFY] worker=%p memhandle=1 identical=9 remaining=%u\n",
                    static_cast<void*>(this), verify_shared_frames_);
        }
    }

    // ③ 收集 9 个输出 tensor 指针
    const float* output_tensors[9];
    for (size_t i = 0; i < scrfd_outputs_.size(); ++i) {
        output_tensors[i] = scrfd_qnn_.GetOutputData(scrfd_outputs_[i]);
        if (!output_tensors[i]) {
            throw std::runtime_error("Missing SCRFD output data");
        }
    }

    // ④ 解码 + NMS
    if (stage_cb_) stage_cb_(face_async::FaceStage::SCRFD_DECODE, true);
    if (tiles) {
        // Identity geometry keeps all coordinates in tensor space. Delay NMS
        // and the output metadata limit until after seam and padding removal.
        constexpr auto& anchors = ScrfdTensorMap::anchor_count;
        constexpr int capacity = anchors[0] + anchors[1] + anchors[2];
        atlas_decoded_.resize(capacity);
        const auto identity = MakeScrfdLetterbox(kScrfdInputSize, kScrfdInputSize, true);
        const int count = ScrfdDecode(output_tensors, identity, kScrfdInputSize, kScrfdInputSize,
                                      config_.conf_threshold, 1.f, atlas_decoded_.data(), capacity);
        dets = atlas::RestoreAll(*tiles, atlas_decoded_.data(), count, config_.nms_threshold);
    } else {
        const int max_dets = std::min(config_.max_faces, kFaceMaxDetections);
        dets.resize(max_dets);
        const int count = ScrfdDecode(output_tensors, letterbox,
                                      static_cast<int>(plane.width),
                                      static_cast<int>(plane.height),
                                      config_.conf_threshold, config_.nms_threshold,
                                      dets.data(), max_dets);
        dets.resize(count);
    }
    if (stage_cb_) stage_cb_(face_async::FaceStage::SCRFD_DECODE, false);

    if (copy_stats_) {
        if (!shared_input_ || verify) copies_.dma_bytes += input_bytes;
        copies_.dma_us += dma_us;
        copies_.qnn_bytes += copy.bytes;
        copies_.qnn_us += copy.us;
        copies_.faces += dets.size();
        copies_.verified += verify;
        if (++copies_.frames == 256) {
            fprintf(stderr, "[SCRFD_COPY] worker=%p direct=%d frames=%u dma_bytes=%llu "
                    "qnn_copy_bytes=%llu dma_us=%llu qnn_copy_us=%llu faces=%u verify=%u memhandle=%d\n",
                    static_cast<void*>(this), direct_input_, copies_.frames,
                    static_cast<unsigned long long>(copies_.dma_bytes),
                    static_cast<unsigned long long>(copies_.qnn_bytes),
                    static_cast<unsigned long long>(copies_.dma_us),
                    static_cast<unsigned long long>(copies_.qnn_us),
                    copies_.faces, copies_.verified, shared_input_);
            copies_ = {};
        }
    }
    return dets;
}

// ---- Phase B: ArcFace 单人脸嵌入提取 ----

bool FaceProcessor::ExtractEmbedding(
        cl_mem nv12_cl, const FramePlaneInfo& plane,
        const FaceDetection& det,
        float out_embedding[kFaceEmbeddingDim]) {

    // ⑤ Umeyama 逆仿射
    float inv[6];
    ComputeInverseAffine(det.landmarks, inv);

    // ⑥ GPU 仿射裁剪: NV12 → NCHW 112×112
    const float* arcface_input = gpu_.RunArcface(nv12_cl, plane, inv);
    if (!arcface_input) {
        fprintf(stderr, "[FaceProcessor] RunArcface failed\n");
        return false;
    }

    const size_t input_bytes =
        FacePreprocess::kArcfaceOutputFloats * sizeof(float);
    {
        if (stage_cb_) stage_cb_(face_async::FaceStage::DMA_SYNC, true);
        DmaSyncGuard arcface_cpu(gpu_.ArcfaceOutFd());
        std::memcpy(arcface_cpu_copy_.data(), arcface_input, input_bytes);
        if (stage_cb_) stage_cb_(face_async::FaceStage::DMA_SYNC, false);
    }

    // ⑦ QNN ArcFace 推理 + L2 归一化
    if (!arcface_.Infer(arcface_cpu_copy_.data(), out_embedding)) {
        fprintf(stderr, "[FaceProcessor] ArcFace Infer failed\n");
        return false;
    }

    return true;
}

float FaceProcessor::Similarity(const float* emb1, const float* emb2) {
    return arcface_infer::ArcFaceInfer::Similarity(emb1, emb2);
}

cl_context FaceProcessor::GetContext() const {
    return gpu_.GetContext();
}

void FaceProcessor::Destroy() {
    if (!initialized_) return;

    arcface_.Destroy();
    scrfd_qnn_.Destroy();
    gpu_.Destroy();
    scrfd_cpu_copy_.clear();
    scrfd_u16_copy_.clear();
    arcface_cpu_copy_.clear();

    initialized_ = false;
    arcface_enabled_ = false;
    fprintf(stderr, "[FaceProcessor] Destroyed\n");
}

}  // namespace face_infer
