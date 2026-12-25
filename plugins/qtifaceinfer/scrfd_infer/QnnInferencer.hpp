/// @file QnnInferencer.hpp
/// @brief 纯 C++ QNN SDK 推理封装 (无 GStreamer 依赖)
///
/// 仅支持 cached .bin 模型 (contextCreateFromBinary)
/// 支持任意数量输出 tensor (无 GST_ML_MAX_TENSORS=8 限制)
/// 自动反量化: UFIXED_POINT_8/16 → float32
///
/// 参考: gst-plugin-faceqnn/ml-faceqnn-engine.cc
///
/// 用法:
///   QnnInferencer qnn;
///   qnn.Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so", "model.bin");
///   qnn.Execute(input_float32, input_bytes);
///   const float* scores = qnn.GetOutputData(0);
///   qnn.Destroy();

#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "../async/stage_reporter.hpp"

namespace face_infer {

struct ScrfdInput {
    enum class Format { Unsupported, Legacy, U16Nhwc };
    Format format = Format::Unsupported;
    float inverse_quant_scale = 0.0f;
    int32_t offset = 0;
};

class QnnInferencer {
public:
    QnnInferencer() = default;
    ~QnnInferencer();
    QnnInferencer(const QnnInferencer&) = delete;
    QnnInferencer& operator=(const QnnInferencer&) = delete;

    /// 加载 QNN 后端 + 系统库 + 模型, 分配所有 tensor 缓冲区
    /// @param device_id HTP core id (0/1). Falls back to default device if
    ///                  the platform does not enumerate that id.
    bool Init(const std::string& backend_path,   // /usr/lib/libQnnHtp.so
              const std::string& system_path,     // /usr/lib/libQnnSystem.so
              const std::string& model_path,      // .bin cached model
              int device_id = 0);

    // Borrowed writable buffer for the owning SCRFD worker. Fill all bytes
    // before Execute() and never retain the pointer across Destroy().
    void* NativeU16Input(size_t bytes);
    struct CopyStats {
        uint64_t bytes = 0;
        uint64_t us = 0;
    };
    bool Execute(const void* input_data, size_t input_bytes, CopyStats* copy = nullptr);

    // One fixed OpenCL output DMA-BUF per synchronous SCRFD worker. The owner
    // must keep the allocation alive until Destroy() releases this context.
    bool RegisterSharedInput(int fd, size_t bytes);
    bool ExecuteSharedInput(int fd);

    ScrfdInput GetScrfdInput() const;

    /// 获取第 tensor_idx 个输出的 float32 数据指针
    const float* GetOutputData(uint32_t tensor_idx) const;
    /// 获取第 tensor_idx 个输出的元素数 (floats)
    uint32_t GetOutputTensorSize(uint32_t tensor_idx) const;
    int FindOutputTensor(uint32_t rows, uint32_t columns) const;
    /// 输出 tensor 总数
    uint32_t GetNumOutputTensors() const;
    /// 输出 tensor 名称
    std::string GetOutputTensorName(uint32_t tensor_idx) const;

    /// Diagnostic stage hooks (QNN_COPY / GRAPH_EXECUTE / DEQUANT); no-op when empty.
    void SetStageCallback(std::function<void(face_async::FaceStage, bool)> cb) {
        stage_cb_ = std::move(cb);
    }

    void Destroy();

private:
    bool ExecuteGraph(bool shared);
    std::function<void(face_async::FaceStage, bool)> stage_cb_;
    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
};

}  // namespace face_infer
