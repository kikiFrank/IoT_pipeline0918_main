/// @file QnnInferencer.cpp
/// @brief 纯 C++ QNN SDK 推理封装实现
///
/// 从 scrfd_infer/QnnInferencer.cpp 复制, namespace 改为 arcface_infer 以解耦
///
/// 参考: gst-plugin-faceqnn/ml-faceqnn-engine.cc (行号标注见注释)
/// 关键差异: 无 GStreamer 依赖, 无 GST_ML_MAX_TENSORS 限制, 直接支持全部输出 tensor

#include "QnnInferencer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>
#include <string>

#include <dlfcn.h>

#include <QnnInterface.h>
#include <QnnTypes.h>
#include <QnnGraph.h>
#include <QnnContext.h>
#include <QnnBackend.h>
#include <QnnDevice.h>
#include <QnnLog.h>
#include <QnnProfile.h>
#include <QnnMem.h>
#include <System/QnnSystemInterface.h>
#include <System/QnnSystemContext.h>

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
#include <HTP/QnnHtpMem.h>
#include "aibox/face/AdaFaceProtocol.hpp"
#endif

// ============================================================
// QNN Tensor V1/V2 兼容宏 (ml-faceqnn-engine.cc:37-54)
// ============================================================
#if defined(QNN_TENSOR_V2_INIT)
  #define QNN_GET_TENSOR(tensor) ((tensor)->v2)
  #define QNN_TENSOR_VERSION_SUPPORTED(tensor) \
      (((tensor)->version == QNN_TENSOR_VERSION_1) || \
       ((tensor)->version == QNN_TENSOR_VERSION_2))
#elif defined(QNN_TENSOR_V1_INIT)
  #define QNN_GET_TENSOR(tensor) ((tensor)->v1)
  #define QNN_TENSOR_VERSION_SUPPORTED(tensor) \
      ((tensor)->version == QNN_TENSOR_VERSION_1)
#else
  #error "Not supported QNN tensor version!"
#endif

// ============================================================
// System context graph info 版本宏 (ml-faceqnn-engine.cc:56-84)
// ============================================================
#if defined(QNN_SYSTEM_CONTEXT_GRAPH_INFO_V3_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(graphInfo) ((graphInfo)->graphInfoV3)
  #define QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_SUPPORTED(graphInfo) \
      (((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) || \
       ((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) || \
       ((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3))
#elif defined(QNN_SYSTEM_CONTEXT_GRAPH_INFO_V2_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(graphInfo) ((graphInfo)->graphInfoV2)
  #define QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_SUPPORTED(graphInfo) \
      (((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) || \
       ((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2))
#elif defined(QNN_SYSTEM_CONTEXT_GRAPH_INFO_V1_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(graphInfo) ((graphInfo)->graphInfoV1)
  #define QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_SUPPORTED(graphInfo) \
      ((graphInfo)->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1)
#else
  #error "Not supported QNN system context graph info version!"
#endif

// ============================================================
// System context binary info 版本宏 (ml-faceqnn-engine.cc:86-114)
// ============================================================
#if defined(QNN_SYSTEM_CONTEXT_BINARY_INFO_V3_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_BINARY_INFO(bi) ((bi)->contextBinaryInfoV3)
  #define QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_SUPPORTED(bi) \
      (((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) || \
       ((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) || \
       ((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3))
#elif defined(QNN_SYSTEM_CONTEXT_BINARY_INFO_V2_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_BINARY_INFO(bi) ((bi)->contextBinaryInfoV2)
  #define QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_SUPPORTED(bi) \
      (((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) || \
       ((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2))
#elif defined(QNN_SYSTEM_CONTEXT_BINARY_INFO_V1_INIT)
  #define QNN_GET_SYSTEM_CONTEXT_BINARY_INFO(bi) ((bi)->contextBinaryInfoV1)
  #define QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_SUPPORTED(bi) \
      ((bi)->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1)
#else
  #error "Not supported QNN system context binary info version!"
#endif

// ============================================================
// 便捷访问宏 (ml-faceqnn-engine.cc:116-132)
// ============================================================
#define QNN_TENSOR_DATA_TYPE(tensor)       (QNN_GET_TENSOR(tensor).dataType)
#define QNN_TENSOR_DIMENSION(tensor, idx)  (QNN_GET_TENSOR(tensor).dimensions[(idx)])
#define QNN_TENSOR_NAME(tensor)            (QNN_GET_TENSOR(tensor).name)
#define QNN_TENSOR_RANK(tensor)            (QNN_GET_TENSOR(tensor).rank)
#define QNN_TENSOR_CLIENTBUF(tensor)       (QNN_GET_TENSOR(tensor).clientBuf)
#define QNN_TENSOR_QUANTIZE_PARAMS(tensor) (QNN_GET_TENSOR(tensor).quantizeParams)

// ============================================================
// GraphInfo_t 工作区结构 (ml-faceqnn-engine.cc:134-142)
// QNN SDK 未导出此结构, 需手动定义
// ============================================================
typedef struct {
    Qnn_GraphHandle_t graph;
    const char*       graphName;
    Qnn_Tensor_t*     inputTensors;
    uint32_t          numInputTensors;
    Qnn_Tensor_t*     outputTensors;
    uint32_t          numOutputTensors;
} GraphInfo_t;

// ============================================================
// dlsym function pointer types
// ============================================================
using QnnInterfaceGetProvidersFn      = decltype(QnnInterface_getProviders);
using QnnSystemInterfaceGetProvidersFn = decltype(QnnSystemInterface_getProviders);

// ============================================================
// Log 前缀
// ============================================================
#define LOG_TAG "[ArcFaceQnn] "

namespace arcface_infer {

// ============================================================
// 文件作用域辅助 (不依赖 Impl)
// ============================================================

static void qnn_log_callback(const char* format, QnnLog_Level_t level,
                              uint64_t /*timestamp*/, va_list args) {
    if (level > QNN_LOG_LEVEL_WARN) return;
    fprintf(stderr, LOG_TAG "[QNN] ");
    vfprintf(stderr, format, args);
    fprintf(stderr, "\n");
}

static bool load_symbol(void** method, void* handle, const char* name) {
    *method = dlsym(handle, name);
    if (!*method) {
        fprintf(stderr, LOG_TAG "dlsym('%s') failed: %s\n", name, dlerror());
        return false;
    }
    return true;
}

static uint32_t tensor_element_count(const Qnn_Tensor_t* tensor) {
    uint32_t count = 1;
    for (uint32_t d = 0; d < QNN_TENSOR_RANK(tensor); d++)
        count *= QNN_TENSOR_DIMENSION(tensor, d);
    return count;
}

static uint32_t qnn_datatype_size(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_UINT_8:  case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_INT_8:   case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        case QNN_DATATYPE_UINT_16: case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_INT_16:  case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_FLOAT_16:
            return 2;
        case QNN_DATATYPE_UINT_32: case QNN_DATATYPE_UFIXED_POINT_32:
        case QNN_DATATYPE_INT_32:  case QNN_DATATYPE_SFIXED_POINT_32:
        case QNN_DATATYPE_FLOAT_32:
            return 4;
        case QNN_DATATYPE_UINT_64: case QNN_DATATYPE_INT_64:
        case QNN_DATATYPE_FLOAT_64:
            return 8;
        default: return 4;
    }
}

static bool graph_info_from_binary_info(
    const QnnSystemContext_BinaryInfo_t* binary_info,
    GraphInfo_t**& graph_infos, uint32_t& n_graphs)
{
    if (!binary_info) {
        fprintf(stderr, LOG_TAG "binary_info is nullptr\n");
        return false;
    }
    if (!QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_SUPPORTED(binary_info)) {
        fprintf(stderr, LOG_TAG "Unsupported binary info version\n");
        return false;
    }
    n_graphs = QNN_GET_SYSTEM_CONTEXT_BINARY_INFO(binary_info).numGraphs;
    auto* graphs = QNN_GET_SYSTEM_CONTEXT_BINARY_INFO(binary_info).graphs;
    if (!graphs || n_graphs == 0) {
        fprintf(stderr, LOG_TAG "No cached graphs in model\n");
        return false;
    }

    graph_infos = new GraphInfo_t*[n_graphs];
    auto* arr   = new GraphInfo_t[n_graphs];

    for (uint32_t i = 0; i < n_graphs; i++) {
        if (!QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_SUPPORTED(&graphs[i])) {
            fprintf(stderr, LOG_TAG "Unsupported graph info version at idx %u\n", i);
            delete[] arr;
            delete[] graph_infos;
            graph_infos = nullptr;
            return false;
        }
        arr[i].graphName        = QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(&graphs[i]).graphName;
        arr[i].numInputTensors  = QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(&graphs[i]).numGraphInputs;
        arr[i].inputTensors     = QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(&graphs[i]).graphInputs;
        arr[i].numOutputTensors = QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(&graphs[i]).numGraphOutputs;
        arr[i].outputTensors    = QNN_GET_SYSTEM_CONTEXT_GRAPH_INFO(&graphs[i]).graphOutputs;
        graph_infos[i] = &arr[i];
    }
    return true;
}

static void dequantize_output(Qnn_Tensor_t* tensor,
                              const uint8_t* raw_data, float* out_buf,
                              uint32_t n_elements)
{
    switch (QNN_TENSOR_DATA_TYPE(tensor)) {
        case QNN_DATATYPE_UFIXED_POINT_8: {
            int32_t offset = QNN_TENSOR_QUANTIZE_PARAMS(tensor).scaleOffsetEncoding.offset;
            float scale    = QNN_TENSOR_QUANTIZE_PARAMS(tensor).scaleOffsetEncoding.scale;
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(raw_data[i] + offset) * scale;
            break;
        }
        case QNN_DATATYPE_UFIXED_POINT_16: {
            auto* data = reinterpret_cast<const uint16_t*>(raw_data);
            int32_t offset = QNN_TENSOR_QUANTIZE_PARAMS(tensor).scaleOffsetEncoding.offset;
            float scale    = QNN_TENSOR_QUANTIZE_PARAMS(tensor).scaleOffsetEncoding.scale;
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i] + offset) * scale;
            break;
        }
        case QNN_DATATYPE_UINT_8: {
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(raw_data[i]);
            break;
        }
        case QNN_DATATYPE_UINT_16: {
            auto* data = reinterpret_cast<const uint16_t*>(raw_data);
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i]);
            break;
        }
        case QNN_DATATYPE_INT_8: {
            auto* data = reinterpret_cast<const int8_t*>(raw_data);
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i]);
            break;
        }
        case QNN_DATATYPE_INT_16: {
            auto* data = reinterpret_cast<const int16_t*>(raw_data);
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i]);
            break;
        }
        case QNN_DATATYPE_INT_32: {
            auto* data = reinterpret_cast<const int32_t*>(raw_data);
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i]);
            break;
        }
        case QNN_DATATYPE_UINT_32: {
            auto* data = reinterpret_cast<const uint32_t*>(raw_data);
            for (uint32_t i = 0; i < n_elements; i++)
                out_buf[i] = static_cast<float>(data[i]);
            break;
        }
        case QNN_DATATYPE_FLOAT_32: {
            std::memcpy(out_buf, raw_data, n_elements * sizeof(float));
            break;
        }
        default:
            fprintf(stderr, LOG_TAG "Unsupported output datatype 0x%x, zero-filling\n",
                    static_cast<unsigned>(QNN_TENSOR_DATA_TYPE(tensor)));
            std::memset(out_buf, 0, n_elements * sizeof(float));
            break;
    }
}

// ============================================================
// Impl 定义 — 包含 Phase A-D 方法
// ============================================================
struct QnnInferencer::Impl {
    // --- 字段 ---
    void* libhandle    = nullptr;
    void* syslibhandle = nullptr;

    QNN_INTERFACE_VER_TYPE         interface{};
    QNN_SYSTEM_INTERFACE_VER_TYPE  sysinterface{};

    Qnn_LogHandle_t            logger   = nullptr;
    Qnn_ProfileHandle_t        profiler = nullptr;
    Qnn_DeviceHandle_t         device   = nullptr;
    Qnn_BackendHandle_t        backend  = nullptr;
    Qnn_ContextHandle_t        context  = nullptr;
    QnnSystemContext_Handle_t  sysctx   = nullptr;
    const QnnDevice_PlatformInfo_t* device_platform = nullptr;

    GraphInfo_t** graph_infos = nullptr;
    uint32_t      n_graphs    = 0;

    std::vector<uint8_t> input_buf;
#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    std::vector<Qnn_MemHandle_t> shared_inputs;
#endif

    std::vector<std::vector<uint8_t>> raw_output_bufs;
    std::vector<std::vector<float>>   output_bufs;
    std::vector<uint32_t>             output_elem_counts;
    std::vector<std::string>          output_names;

    std::vector<char> model_binary;

    // --- Phase A: LoadBackend (ml-faceqnn-engine.cc:540-688) ---
    bool LoadBackend(const std::string& backend_path, uint32_t device_id, bool require_device) {
        libhandle = dlopen(backend_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!libhandle) {
            fprintf(stderr, LOG_TAG "dlopen('%s') failed: %s\n",
                    backend_path.c_str(), dlerror());
            return false;
        }

        QnnInterfaceGetProvidersFn* GetProviders = nullptr;
        if (!load_symbol(reinterpret_cast<void**>(&GetProviders),
                         libhandle, "QnnInterface_getProviders"))
            return false;

        const QnnInterface_t** providers = nullptr;
        uint32_t n_providers = 0;
        if (GetProviders(&providers, &n_providers) != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "QnnInterface_getProviders failed\n");
            return false;
        }
        if (!providers || n_providers == 0) {
            fprintf(stderr, LOG_TAG "No QNN interface providers\n");
            return false;
        }
        interface = providers[0]->QNN_INTERFACE_VER_NAME;

        auto status = interface.logCreate(qnn_log_callback,
                                           QNN_LOG_LEVEL_WARN, &logger);
        if (status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "logCreate failed (0x%lx)\n",
                    static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
            return false;
        }

        status = interface.backendCreate(logger, nullptr, &backend);
        if (status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "backendCreate failed (0x%lx)\n",
                    static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
            return false;
        }

        status = interface.profileCreate(backend,
                                          QNN_PROFILE_LEVEL_BASIC, &profiler);
        if (status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "profileCreate failed (0x%lx)\n",
                    static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
            return false;
        }

        // deviceGetPlatformInfo → deviceCreate (ml-faceqnn-engine.cc:499-536)
        const auto dev_status = interface.deviceGetPlatformInfo
            ? interface.deviceGetPlatformInfo(nullptr, &device_platform)
            : QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE;
        if (dev_status == QNN_SUCCESS && device_platform) {
            QnnDevice_HardwareDeviceInfo_t* chosen = nullptr;
            for (uint32_t i = 0; i < device_platform->v1.numHwDevices; i++) {
                if (device_platform->v1.hwDevices[i].v1.deviceId == device_id) {
                    chosen = &device_platform->v1.hwDevices[i];
                    break;
                }
            }
            if (chosen && interface.deviceCreate) {
                QnnDevice_PlatformInfo_t plat{};
                plat.version = QNN_DEVICE_PLATFORM_INFO_VERSION_1;
                plat.v1.numHwDevices = 1;
                plat.v1.hwDevices = chosen;

                QnnDevice_Config_t cfg{};
                cfg.option = QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO;
                cfg.hardwareInfo = &plat;
                const QnnDevice_Config_t* cfgs[2] = {&cfg, nullptr};
                const auto create_status = interface.deviceCreate(logger, cfgs, &device);
                if (require_device && (create_status != QNN_SUCCESS || !device)) {
                    fprintf(stderr, LOG_TAG "deviceCreate(deviceId=%u) failed (0x%lx)\n",
                            device_id, static_cast<unsigned long>(QNN_GET_ERROR_CODE(create_status)));
                    return false;
                }
                if (create_status == QNN_SUCCESS && device)
                    fprintf(stderr, LOG_TAG "deviceCreate OK deviceId=%u\n", device_id);
            }
        } else if (dev_status != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) {
            fprintf(stderr, LOG_TAG "deviceGetPlatformInfo failed (non-fatal)\n");
        }
        if (require_device && !device) {
            fprintf(stderr, LOG_TAG "HTP deviceId=%u unavailable\n", device_id);
            return false;
        }
        return true;
    }

    // --- Phase B: LoadSystemLib (ml-faceqnn-engine.cc:645-684) ---
    bool LoadSystemLib(const std::string& system_path) {
        syslibhandle = dlopen(system_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!syslibhandle) {
            fprintf(stderr, LOG_TAG "dlopen('%s') failed: %s\n",
                    system_path.c_str(), dlerror());
            return false;
        }

        QnnSystemInterfaceGetProvidersFn* GetSysProviders = nullptr;
        if (!load_symbol(reinterpret_cast<void**>(&GetSysProviders),
                         syslibhandle, "QnnSystemInterface_getProviders"))
            return false;

        const QnnSystemInterface_t** sys_providers = nullptr;
        uint32_t n = 0;
        if (GetSysProviders(
                const_cast<const QnnSystemInterface_t***>(&sys_providers), &n)
                != QNN_SUCCESS || !sys_providers || n == 0) {
            fprintf(stderr, LOG_TAG "QnnSystemInterface_getProviders failed\n");
            return false;
        }
        sysinterface = sys_providers[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
        return true;
    }

    // --- Phase C: LoadCachedGraphs (ml-faceqnn-engine.cc:690-804) ---
    bool LoadCachedGraphs(const std::string& model_path) {
        std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            fprintf(stderr, LOG_TAG "Cannot open model file '%s'\n", model_path.c_str());
            return false;
        }
        const auto file_size = ifs.tellg();
        if (file_size <= 0) {
            fprintf(stderr, LOG_TAG "Empty or unreadable model file '%s'\n", model_path.c_str());
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        model_binary.resize(static_cast<size_t>(file_size));
        if (!ifs.read(model_binary.data(), file_size)) {
            fprintf(stderr, LOG_TAG "Failed to read model file\n");
            return false;
        }
        ifs.close();
        fprintf(stderr, LOG_TAG "Loaded model binary: %zu bytes\n", model_binary.size());

        if (!sysinterface.systemContextCreate ||
            !sysinterface.systemContextGetBinaryInfo ||
            !sysinterface.systemContextFree) {
            fprintf(stderr, LOG_TAG "System interface function pointers are null\n");
            return false;
        }
        auto status = sysinterface.systemContextCreate(&sysctx);
        if (status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "systemContextCreate failed\n");
            return false;
        }

        const QnnSystemContext_BinaryInfo_t* binary_info = nullptr;
        Qnn_ContextBinarySize_t binary_info_size = 0;
        status = sysinterface.systemContextGetBinaryInfo(
            sysctx, static_cast<void*>(model_binary.data()),
            model_binary.size(), &binary_info, &binary_info_size);
        if (status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "systemContextGetBinaryInfo failed\n");
            return false;
        }

        if (!graph_info_from_binary_info(binary_info, graph_infos, n_graphs)) {
            fprintf(stderr, LOG_TAG "graph_info_from_binary_info failed\n");
            return false;
        }
        fprintf(stderr, LOG_TAG "Found %u graph(s) in model\n", n_graphs);

        if (!interface.contextCreateFromBinary) {
            fprintf(stderr, LOG_TAG "contextCreateFromBinary is null\n");
            return false;
        }
        auto ctx_status = interface.contextCreateFromBinary(
            backend, device, nullptr,
            static_cast<void*>(model_binary.data()), model_binary.size(),
            &context, profiler);
        if (ctx_status != QNN_SUCCESS) {
            fprintf(stderr, LOG_TAG "contextCreateFromBinary failed (0x%lx)\n",
                    static_cast<unsigned long>(QNN_GET_ERROR_CODE(ctx_status)));
            return false;
        }

        for (uint32_t i = 0; i < n_graphs; i++) {
            status = interface.graphRetrieve(
                context, graph_infos[i]->graphName, &graph_infos[i]->graph);
            if (status != QNN_SUCCESS) {
                fprintf(stderr, LOG_TAG "graphRetrieve failed for graph %u\n", i);
                return false;
            }
        }

        // 模型已被 QNN 内部消化, CPU 侧副本不再需要, 立即释放
        model_binary.clear();
        model_binary.shrink_to_fit();

        return true;
    }

    // --- Phase D: AllocTensorBuffers ---
    bool AllocTensorBuffers(bool adaface_shared_input) {
        const GraphInfo_t* gi = graph_infos[0];

        if (gi->numInputTensors < 1) {
            fprintf(stderr, LOG_TAG "No input tensors\n");
            return false;
        }
        {
            Qnn_Tensor_t* t = &gi->inputTensors[0];
            uint32_t n_elem  = tensor_element_count(t);
            uint32_t dt_size = qnn_datatype_size(QNN_TENSOR_DATA_TYPE(t));
            uint32_t total   = n_elem * dt_size;
            if (!adaface_shared_input) {
                input_buf.resize(total, 0);
                QNN_TENSOR_CLIENTBUF(t).data     = input_buf.data();
                QNN_TENSOR_CLIENTBUF(t).dataSize = total;
            }
            fprintf(stderr, LOG_TAG "Input tensor '%s': %u elements, %u bytes\n",
                    QNN_TENSOR_NAME(t), n_elem, total);
        }

        uint32_t n_outputs = gi->numOutputTensors;
        raw_output_bufs.resize(n_outputs);
        output_bufs.resize(n_outputs);
        output_elem_counts.resize(n_outputs);
        output_names.resize(n_outputs);

        for (uint32_t i = 0; i < n_outputs; i++) {
            Qnn_Tensor_t* t = &gi->outputTensors[i];
            uint32_t n_elem      = tensor_element_count(t);
            uint32_t dt_size     = qnn_datatype_size(QNN_TENSOR_DATA_TYPE(t));
            uint32_t native_bytes = n_elem * dt_size;

            raw_output_bufs[i].resize(native_bytes, 0);
            output_bufs[i].resize(n_elem, 0.0f);
            output_elem_counts[i] = n_elem;
            output_names[i] = QNN_TENSOR_NAME(t) ? QNN_TENSOR_NAME(t) : "";

            QNN_TENSOR_CLIENTBUF(t).data     = raw_output_bufs[i].data();
            QNN_TENSOR_CLIENTBUF(t).dataSize = native_bytes;

            fprintf(stderr, LOG_TAG "Output tensor[%u] '%s': %u elements, "
                    "dtype=0x%x, %u bytes\n",
                    i, output_names[i].c_str(), n_elem,
                    static_cast<unsigned>(QNN_TENSOR_DATA_TYPE(t)), native_bytes);
        }
        return true;
    }

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    bool IsNativeFaceInputCompatible(uint32_t output_size = aibox::adaface::kFeatureSize) const {
        const auto& graph = *graph_infos[0];
        if (graph.numInputTensors != 1 || graph.numOutputTensors != 1 ||
            !graph.inputTensors || !graph.outputTensors ||
            !QNN_TENSOR_VERSION_SUPPORTED(graph.inputTensors) ||
            !QNN_TENSOR_VERSION_SUPPORTED(graph.outputTensors)) {
            return false;
        }
        const auto& input = QNN_GET_TENSOR(graph.inputTensors);
        const auto& quant = input.quantizeParams;
        const auto& output = QNN_GET_TENSOR(graph.outputTensors);
#ifdef AIBOX_OSNET_WORKER
        constexpr uint32_t kHeight = 256;
        constexpr uint32_t kWidth = 128;
        constexpr float kInputQuantScale = 1.5259021893143654e-05f;
        constexpr int32_t kInputQuantOffset = 0;
        if (output.rank != 2 || !output.dimensions || output.dimensions[0] != 1 ||
            output.dimensions[1] != 512) return false;
#else
        constexpr uint32_t kHeight = 112;
        constexpr uint32_t kWidth = 112;
        constexpr float kInputQuantScale = 3.051804378628731e-05f;
        constexpr int32_t kInputQuantOffset = -32768;
#endif
        return input.rank == 4 && input.dimensions &&
               input.dimensions[0] == 1 && input.dimensions[1] == kHeight &&
               input.dimensions[2] == kWidth && input.dimensions[3] == 3 &&
               input.dataType == QNN_DATATYPE_UFIXED_POINT_16 &&
               quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
               quant.scaleOffsetEncoding.scale == kInputQuantScale &&
               quant.scaleOffsetEncoding.offset == kInputQuantOffset &&
               output.rank > 0 && output.dimensions &&
               output.dataType == QNN_DATATYPE_UFIXED_POINT_16 &&
               output.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
               tensor_element_count(graph.outputTensors) == output_size;
    }
#endif

    bool ExecuteGraph(Qnn_Tensor_t* inputs,
                      const std::function<void(face_async::FaceStage, bool)>& stage_cb) {
        const auto* graph = graph_infos[0];
        if (stage_cb) stage_cb(face_async::FaceStage::GRAPH_EXECUTE, true);
        const auto status = interface.graphExecute(
            graph->graph, inputs, graph->numInputTensors,
            graph->outputTensors, graph->numOutputTensors, profiler, nullptr);
        if (stage_cb) stage_cb(face_async::FaceStage::GRAPH_EXECUTE, false);
        if (status != QNN_GRAPH_NO_ERROR) {
            fprintf(stderr, LOG_TAG "graphExecute failed (0x%lx)\n",
                    static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
            return false;
        }

        if (stage_cb) stage_cb(face_async::FaceStage::DEQUANT, true);
        for (uint32_t i = 0; i < graph->numOutputTensors; ++i) {
            dequantize_output(&graph->outputTensors[i], raw_output_bufs[i].data(),
                              output_bufs[i].data(), output_elem_counts[i]);
        }
        if (stage_cb) stage_cb(face_async::FaceStage::DEQUANT, false);
        return true;
    }
};

// ============================================================
// QnnInferencer 公共接口
// ============================================================

QnnInferencer::~QnnInferencer() {
    Destroy();
}

bool QnnInferencer::Init(const std::string& backend_path,
                          const std::string& system_path,
                          const std::string& model_path,
                          uint32_t device_id,
                          bool adaface_shared_input) {
    if (initialized_) {
        fprintf(stderr, LOG_TAG "Already initialized\n");
        return false;
    }

    impl_ = new Impl();

    if (!impl_->LoadBackend(backend_path, device_id, adaface_shared_input)) {
        fprintf(stderr, LOG_TAG "Phase A (LoadBackend) failed\n");
        Destroy(); return false;
    }
    fprintf(stderr, LOG_TAG "Phase A (LoadBackend) OK\n");

    if (!impl_->LoadSystemLib(system_path)) {
        fprintf(stderr, LOG_TAG "Phase B (LoadSystemLib) failed\n");
        Destroy(); return false;
    }
    fprintf(stderr, LOG_TAG "Phase B (LoadSystemLib) OK\n");

    if (!impl_->LoadCachedGraphs(model_path)) {
        fprintf(stderr, LOG_TAG "Phase C (LoadCachedGraphs) failed\n");
        Destroy(); return false;
    }
    fprintf(stderr, LOG_TAG "Phase C (LoadCachedGraphs) OK\n");

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    if (adaface_shared_input && (!impl_->interface.memRegister || !impl_->interface.memDeRegister ||
                                !impl_->IsNativeFaceInputCompatible())) {
        fprintf(stderr, LOG_TAG "Model or backend is incompatible with the configured shared input\n");
        Destroy(); return false;
    }
#endif

    if (!impl_->AllocTensorBuffers(adaface_shared_input)) {
        fprintf(stderr, LOG_TAG "Phase D (AllocTensorBuffers) failed\n");
        Destroy(); return false;
    }
    fprintf(stderr, LOG_TAG "Phase D (AllocTensorBuffers) OK\n");

    initialized_ = true;
    fprintf(stderr, LOG_TAG "Init complete: %u output tensor(s)\n",
            GetNumOutputTensors());
    return true;
}

bool QnnInferencer::Execute(const float* input_data, size_t input_bytes) {
    if (!initialized_ || !impl_ || impl_->input_buf.empty()) return false;

    const GraphInfo_t* gi = impl_->graph_infos[0];

    if (stage_cb_) stage_cb_(face_async::FaceStage::QNN_COPY, true);
    size_t copy_size = std::min(input_bytes, impl_->input_buf.size());
    std::memcpy(impl_->input_buf.data(), input_data, copy_size);
    if (stage_cb_) stage_cb_(face_async::FaceStage::QNN_COPY, false);

    return impl_->ExecuteGraph(gi->inputTensors, stage_cb_);
}

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
bool QnnInferencer::IsNativeFaceInputCompatible() const {
    return initialized_ && impl_ && impl_->IsNativeFaceInputCompatible();
}

#ifndef AIBOX_OSNET_WORKER
bool QnnInferencer::IsNativeFiqaCompatible() const {
    // Only the BGR-folded eDifFIQA-T graph accepts the AdaFace tensor as-is.
    if (!initialized_ || !impl_ || !impl_->IsNativeFaceInputCompatible(1)) return false;
    const auto& graph = *impl_->graph_infos[0];
    const auto& output = QNN_GET_TENSOR(graph.outputTensors);
    const auto& encoding = output.quantizeParams.scaleOffsetEncoding;
    return output.rank == 2 && output.dimensions[0] == 1 && output.dimensions[1] == 1 &&
           output.name && std::strcmp(output.name, "quality") == 0 &&
           encoding.scale == 1.355454878648743e-05f && encoding.offset == -1594;
}
#endif

bool QnnInferencer::ExecuteNativeInput(void* data, size_t bytes) {
    if (!initialized_ || !impl_ || !data || bytes != impl_->input_buf.size()) return false;
    auto input = impl_->graph_infos[0]->inputTensors[0];
    QNN_GET_TENSOR(&input).memType = QNN_TENSORMEMTYPE_RAW;
    QNN_TENSOR_CLIENTBUF(&input).data = data;
    QNN_TENSOR_CLIENTBUF(&input).dataSize = static_cast<uint32_t>(bytes);
    return impl_->ExecuteGraph(&input, stage_cb_);
}

bool QnnInferencer::RegisterSharedInputs(const int* fds, std::size_t count,
                                         uint32_t allocation_bytes) {
    if (!initialized_ || !impl_->input_buf.empty() || !impl_->shared_inputs.empty() ||
        !fds || count != aibox::adaface::kSlotCount) {
        return false;
    }
    const auto* tensor = impl_->graph_infos[0]->inputTensors;
    if (allocation_bytes < tensor_element_count(tensor) *
                           qnn_datatype_size(QNN_TENSOR_DATA_TYPE(tensor))) return false;

    impl_->shared_inputs.reserve(count);
    const auto& input = QNN_GET_TENSOR(impl_->graph_infos[0]->inputTensors);
    Qnn_MemDescriptor_t descriptor = QNN_MEM_DESCRIPTOR_INIT;
    descriptor.memShape = {input.rank, input.dimensions, nullptr};
    descriptor.dataType = input.dataType;
    descriptor.memType = QNN_MEM_TYPE_CUSTOM;

    QnnMemHtp_Descriptor_t shared{};
    shared.type = QNN_HTP_MEM_SHARED_BUFFER;
    shared.size = allocation_bytes;
    descriptor.customInfo = &shared;
    for (std::size_t slot = 0; slot < count; ++slot) {
        shared.sharedBufferConfig = {fds[slot], 0};
        Qnn_MemHandle_t handle = nullptr;
        const auto status = impl_->interface.memRegister(impl_->context, &descriptor, 1, &handle);
        if (handle) impl_->shared_inputs.push_back(handle);
        if (status != QNN_SUCCESS || !handle) {
            fprintf(stderr, LOG_TAG "memRegister shared input slot %zu failed (0x%lx)\n",
                    slot, static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
            return false;
        }
    }
    return true;
}

bool QnnInferencer::DeregisterSharedInputs() {
    if (!impl_ || impl_->shared_inputs.empty()) return true;
    const auto count = static_cast<uint32_t>(impl_->shared_inputs.size());
    const auto status = impl_->interface.memDeRegister(impl_->shared_inputs.data(), count);
    impl_->shared_inputs.clear();
    if (status != QNN_SUCCESS) {
        fprintf(stderr, LOG_TAG "memDeRegister shared inputs failed (0x%lx)\n",
                static_cast<unsigned long>(QNN_GET_ERROR_CODE(status)));
        return false;
    }
    return true;
}

bool QnnInferencer::ExecuteSharedInput(std::size_t slot) {
    if (!initialized_ || slot >= impl_->shared_inputs.size()) return false;
    auto input = impl_->graph_infos[0]->inputTensors[0];
    QNN_GET_TENSOR(&input).memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    QNN_GET_TENSOR(&input).memHandle = impl_->shared_inputs[slot];
    return impl_->ExecuteGraph(&input, stage_cb_);
}
#endif

const float* QnnInferencer::GetOutputData(uint32_t tensor_idx) const {
    if (!initialized_ || !impl_ || tensor_idx >= impl_->output_bufs.size())
        return nullptr;
    return impl_->output_bufs[tensor_idx].data();
}

uint32_t QnnInferencer::GetOutputTensorSize(uint32_t tensor_idx) const {
    if (!initialized_ || !impl_ || tensor_idx >= impl_->output_elem_counts.size())
        return 0;
    return impl_->output_elem_counts[tensor_idx];
}

uint32_t QnnInferencer::GetNumOutputTensors() const {
    if (!initialized_ || !impl_) return 0;
    return static_cast<uint32_t>(impl_->output_bufs.size());
}

std::string QnnInferencer::GetOutputTensorName(uint32_t tensor_idx) const {
    if (!initialized_ || !impl_ || tensor_idx >= impl_->output_names.size())
        return "";
    return impl_->output_names[tensor_idx];
}

// ============================================================
// Destroy (ml-faceqnn-engine.cc:1092-1188, 逆序释放)
// ============================================================
void QnnInferencer::Destroy() {
    if (!impl_) return;

#ifdef AIBOX_ADAFACE_HTP_SHARED_INPUT
    DeregisterSharedInputs();
#endif

    if (impl_->graph_infos && impl_->n_graphs > 0) {
        const GraphInfo_t* gi = impl_->graph_infos[0];
        for (uint32_t i = 0; i < gi->numInputTensors; i++) {
            QNN_TENSOR_CLIENTBUF(&gi->inputTensors[i]).data = nullptr;
            QNN_TENSOR_CLIENTBUF(&gi->inputTensors[i]).dataSize = 0;
        }
        for (uint32_t i = 0; i < gi->numOutputTensors; i++) {
            QNN_TENSOR_CLIENTBUF(&gi->outputTensors[i]).data = nullptr;
            QNN_TENSOR_CLIENTBUF(&gi->outputTensors[i]).dataSize = 0;
        }
    }

    if (impl_->sysinterface.systemContextFree && impl_->sysctx) {
        impl_->sysinterface.systemContextFree(impl_->sysctx);
        impl_->sysctx = nullptr;
    }

    if (impl_->graph_infos) {
        delete[] impl_->graph_infos[0];
        delete[] impl_->graph_infos;
        impl_->graph_infos = nullptr;
        impl_->n_graphs = 0;
    }

    if (impl_->interface.contextFree && impl_->context) {
        impl_->interface.contextFree(impl_->context, nullptr);
        impl_->context = nullptr;
    }

    if (impl_->interface.deviceFree && impl_->device) {
        impl_->interface.deviceFree(impl_->device);
        impl_->device = nullptr;
    }

    if (impl_->interface.deviceFreePlatformInfo && impl_->device_platform) {
        impl_->interface.deviceFreePlatformInfo(nullptr, impl_->device_platform);
        impl_->device_platform = nullptr;
    }

    if (impl_->interface.profileFree && impl_->profiler) {
        impl_->interface.profileFree(impl_->profiler);
        impl_->profiler = nullptr;
    }

    if (impl_->interface.backendFree && impl_->backend) {
        impl_->interface.backendFree(impl_->backend);
        impl_->backend = nullptr;
    }

    if (impl_->interface.logFree && impl_->logger) {
        impl_->interface.logFree(impl_->logger);
        impl_->logger = nullptr;
    }

    if (impl_->syslibhandle) {
        dlclose(impl_->syslibhandle);
        impl_->syslibhandle = nullptr;
    }
    if (impl_->libhandle) {
        dlclose(impl_->libhandle);
        impl_->libhandle = nullptr;
    }

    delete impl_;
    impl_ = nullptr;
    initialized_ = false;
    fprintf(stderr, LOG_TAG "Destroyed\n");
}

}  // namespace arcface_infer
