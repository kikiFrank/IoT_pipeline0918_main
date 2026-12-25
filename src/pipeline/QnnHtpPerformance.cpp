#include "aibox/pipeline/QnnHtpPerformance.hpp"

#include <utility>

#if defined(AIBOX_HAVE_QNN_HTP_PERFORMANCE)
#include <cstdint>
#include <set>
#include <vector>

#include <dlfcn.h>
#include <QnnInterface.h>
#include <HTP/QnnHtpDevice.h>
#endif

namespace aibox::pipeline {

#if defined(AIBOX_HAVE_QNN_HTP_PERFORMANCE)
namespace {

constexpr char kHtpBackend[] = "/usr/lib/libQnnHtp.so";

std::set<guint> FindHtpDevices(GstElement* pipeline) {
  std::set<guint> devices;
  GstIterator* elements = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue item = G_VALUE_INIT;
  GstIteratorResult result;
  while ((result = gst_iterator_next(elements, &item)) != GST_ITERATOR_DONE) {
    if (result == GST_ITERATOR_RESYNC) {
      devices.clear();
      gst_iterator_resync(elements);
      continue;
    }
    if (result == GST_ITERATOR_ERROR) {
      devices.clear();
      break;
    }

    auto* element = GST_ELEMENT(g_value_get_object(&item));
    auto* factory = gst_element_get_factory(element);
    if (factory &&
        g_strcmp0(gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)),
                  "qtimlqnn") == 0 &&
        g_object_class_find_property(G_OBJECT_GET_CLASS(element), "backend-device-id")) {
      gchar* backend = nullptr;
      guint device = 0;
      g_object_get(element, "backend", &backend, "backend-device-id", &device, nullptr);
      if (g_strcmp0(backend, kHtpBackend) == 0) {
        devices.insert(device);
      }
      g_free(backend);
    }
    g_value_reset(&item);
  }
  if (G_IS_VALUE(&item)) {
    g_value_unset(&item);
  }
  gst_iterator_free(elements);
  return devices;
}

}  // namespace
#endif

struct QnnHtpPerformance::Vote {
#if defined(AIBOX_HAVE_QNN_HTP_PERFORMANCE)
  ~Vote() {
    for (const auto id : ids) {
      const auto result = perf.destroyPowerConfigId(id);
      if (result != QNN_SUCCESS) {
        g_printerr("[QNN SDK HTP] destroyPowerConfigId id=%u rc=%llu\n",
                   id, static_cast<unsigned long long>(result));
      }
    }
    if (backend) {
      dlclose(backend);
    }
  }

  bool Open() {
    backend = dlopen(kHtpBackend, RTLD_NOW | RTLD_LOCAL);
    if (!backend) {
      g_printerr("[QNN SDK HTP] backend unavailable: %s\n", dlerror());
      return false;
    }
    auto get_providers = reinterpret_cast<decltype(&QnnInterface_getProviders)>(
        dlsym(backend, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t count = 0;
    if (!get_providers || get_providers(&providers, &count) != QNN_SUCCESS ||
        !providers || !count || !providers[0]) {
      g_printerr("[QNN SDK HTP] QNN interface unavailable\n");
      return false;
    }
    const auto& api = providers[0]->QNN_INTERFACE_VER_NAME;
    QnnDevice_Infrastructure_t infrastructure = nullptr;
    if (!api.deviceGetInfrastructure ||
        api.deviceGetInfrastructure(&infrastructure) != QNN_SUCCESS || !infrastructure) {
      g_printerr("[QNN SDK HTP] HTP infrastructure unavailable\n");
      return false;
    }
    const auto* htp = static_cast<QnnHtpDevice_Infrastructure_t*>(infrastructure);
    if (htp->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
      g_printerr("[QNN SDK HTP] HTP performance infrastructure unavailable\n");
      return false;
    }
    perf = htp->perfInfra;
    if (!perf.createPowerConfigId || !perf.setPowerConfig || !perf.destroyPowerConfigId) {
      g_printerr("[QNN SDK HTP] HTP power configuration API unavailable\n");
      return false;
    }
    return true;
  }

  bool ApplyBurst(guint device) {
    uint32_t id = 0;
    const auto created = perf.createPowerConfigId(device, 0, &id);
    if (created != QNN_SUCCESS) {
      g_printerr("[QNN SDK HTP] device=%u createPowerConfigId rc=%llu\n",
                 device, static_cast<unsigned long long>(created));
      return false;
    }
    ids.push_back(id);

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs{};
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    auto& config = dcvs.dcvsV3Config;
    config.contextId = id;
    config.setDcvsEnable = 1;
    config.dcvsEnable = 0;
    config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    config.setSleepLatency = 1;
    config.sleepLatency = 40;
    config.setBusParams = 1;
    config.setCoreParams = 1;
    constexpr auto max = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    config.busVoltageCornerMin = config.busVoltageCornerTarget = config.busVoltageCornerMax = max;
    config.coreVoltageCornerMin = config.coreVoltageCornerTarget = config.coreVoltageCornerMax = max;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc{};
    rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rpc.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;
    const QnnHtpPerfInfrastructure_PowerConfig_t* options[] = {&dcvs, &rpc, nullptr};
    const auto applied = perf.setPowerConfig(id, options);
    g_printerr("[QNN SDK HTP] mode=burst device=%u core=0 setPowerConfig rc=%llu\n",
               device, static_cast<unsigned long long>(applied));
    return applied == QNN_SUCCESS;
  }

  void* backend = nullptr;
  QnnHtpDevice_PerfInfrastructure_t perf = QNN_HTP_DEVICE_PERF_INFRASTRUCTURE_INIT;
  std::vector<uint32_t> ids;
#endif
};

QnnHtpPerformance::QnnHtpPerformance() = default;
QnnHtpPerformance::~QnnHtpPerformance() = default;

GstStateChangeReturn QnnHtpPerformance::StartPipeline(GstElement* pipeline) {
  const char* mode = g_getenv("AIBOX_QNN_HTP_SDK_MODE");
  if (g_strcmp0(mode, "burst") != 0) {
    if (mode && *mode && g_strcmp0(mode, "default") != 0) {
      g_printerr("[QNN SDK HTP] unknown mode '%s', using default\n", mode);
    }
    return gst_element_set_state(pipeline, GST_STATE_PLAYING);
  }

#if defined(AIBOX_HAVE_QNN_HTP_PERFORMANCE)
  const auto devices = FindHtpDevices(pipeline);
  if (devices.empty()) {
    g_printerr("[QNN SDK HTP] no qtimlqnn HTP devices, using default\n");
    return gst_element_set_state(pipeline, GST_STATE_PLAYING);
  }
  // qtimlqnn creates its HTP device in NULL->READY. Apply the vote before
  // the pipeline processes the first buffer.
  if (gst_element_set_state(pipeline, GST_STATE_READY) == GST_STATE_CHANGE_FAILURE ||
      gst_element_get_state(pipeline, nullptr, nullptr, 5 * GST_SECOND) != GST_STATE_CHANGE_SUCCESS) {
    g_printerr("[QNN SDK HTP] pipeline did not reach READY\n");
    return GST_STATE_CHANGE_FAILURE;
  }
  auto vote = std::make_unique<Vote>();
  vote->ids.reserve(devices.size());
  bool applied = vote->Open();
  for (const auto device : devices) {
    if (!applied || !vote->ApplyBurst(device)) {
      applied = false;
      break;
    }
  }
  if (applied) {
    vote_ = std::move(vote);
  } else {
    vote.reset();
    g_printerr("[QNN SDK HTP] burst unavailable, using default\n");
  }
#else
  g_printerr("[QNN SDK HTP] built without QNN HTP headers, using default\n");
#endif
  return gst_element_set_state(pipeline, GST_STATE_PLAYING);
}

}  // namespace aibox::pipeline
