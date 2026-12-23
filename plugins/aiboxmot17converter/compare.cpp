// Standalone board check. Host maps here are for fixture setup and comparison.
#include "aibox/pipeline/Mot17Input.hpp"

#include <gst/allocators/gstfdmemory.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gstprotection.h>
#include <sys/stat.h>
extern "C" {
#include <gst/allocators/gstqtiallocator.h>
}

#include <fstream>
#include <iostream>
#include <utility>
#include <vector>

namespace {
using namespace aibox::pipeline;
constexpr const char kTensorCaps[] =
    "neural-network/tensors,type=(string)UINT16,dimensions=<<1,608,1088,3>>";

struct Output {
  std::vector<std::uint16_t> data;
  int width = 0, height = 0;
};

bool Run(const char* stage, int width, int height, const std::vector<char>& fixture, Output& out,
         const char* model = nullptr) {
  auto description = std::string("appsrc name=source is-live=true format=time ! ") + stage;
  if (model) description += std::string(" ! ") + kTensorCaps + " ! qtimlqnn name=infer";
  description += " ! appsink name=out sync=false";
  GError* parse_error = nullptr;
  auto* pipe = gst_parse_launch(description.c_str(), &parse_error);
  if (parse_error) {
    std::cerr << parse_error->message << '\n';
    g_error_free(parse_error);
    if (pipe) gst_object_unref(pipe);
    return false;
  }
  auto* source = gst_bin_get_by_name(GST_BIN(pipe), "source");
  auto* sink = gst_bin_get_by_name(GST_BIN(pipe), "out");
  auto* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "NV12",
      "width", G_TYPE_INT, width, "height", G_TYPE_INT, height,
      "framerate", GST_TYPE_FRACTION, 15, 1, "colorimetry", G_TYPE_STRING, "bt709", nullptr);
  gst_app_src_set_caps(GST_APP_SRC(source), caps);
  gst_caps_unref(caps);
  if (model) {
    auto* qnn = gst_bin_get_by_name(GST_BIN(pipe), "infer");
    const auto* backend = g_getenv("AIBOX_COMPARE_QNN_BACKEND");
    g_object_set(qnn, "model", model, "backend", backend ? backend : "/usr/lib/libQnnHtp.so",
                 "system", "/usr/lib/libQnnSystem.so", "backend-device-id", 0u, nullptr);
    gst_util_set_object_arg(G_OBJECT(qnn), "tensors", "output");
    auto* pad = gst_element_get_static_pad(qnn, "sink");
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, +[](GstPad*, GstPadProbeInfo* info, gpointer) {
      auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
      if (!buffer || gst_buffer_n_memory(buffer) != 1) return GST_PAD_PROBE_OK;
      auto* memory = gst_buffer_peek_memory(buffer, 0);
      struct stat stat_result{};
      if (gst_is_fd_memory(memory) && fstat(gst_fd_memory_get_fd(memory), &stat_result) == 0) {
        g_print("QNN sink DMA-BUF device=%ju inode=%ju\n",
                static_cast<uintmax_t>(stat_result.st_dev), static_cast<uintmax_t>(stat_result.st_ino));
      }
      return GST_PAD_PROBE_OK;
    }, nullptr, nullptr);
    gst_object_unref(pad);
    gst_object_unref(qnn);
  } else {
    caps = gst_caps_from_string(kTensorCaps);
    gst_app_sink_set_caps(GST_APP_SINK(sink), caps);
    gst_caps_unref(caps);
  }
  auto* alloc = gst_qti_allocator_new(GST_FD_MEMORY_FLAG_KEEP_MAPPED);
  auto* memory = gst_allocator_alloc(alloc, fixture.size(), nullptr);
  gst_object_unref(alloc);
  auto* input = gst_buffer_new();
  if (memory) gst_buffer_append_memory(input, memory);
  const bool written = memory && gst_buffer_fill(input, 0, fixture.data(), fixture.size()) == fixture.size();
  GST_BUFFER_PTS(input) = 0;
  GST_BUFFER_DURATION(input) = GST_SECOND / 15;
  GstSample* sample = nullptr;
  if (written && gst_element_set_state(pipe, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE) {
    if (gst_app_src_push_buffer(GST_APP_SRC(source), std::exchange(input, nullptr)) == GST_FLOW_OK) {
      gst_app_src_end_of_stream(GST_APP_SRC(source));
      sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 6 * GST_SECOND);
    }
  }
  if (input) gst_buffer_unref(input);
  if (sample) {
    auto* buffer = gst_sample_get_buffer(sample);
    auto* protection = gst_buffer_get_protection_meta(buffer);
    if (protection) {
      gst_structure_get_int(protection->info, "input-region-width", &out.width);
      gst_structure_get_int(protection->info, "input-region-height", &out.height);
      if (g_getenv("AIBOX_COMPARE_LOG_META")) {
        auto* metadata = gst_structure_to_string(protection->info);
        std::cout << metadata << '\n';
        g_free(metadata);
      }
    }
    GstMapInfo map = GST_MAP_INFO_INIT;
    if (gst_buffer_map(buffer, &map, GST_MAP_READ)) {
      if (map.size == kMot17TensorBytes) {
        const auto* begin = reinterpret_cast<const std::uint16_t*>(map.data);
        out.data.assign(begin, begin + map.size / sizeof(*begin));
      }
      gst_buffer_unmap(buffer, &map);
    }
    if (model) {
      auto* description = gst_caps_to_string(gst_sample_get_caps(sample));
      std::cout << "QNN output " << description << " bytes=" << gst_buffer_get_size(buffer) << '\n';
      g_free(description);
      out.width = gst_buffer_get_size(buffer) == 325584 ? 1 : 0;
    }
    gst_sample_unref(sample);
  } else {
    auto* bus = gst_element_get_bus(pipe);
    auto* msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
    if (msg) {
      GError* error = nullptr;
      gchar* detail = nullptr;
      gst_message_parse_error(msg, &error, &detail);
      std::cerr << error->message << " " << (detail ? detail : "") << '\n';
      g_error_free(error);
      g_free(detail);
      gst_message_unref(msg);
    }
    gst_object_unref(bus);
  }
  gst_element_set_state(pipe, GST_STATE_NULL);
  gst_object_unref(sink);
  gst_object_unref(source);
  gst_object_unref(pipe);
  return model ? out.width > 0 : !out.data.empty() && out.width > 0 && out.height > 0;
}
}  // namespace

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  const int width = argc > 2 ? std::stoi(argv[2]) : 1920;
  const int height = argc > 3 ? std::stoi(argv[3]) : 1080;
  if (width < 4 || height < 2 || width % 4 || height % 2) return 2;
  const size_t pixels = size_t(width) * height;
  std::vector<char> fixture(pixels + pixels / 2);
  if (argc > 1 && std::string(argv[1]) != "-") {
    if (!std::ifstream(argv[1], std::ios::binary).read(fixture.data(), fixture.size())) return 2;
  } else {
    for (size_t i = 0; i < fixture.size(); ++i)
      fixture[i] = static_cast<char>(16 + ((i % width) / 7 + (i / width) / 9 * 3) % 219);
  }
  Output reference, candidate;
  if (!Run("qtimlvconverter engine=gles image-disposition=top-left subpixel-layout=regular",
           width, height, fixture, reference) ||
      !Run("aiboxmot17converter", width, height, fixture, candidate))
    return 3;
  if (reference.width != candidate.width || reference.height != candidate.height) {
    std::cerr << "Region mismatch: " << reference.width << "x" << reference.height << " vs "
              << candidate.width << "x" << candidate.height << '\n';
    return 4;
  }
  if (!EncodeMot17Rgb(reference.data.data(), reference.width, reference.height, MakeMot17InputCodes()))
    return 5;
  size_t mismatches = 0;
  unsigned max_delta = 0;
  for (size_t i = 0; i < reference.data.size(); ++i) {
    if (reference.data[i] == candidate.data[i]) continue;
    if (mismatches < 4)
      std::cout << "Difference at " << i << ": " << reference.data[i] << " vs " << candidate.data[i] << '\n';
    ++mismatches;
    max_delta = std::max(max_delta, unsigned(std::abs(int(reference.data[i]) - candidate.data[i])));
  }
  std::cout << width << 'x' << height << " region=" << reference.width << 'x' << reference.height
            << " mismatches=" << mismatches << '/' << reference.data.size() << " max_delta=" << max_delta << '\n';
  if (mismatches) return 6;
  Output qnn;
  if (const auto* model = g_getenv("AIBOX_COMPARE_QNN_MODEL"))
    return Run("aiboxmot17converter", width, height, fixture, qnn, model) ? 0 : 7;
  return 0;
}
