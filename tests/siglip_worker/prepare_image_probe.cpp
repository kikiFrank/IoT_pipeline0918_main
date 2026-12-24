#include "aibox/siglip_worker/ImagePreprocess.hpp"
#include "aibox/siglip_worker/SiglipPipelineBuilder.hpp"
#include <gst/check/gstharness.h>
#include <gst/video/video.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
void Dump(const char* path, GstBuffer* buffer, bool rgb) {
  std::ofstream out(path, std::ios::binary);
  GstMapInfo map{};
  if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) throw std::runtime_error("map failed");
  if (rgb) {
    const auto* video = gst_buffer_get_video_meta(buffer);
    for (int y = 0; y < aibox::siglip::kImageSide; ++y)
      out.write(reinterpret_cast<const char*>(map.data + y * video->stride[0]),
                aibox::siglip::kRgbRowBytes);
  } else {
    out.write(reinterpret_cast<const char*>(map.data), map.size);
  }
  gst_buffer_unmap(buffer, &map);
  if (!out) throw std::runtime_error("cannot write probe data");
}

void DumpTensor(const char* path, GstBuffer* frame) {
  std::unique_ptr<GstHarness, decltype(&gst_harness_teardown)> h(
      gst_harness_new("qtimlvconverter"), gst_harness_teardown);
  if (!h) throw std::runtime_error("missing qtimlvconverter");
  gst_util_set_object_arg(G_OBJECT(h->element), "engine", "gles");
  gst_util_set_object_arg(G_OBJECT(h->element), "image-disposition", "stretch");
  gst_util_set_object_arg(G_OBJECT(h->element), "subpixel-layout", "regular");
  gst_harness_set_sink_caps_str(h.get(), "neural-network/tensors,type=UINT16,dimensions=<<1,224,224,3>>");
  gst_harness_set_src_caps_str(h.get(), "video/x-raw,format=RGB,width=224,height=224,framerate=1/1");
  auto* copy = gst_buffer_copy(frame);
  GST_BUFFER_PTS(copy) = GST_SECOND;
  if (gst_harness_push(h.get(), copy) != GST_FLOW_OK) throw std::runtime_error("converter failed");
  aibox::siglip::OwnedBuffer tensor(gst_harness_pull(h.get()));
  if (!tensor || GST_BUFFER_PTS(tensor.get()) != GST_SECOND) throw std::runtime_error("tensor PTS mismatch");
  Dump(path, tensor.get(), false);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 7) return 2;
  gst_init(nullptr, nullptr);
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return 3;
  std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>{in}, {});
  try {
    auto result = aibox::siglip::PrepareImage(bytes);
    Dump(argv[2], result.rgb.get(), true);
    if (argc == 7) {
      DumpTensor(argv[3], result.rgb.get());
      auto config = aibox::siglip::LoadConfig(argv[5]);
      config.htp_device_id = std::stoi(argv[6]);
      aibox::siglip::SiglipPipelineBuilder pipeline(config);
      pipeline.WaitReady();
      const auto v = pipeline.Infer(std::move(result.rgb), config.infer_timeout_ms, {});
      std::ofstream output(argv[4], std::ios::binary);
      output.write(reinterpret_cast<const char*>(v.values.data()), v.values.size() * sizeof(double));
      if (!output) return 4;
    }
    std::cout << result.source_sha256 << ' ' << result.inference_sha256 << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 5;
  }
}
