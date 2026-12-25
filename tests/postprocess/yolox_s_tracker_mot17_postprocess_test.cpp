#include "ppe-tracker-roi.h"
#include "qti-ml-post-process.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
constexpr uint32_t kCandidates = 13566;
constexpr uint32_t kColumns = 6;

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

bool Near(float actual, float expected) {
  return std::abs(actual - expected) <= 1e-6f;
}

void CheckBox(const ObjectDetection& box, const char* name, float confidence,
              float left, float top, float right, float bottom) {
  Check(box.name == name && std::abs(box.confidence - confidence) < 1e-4f,
        "label or confidence");
  Check(Near(box.left, left) && Near(box.top, top) && Near(box.right, right) &&
        Near(box.bottom, bottom), "normalized corners");
}

void Synthetic(IModule& module, const char* labels) {
  Check(module.Configure(labels, R"({"confidence":30,"tracker-confidence":10,"nms-iou":0.7})"),
        "configure model");
  std::vector<float> rows(kCandidates * kColumns);
  auto set = [&](int index, float dx, float dy, float tw, float th,
                 float objectness, float person) {
    auto* p = rows.data() + index * kColumns;
    p[0] = dx;
    p[1] = dy;
    p[2] = tw;
    p[3] = th;
    p[4] = objectness;
    p[5] = person;
  };

  set(20 * 136 + 10, .25f, .5f, std::log(4.0f), std::log(8.0f), .9f, .8f);
  // Same box from a different scale. Its lower score must lose NMS.
  set(10336 + 10 * 68 + 5, .125f, .25f, std::log(2.0f), std::log(4.0f), .8f, .8f);
  set(10336 + 21 * 68 + 45, .75f, .5f, std::log(4.0f), std::log(2.0f), .5f, .8f);
  // A tracker-only box clips the bottom of the effective letterbox region.
  set(12920 + 17 * 34 + 13, .0f, .75f, .0f, std::log(2.0f), .4f, .5f);
  set(12920 + 18 * 34 + 14, 0, 0, 0, 0, .4f, .2f);
  set(12920 + 17 * 34 + 33, .75f, 0, 0, 0, 1, 1);  // Entirely in padding.
  set(12920 + 17 * 34 + 19, 0, 0, std::numeric_limits<float>::infinity(), 0, 1, 1);

  Tensor tensor;
  tensor.type = kFloat32;
  tensor.name = "unknown";  // The board can omit the name on dequantized outputs.
  tensor.dimensions = {1, kCandidates, kColumns};
  tensor.data = rows.data();
  Dictionary params;
  params["input-tensor-region"] = Region(0, 0, 1040, 570);
  std::any output = ObjectDetections{};
  Check(module.Process({tensor}, params, output), "decode output");
  const auto& boxes = std::any_cast<const ObjectDetections&>(output);
  Check(boxes.size() == 3, "NMS and low-score gating");
  CheckBox(boxes[0], "human", 72, 66.f/1040, 132.f/570, 98.f/1040, 196.f/570);
  CheckBox(boxes[1], "human", 40, 700.f/1040, 328.f/570, 764.f/1040, 360.f/570);
  CheckBox(boxes[2], kPpeTrackerOnlyRoi, 20, 400.f/1040, 536.f/570, 432.f/1040, 1.0f);

  tensor.dimensions[1] = 8400;
  Check(!module.Process({tensor}, params, output), "reject legacy shape");
  tensor.dimensions[1] = kCandidates;
  tensor.type = kUint16;
  Check(!module.Process({tensor}, params, output), "reject tensor that requires dequantization");
  tensor.type = kFloat32;
  params["input-tensor-region"] = Region(6, 0, 1088, 608);
  Check(!module.Process({tensor}, params, output), "reject a region outside the input dimensions");
  Check(!module.Configure(labels, R"({"confidence":"0.3"})"), "reject malformed settings");
}

// Optional input for offline comparison with Har8's captured tensor.
void Sample(IModule& module, const char* labels, const char* raw,
            const char* effective_width, const char* effective_height) {
  Check(module.Configure(labels, R"({"confidence":0.1,"nms-iou":0.7})"),
        "configure Har8 evaluation thresholds");
  std::vector<float> rows(kCandidates * kColumns);
  std::ifstream file(raw, std::ios::binary);
  const auto bytes = static_cast<std::streamsize>(rows.size() * sizeof(float));
  Check(bool(file.read(reinterpret_cast<char*>(rows.data()), bytes)) &&
        file.peek() == std::char_traits<char>::eof(), "read Har8 tensor");
  Tensor tensor;
  tensor.type = kFloat32;
  tensor.name = "output";
  tensor.dimensions = {1, kCandidates, kColumns};
  tensor.data = rows.data();
  Dictionary params;
  params["input-tensor-region"] = Region(0, 0, std::stoul(effective_width),
                                             std::stoul(effective_height));
  std::any output = ObjectDetections{};
  Check(module.Process({tensor}, params, output), "decode Har8 tensor");
  std::cout << std::setprecision(9);
  for (const auto& box : std::any_cast<const ObjectDetections&>(output)) {
    std::cout << box.left << ',' << box.top << ',' << box.right << ',' << box.bottom
              << ',' << box.confidence / 100.0f << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 5) return 2;
  const std::unique_ptr<IModule> module(NewModule([](uint32_t, const char*) {}));
  try {
    if (argc == 2) Synthetic(*module, argv[1]);
    else Sample(*module, argv[1], argv[2], argv[3], argv[4]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
