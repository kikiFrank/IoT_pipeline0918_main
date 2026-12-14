#include "../../plugins/mlpostprocess_roi/modules/object-detection/ml-postprocess-yolox-ppe.cc"

#include <stdexcept>

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  Module module([](uint32_t, const char*) {});
  Check(module.Configure(argv[1], R"({"confidence":25,"nms-iou":0.45})"),
        "configure five PPE classes");

  std::vector<float> rows(8400 * 10, 0.0f);
  auto set_box = [&](int row, int cls, float x, float y, float w, float h, float score) {
    float* values = rows.data() + row * 10;
    values[0] = x;
    values[1] = y;
    values[2] = w;
    values[3] = h;
    values[4] = 1.0f;
    values[5 + cls] = score;
  };
  set_box(0, 0, 100, 260, 120, 200, 0.90f);
  set_box(1, 3, 101, 260, 120, 200, 0.97f);
  set_box(2, 4, 100, 180, 40, 40, 0.87f);
  set_box(3, 1, 100, 170, 20, 12, 0.92f);
  set_box(4, 4, 240, 180, 40, 40, 0.84f);
  set_box(5, 2, 100, 270, 74, 60, 0.81f);
  set_box(6, 4, 310, 30, 28, 24, 0.98f);  // Padding, outside the image.

  Tensor tensor;
  tensor.type = kFloat32;
  tensor.name = "unknown";
  tensor.dimensions = {1, 8400, 10};
  tensor.data = rows.data();
  Dictionary params;
  params["input-tensor-region"] = Region(0, 140, 640, 360);
  std::any output = ObjectDetections{};
  Check(module.Process({tensor}, params, output), "process five-class tensor");
  const auto& found = std::any_cast<const ObjectDetections&>(output);
  Check(found.size() == 4 && found[0].name == "gesture" &&
        found[1].name == "white_hat" && found[2].name == "head" &&
        found[3].name == "white_cloth",
        "nested head/hat compete, separate head and clothing remain");
  Check(std::abs(found[1].top - 24.0f / 360.0f) < 1e-5f,
        "remove centred letterbox offset from the winning box");

  set_box(2, 4, 100, 180, 40, 40, 0.95f);
  output = ObjectDetections{};
  Check(module.Process({tensor}, params, output), "process bare head winner");
  const auto reversed = std::any_cast<ObjectDetections>(output);
  Check(reversed.size() == 4 && reversed[1].name == "head" &&
        reversed[2].name == "head", "the higher-confidence bare head can win");

  tensor.name = "output";
  tensor.type = kUint16;
  tensor.qscale = 0.010269321501255035f;
  tensor.qoffset = -1266;
  std::vector<std::uint16_t> quantized;
  quantized.reserve(rows.size());
  for (float value : rows) {
    quantized.push_back(static_cast<std::uint16_t>(
        std::round(value / tensor.qscale - tensor.qoffset)));
  }
  tensor.data = quantized.data();
  output = ObjectDetections{};
  Check(module.Process({tensor}, params, output), "process native U16 tensor");
  const auto& native = std::any_cast<const ObjectDetections&>(output);
  Check(native.size() == reversed.size(), "U16 preserves the detection count");
  for (std::size_t i = 0; i < native.size(); ++i) {
    Check(native[i].name == reversed[i].name, "U16 preserves the winning class");
    Check(std::abs(native[i].top - reversed[i].top) < 0.0001f,
          "U16 restores the same vertical coordinates");
  }

  tensor.dimensions = {1, 8400, 9};
  Check(!module.Process({tensor}, params, output), "reject the old four-class shape");

  tensor.dimensions = {1, 8400, 10};
  tensor.type = kFloat32;
  tensor.data = rows.data();
  std::fill(rows.begin(), rows.end(), 0.0f);
  set_box(0, 0,  60, 250, 50, 100, 0.70f);
  set_box(1, 3,  61, 250, 50, 100, 0.69f);  // Duplicate of a public person.
  set_box(2, 3, 160, 250, 50, 100, 0.50f);
  set_box(3, 0, 260, 250, 50, 100, 0.10f);
  set_box(4, 0, 360, 250, 50, 100, 0.099f);
  set_box(5, 4, 460, 250, 50, 100, 0.65f);
  set_box(6, 1, 560, 250, 50, 100, 0.45f);
  set_box(7, 2, 530, 250, 50, 100, 0.50f);
  Module tracking([](uint32_t, const char*) {});
  Check(tracking.Configure(argv[1], R"({"confidence":70,"tracker-confidence":10,"nms-iou":0.45})"),
        "configure tracking-only candidates");
  output = ObjectDetections{};
  Check(tracking.Process({tensor}, params, output), "decode public and private boxes");
  const auto& split = std::any_cast<const ObjectDetections&>(output);
  Check(split.size() == 3 && split[0].name == "human" && split[0].confidence == 70.0f &&
        split[1].name == kPpeTrackerOnlyRoi && split[1].confidence == 50.0f &&
        split[2].name == kPpeTrackerOnlyRoi && split[2].confidence == 10.0f &&
        split[1].color == 0u && split[2].color == 0u,
        "keep only two extra people after NMS, no lower-scored PPE or duplicate boxes");
  Module original([](uint32_t, const char*) {});
  Check(original.Configure(argv[1], R"({"confidence":70,"nms-iou":0.45})"),
        "configure public-only mode");
  output = ObjectDetections{};
  Check(original.Process({tensor}, params, output) &&
        std::any_cast<const ObjectDetections&>(output).size() == 1,
        "without tracker-confidence the legacy result is unchanged");
}
