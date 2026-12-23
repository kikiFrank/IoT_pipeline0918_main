#include "ppe-tracker-roi.h"
#include "qti-ml-post-process.h"
#include "qti-labels-parser.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr uint32_t kWidth = 1088;
constexpr uint32_t kHeight = 608;
constexpr uint32_t kStrides[] = {8, 16, 32};
constexpr uint32_t kCandidates = 13566;
constexpr uint32_t kColumns = 6;
constexpr char kModuleName[] = "yolox-s-tracker-mot17";
constexpr char kPublicLabel[] = "human";
static_assert((kWidth / 8) * (kHeight / 8) + (kWidth / 16) * (kHeight / 16) +
              (kWidth / 32) * (kHeight / 32) == kCandidates);

struct Candidate {
  float left;
  float top;
  float right;
  float bottom;
  float score;
};

bool Suppresses(const Candidate& a, const Candidate& b, double threshold) {
  const double width = std::min(a.right, b.right) - std::max(a.left, b.left);
  const double height = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
  if (width <= 0.0 || height <= 0.0) return false;
  const double intersection = width * height;
  const double area_a = (double{a.right} - a.left) * (double{a.bottom} - a.top);
  const double area_b = (double{b.right} - b.left) * (double{b.bottom} - b.top);
  return intersection > threshold * (area_a + area_b - intersection);
}

bool ReadNumber(const JsonValue& settings, const char* name, float& value) {
  const auto& keys = settings.GetObject();
  const auto found = keys.find(name);
  if (found == keys.end()) return true;
  if (found->second->GetType() != JsonType::Number) return false;
  value = static_cast<float>(found->second->AsNumber());
  return std::isfinite(value);
}

class Module final : public IModule {
 public:
  explicit Module(LogCallback logger) : logger_(logger) {}

  std::string Caps() override {
    return R"({"type":"object-detection","tensors":[{"format":["FLOAT32"],"dimensions":[[1,13566,6]]}]})";
  }

  bool Configure(const std::string& labels_file,
                 const std::string& json_settings) override {
    LabelsParser labels;
    if (!labels.LoadFromFile(labels_file) || labels.Size() != 1 ||
        labels.GetLabel(0) != kPublicLabel) {
      LOG(logger_, kError, "%s requires one label named human", kModuleName);
      return false;
    }
    float public_confidence = 30.0f;
    float tracker_confidence = 100.0f;
    float nms = 0.7f;
    if (!json_settings.empty()) {
      const auto settings = JsonValue::Parse(json_settings);
      if (!settings || settings->GetType() != JsonType::Object ||
          !ReadNumber(*settings, "confidence", public_confidence) ||
          !ReadNumber(*settings, "tracker-confidence", tracker_confidence) ||
          !ReadNumber(*settings, "nms-iou", nms) ||
          public_confidence <= 0.0f || public_confidence > 100.0f ||
          tracker_confidence <= 0.0f || tracker_confidence > 100.0f ||
          nms <= 0.0f || nms > 1.0f) {
        LOG(logger_, kError, "%s invalid confidence or NMS settings", kModuleName);
        return false;
      }
    }
    public_threshold_ = public_confidence / 100.0f;
    candidate_threshold_ = std::min(public_confidence, tracker_confidence) / 100.0f;
    nms_iou_ = nms;
    color_ = labels.GetColor(0);
    return true;
  }

  bool Process(const Tensors& tensors, Dictionary& params,
               std::any& output) override {
    auto* detections = std::any_cast<ObjectDetections>(&output);
    if (tensors.size() != 1 || !detections) {
      LOG(logger_, kError, "%s expects one tensor and ObjectDetections output", kModuleName);
      return false;
    }
    const auto& tensor = tensors.front();
    if (tensor.type != kFloat32 || !tensor.data ||
        (tensor.name != "output" && tensor.name != "unknown") ||
        tensor.dimensions != std::vector<uint32_t>{1, kCandidates, kColumns}) {
      LOG(logger_, kError, "%s expects FLOAT32 output [1,13566,6]", kModuleName);
      return false;
    }
    const auto item = params.find("input-tensor-region");
    const auto* region = item == params.end() ? nullptr : std::any_cast<Region>(&item->second);
    if (!region || region->x >= kWidth || region->y >= kHeight ||
        !region->width || region->width > kWidth - region->x ||
        !region->height || region->height > kHeight - region->y) {
      LOG(logger_, kError, "%s missing or invalid input-tensor-region", kModuleName);
      return false;
    }
    if (!logged_tensor_) {
      LOG(logger_, kLog, "%s runtime tensor name=%s type=FLOAT32 dims=[1,13566,6]",
          kModuleName, tensor.name.c_str());
      logged_tensor_ = true;
    }

    const auto* row = static_cast<const float*>(tensor.data);
    std::vector<Candidate> candidates;
    candidates.reserve(256);
    for (const auto stride : kStrides) {
      for (uint32_t y = 0; y < kHeight / stride; ++y) {
        for (uint32_t x = 0; x < kWidth / stride; ++x, row += kColumns) {
          if (!std::isfinite(row[4]) || !std::isfinite(row[5])) continue;
          // Both channels already passed sigmoid in the exported graph.
          const float score = std::clamp(row[4], 0.0f, 1.0f) *
                              std::clamp(row[5], 0.0f, 1.0f);
          if (score < candidate_threshold_) continue;
          const float cx = (row[0] + x) * stride;
          const float cy = (row[1] + y) * stride;
          const float hw = std::exp(row[2]) * stride * 0.5f;
          const float hh = std::exp(row[3]) * stride * 0.5f;
          const Candidate box{cx - hw, cy - hh, cx + hw, cy + hh, score};
          if (!std::isfinite(box.left) || !std::isfinite(box.top) ||
              !std::isfinite(box.right) || !std::isfinite(box.bottom) ||
              box.left >= box.right || box.top >= box.bottom) continue;
          candidates.push_back(box);
        }
      }
    }

    std::stable_sort(candidates.begin(), candidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    std::vector<Candidate> kept;
    kept.reserve(candidates.size());
    // Match the actual integer resize dimensions emitted by the converter.
    const auto normalize = [](float v, uint32_t origin, uint32_t extent) {
      return std::clamp((v - origin) / extent, 0.0f, 1.0f);
    };
    for (const auto& box : candidates) {
      if (std::any_of(kept.begin(), kept.end(), [&](const Candidate& selected) {
            return Suppresses(selected, box, nms_iou_);
          })) continue;
      // Match Har8 NMS on decoded boxes before clipping away letterbox padding.
      kept.push_back(box);
      const float left = normalize(box.left, region->x, region->width);
      const float top = normalize(box.top, region->y, region->height);
      const float right = normalize(box.right, region->x, region->width);
      const float bottom = normalize(box.bottom, region->y, region->height);
      if (left >= right || top >= bottom) continue;
      const bool tracker_only = box.score < public_threshold_;
      detections->emplace_back(tracker_only ? kPpeTrackerOnlyRoi : kPublicLabel,
                              box.score * 100.0f, left, top, right, bottom);
      detections->back().color = tracker_only ? 0u : color_;
    }
    return true;
  }

 private:
  LogCallback logger_;
  float public_threshold_ = 0.30f;
  float candidate_threshold_ = 0.30f;
  float nms_iou_ = 0.7f;
  uint32_t color_ = 0;
  bool logged_tensor_ = false;
};

}  // namespace

IModule* NewModule(LogCallback logger) { return new Module(logger); }
