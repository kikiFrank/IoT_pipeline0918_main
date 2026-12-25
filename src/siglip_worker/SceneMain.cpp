#include "aibox/adapter/NatsAdapter.hpp"
#include "aibox/detection/Uuid.hpp"
#include "aibox/media/AnomalySnapshotService.hpp"
#include "aibox/media/SnapshotZoneOverlay.hpp"
#include "aibox/media/MediaReadyEvent.hpp"
#include "aibox/media/NatsMediaReadyTransport.hpp"
#include "aibox/media/SnapshotRequestSubscriber.hpp"
#include "aibox/runtime/DisabledCameras.hpp"
#include "aibox/siglip_worker/ImagePreprocess.hpp"
#include "aibox/siglip_worker/JsonUtil.hpp"
#include "aibox/siglip_worker/SiglipPipelineBuilder.hpp"

#include <gst/video/video.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <locale>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace aibox;
using namespace std::chrono_literals;
using siglip::Embedding;
using siglip::WorkerConfig;
constexpr std::uint64_t kSampleIntervalMs = 1000;
constexpr std::uint64_t kFrameTimeoutMs = 8000;
constexpr std::uint64_t kSourceRetryMs = 1000;
constexpr int kInferTimeoutMs = 5000;
constexpr char kScoreSubject[] = "scene.siglip2.score";
volatile std::sig_atomic_t stopping = 0;

void Stop(int) { stopping = 1; }

struct Prompt {
  std::vector<std::uint8_t> token_bytes;
};

struct PromptPair {
  std::string scene;
  std::string version;
  Prompt positive;
  Prompt negative;
};

struct SceneConfig {
  std::string camera_id, nats_url, media_dir;
  siglip::SiglipLiveSource live;
  std::array<double, 4> roi_xyxy{0.22, 0.245, 0.74, 0.945};
  WorkerConfig image, text;
  std::vector<PromptPair> prompts;
};

struct TextEmbeddings {
  Embedding positive;
  Embedding negative;
};

Prompt LoadPrompt(JsonObject* object) {
  if (siglip::String(object, "text").empty()) throw std::runtime_error("empty scene prompt");
  JsonArray* ids = siglip::Array(object, "input_ids");
  if (json_array_get_length(ids) != 64) throw std::runtime_error("prompt must contain 64 tokens");
  std::array<std::int32_t, 64> tokens{};
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    const double id = siglip::Numeric(json_array_get_element(ids, static_cast<guint>(index)));
    if (!std::isfinite(id) || id < 0 || id > INT32_MAX || std::floor(id) != id)
      throw std::runtime_error("invalid prompt token");
    tokens[index] = static_cast<std::int32_t>(id);
  }
  Prompt result;
  result.token_bytes.resize(sizeof(tokens));
  std::memcpy(result.token_bytes.data(), tokens.data(), sizeof(tokens));
  return result;
}

PromptPair LoadPair(JsonObject* object, const std::string& revision) {
  const auto scene = json_object_has_member(object, "scene")
                         ? siglip::String(object, "scene")
                         : "workstation_organization";
  const auto version = siglip::String(object, "prompt_version");
  if (scene.empty() || version.empty()) throw std::runtime_error("empty scene or prompt version");
  return {scene, version + "-" + revision,
          LoadPrompt(siglip::Object(object, json_object_has_member(object, "positive")
                                              ? "positive" : "clutter")),
          LoadPrompt(siglip::Object(object, json_object_has_member(object, "negative")
                                              ? "negative" : "clean"))};
}

std::string ReadConfig(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read scene configuration: " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

SceneConfig LoadScene(const std::filesystem::path& path, const std::string& contents,
                      JsonObject* root) {
  SceneConfig config;
  config.camera_id = siglip::String(root, "camera_id");
  if (json_object_has_member(root, "frame_socket")) {
    const auto socket = siglip::String(root, "frame_socket");
    config.live.frame_caps = siglip::String(root, "frame_caps");
    if (socket.empty() || config.live.frame_caps.empty() ||
        json_object_has_member(root, "rtsp_url"))
      throw std::runtime_error("invalid shared scene frame source");
    config.live.frame_socket = (path.parent_path() / socket).lexically_normal().string();
  } else {
    config.live.rtsp_url = siglip::String(root, "rtsp_url");
    if (config.live.rtsp_url.rfind("rtsp://", 0) != 0 &&
        config.live.rtsp_url.rfind("rtsps://", 0) != 0)
      throw std::runtime_error("invalid scene RTSP source");
  }
  config.nats_url = siglip::String(root, "nats_url");
  config.media_dir = siglip::String(root, "media_dir");
  if (json_object_has_member(root, "roi_xyxy")) {
    auto* roi = siglip::Array(root, "roi_xyxy");
    if (json_array_get_length(roi) != config.roi_xyxy.size())
      throw std::runtime_error("roi_xyxy requires four normalized coordinates");
    for (guint i = 0; i < config.roi_xyxy.size(); ++i) {
      const auto value = siglip::Numeric(json_array_get_element(roi, i));
      if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::runtime_error("roi_xyxy coordinates must be in [0,1]");
      config.roi_xyxy[i] = value;
    }
    if (config.roi_xyxy[0] >= config.roi_xyxy[2] ||
        config.roi_xyxy[1] >= config.roi_xyxy[3])
      throw std::runtime_error("roi_xyxy must have positive area");
  }
  if (config.camera_id.empty() || config.nats_url.empty() || config.media_dir.empty())
    throw std::runtime_error("invalid scene endpoints");
  const auto revision = siglip::Sha256(contents.data(), contents.size()).substr(0, 12);
  if (json_object_has_member(root, "scenes")) {
    auto* scenes = siglip::Array(root, "scenes");
    std::set<std::string> scene_names;
    for (guint index = 0; index < json_array_get_length(scenes); ++index) {
      auto* entry = json_array_get_element(scenes, index);
      if (!JSON_NODE_HOLDS_OBJECT(entry)) throw std::runtime_error("invalid scene entry");
      auto pair = LoadPair(json_node_get_object(entry), revision);
      if (!scene_names.insert(pair.scene).second) throw std::runtime_error("duplicate scene");
      config.prompts.push_back(std::move(pair));
    }
    if (config.prompts.empty()) throw std::runtime_error("scenes must contain a prompt pair");
  } else {
    config.prompts.push_back(LoadPair(root, revision));
  }

  // Text encoding finishes before the image pipeline starts on the same HTP.
  const auto htp_device_id = json_object_has_member(root, "htp_device_id")
      ? siglip::Integer(root, "htp_device_id")
      : (std::filesystem::exists("/dev/fastrpc-cdsp1") ? 1 : 0);
  if (htp_device_id < 0 || htp_device_id > 1 ||
      !std::filesystem::exists(htp_device_id == 1 ? "/dev/fastrpc-cdsp1" : "/dev/fastrpc-cdsp"))
    throw std::runtime_error("SigLIP2 HTP device unavailable: " + std::to_string(htp_device_id));
  const std::array<WorkerConfig*, 2> encoders{&config.image, &config.text};
  const std::array<const char*, 2> models{"image_encoder", "text_encoder"};
  const std::array<const char*, 2> modules{"siglip2-image", "siglip2-text"};
  for (std::size_t stage = 0; stage < encoders.size(); ++stage) {
    auto& encoder = *encoders[stage];
    encoder.htp_device_id = static_cast<int>(htp_device_id);
    encoder.backend_library = "/usr/lib/libQnnHtp.so";
    encoder.system_library = "/usr/lib/libQnnSystem.so";
    encoder.postprocess_module = modules[stage];
    encoder.model_path = (path.parent_path() / siglip::String(root, models[stage]))
                             .lexically_normal().string();
    if (!std::filesystem::is_regular_file(encoder.model_path))
      throw std::runtime_error("missing encoder: " + encoder.model_path);
  }
  return config;
}

std::vector<SceneConfig> LoadScenes(const std::filesystem::path& path) {
  const auto contents = ReadConfig(path);
  const auto json = siglip::ParseJson(contents);
  auto* root = siglip::RootObject(json.get());
  if (!json_object_has_member(root, "camera_configs"))
    return {LoadScene(path, contents, root)};

  std::vector<SceneConfig> configs;
  std::set<std::string> camera_ids;
  auto* entries = siglip::Array(root, "camera_configs");
  for (guint i = 0; i < json_array_get_length(entries); ++i) {
    auto* entry = json_array_get_element(entries, i);
    if (!JSON_NODE_HOLDS_VALUE(entry) || json_node_get_value_type(entry) != G_TYPE_STRING)
      throw std::runtime_error("invalid scene camera configuration path");
    const auto camera_path = path.parent_path() / json_node_get_string(entry);
    const auto camera_contents = ReadConfig(camera_path);
    const auto camera_json = siglip::ParseJson(camera_contents);
    auto camera = LoadScene(camera_path, camera_contents, siglip::RootObject(camera_json.get()));
    if (!camera_ids.insert(camera.camera_id).second)
      throw std::runtime_error("duplicate scene camera: " + camera.camera_id);
    if (!configs.empty()) {
      const auto& first = configs.front();
      if (camera.image.model_path != first.image.model_path ||
          camera.text.model_path != first.text.model_path ||
          camera.image.htp_device_id != first.image.htp_device_id ||
          camera.nats_url != first.nats_url || camera.media_dir != first.media_dir)
        throw std::runtime_error("scene cameras must share encoders, NATS and media directory");
    }
    configs.push_back(std::move(camera));
  }
  if (configs.empty()) throw std::runtime_error("camera_configs must contain a camera");
  return configs;
}

struct SampleDeleter {
  void operator()(GstSample* sample) const { gst_sample_unref(sample); }
};

struct BufferDeleter {
  void operator()(GstBuffer* buffer) const { gst_buffer_unref(buffer); }
};

struct ConverterDeleter {
  void operator()(GstVideoConverter* converter) const { gst_video_converter_free(converter); }
};

class MappedVideoFrame {
 public:
  MappedVideoFrame(const GstVideoInfo& info, GstBuffer* buffer, GstMapFlags flags) {
    if (!gst_video_frame_map(&frame_, &info, buffer, flags))
      throw std::runtime_error("cannot map video frame");
  }
  ~MappedVideoFrame() { gst_video_frame_unmap(&frame_); }
  MappedVideoFrame(const MappedVideoFrame&) = delete;
  MappedVideoFrame& operator=(const MappedVideoFrame&) = delete;
  GstVideoFrame& frame() { return frame_; }

 private:
  GstVideoFrame frame_{};
};

class SceneImagePreprocessor {
 public:
  explicit SceneImagePreprocessor(const std::array<double, 4>& roi) : roi_(roi) {}

  siglip::OwnedBuffer Prepare(GstSample* sample) {
    GstVideoInfo info{};
    if (!gst_video_info_from_caps(&info, gst_sample_get_caps(sample)) ||
        GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12)
      throw std::runtime_error("invalid scene video caps");
    const int width = GST_VIDEO_INFO_WIDTH(&info);
    const int height = GST_VIDEO_INFO_HEIGHT(&info);
    if (!converter_ || !gst_video_info_is_equal(&input_, &info)) {
      gst_video_info_set_format(&output_, GST_VIDEO_FORMAT_RGB, width, height);
      output_.fps_n = info.fps_n;
      output_.fps_d = info.fps_d;
      output_.par_n = info.par_n;
      output_.par_d = info.par_d;
      converter_.reset(gst_video_converter_new(&info, &output_, nullptr));
      if (!converter_) throw std::runtime_error("cannot create NV12-to-RGB converter");
      input_ = info;
    }
    std::unique_ptr<GstBuffer, BufferDeleter> rgb(
        gst_buffer_new_allocate(nullptr, output_.size, nullptr));
    if (!rgb) throw std::runtime_error("cannot allocate RGB video frame");
    MappedVideoFrame source(info, gst_sample_get_buffer(sample), GST_MAP_READ);
    MappedVideoFrame target(output_, rgb.get(), GST_MAP_WRITE);
    gst_video_converter_frame(converter_.get(), &source.frame(), &target.frame());
    const int x = static_cast<int>(width * roi_[0] + 1e-8);
    const int y = static_cast<int>(height * roi_[1] + 1e-8);
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&target.frame(), 0);
    const auto* data = static_cast<const std::uint8_t*>(
        GST_VIDEO_FRAME_PLANE_DATA(&target.frame(), 0));
    return siglip::PrepareRgbImage(data + y * stride + x * 3,
                                  static_cast<int>(width * roi_[2] + 1e-8) - x,
                                  static_cast<int>(height * roi_[3] + 1e-8) - y, stride);
  }

 private:
  const std::array<double, 4> roi_;
  GstVideoInfo input_{};
  GstVideoInfo output_{};
  std::unique_ptr<GstVideoConverter, ConverterDeleter> converter_;
};

std::vector<TextEmbeddings> EncodePrompts(siglip::SiglipPipelineBuilder& text,
                                         const SceneConfig& config) {
  const auto heartbeat = [] {
    if (stopping) throw std::runtime_error("scene stopping");
  };
  std::vector<TextEmbeddings> embeddings;
  embeddings.reserve(config.prompts.size());
  for (const auto& pair : config.prompts) {
    embeddings.push_back({text.Infer(pair.positive.token_bytes, kInferTimeoutMs, heartbeat),
                          text.Infer(pair.negative.token_bytes, kInferTimeoutMs, heartbeat)});
  }
  return embeddings;
}

double Score(const Embedding& image, const Embedding& text) {
  if (image.values.size() != text.values.size())
    throw std::runtime_error("image and text dimensions differ");
  const double cosine = std::inner_product(
      image.values.begin(), image.values.end(), text.values.begin(), 0.0);
  return 100.0 / (1.0 + std::exp(-(112.66890226978423 * cosine - 16.771724700927734)));
}

std::uint64_t MonotonicMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct SceneFrame {
  media::CachedFrame snapshot;
  siglip::OwnedBuffer rgb;
  std::uint64_t tick = 0;
};

class CameraStream {
 public:
  CameraStream(const SceneConfig& config, std::vector<TextEmbeddings> text_embeddings,
               std::uint64_t phase_ms)
      : config_(config), text_embeddings_(std::move(text_embeddings)),
        preprocess_(config.roi_xyxy), phase_ms_(phase_ms) {}

  const std::string& CameraId() const { return config_.camera_id; }

  void SetEnabled(bool enabled) {
    if (enabled != enabled_) {
      enabled_ = enabled;
      if (enabled_) {
        retry_at_ = 0;
        std::cout << "[SIGLIP_SCENE_ENABLED] camera=" << CameraId() << std::endl;
      } else if (input_) {
        // Closing a capture may block in GStreamer. Other cameras continue
        // using the shared image encoder while this input is being released.
        closing_ = std::async(std::launch::async, [input = std::move(input_)]() mutable {
          input.reset();
        });
      } else if (!closing_.valid()) {
        LogDisabled();
      }
    }
    if (closing_.valid() && closing_.wait_for(0ms) == std::future_status::ready) {
      closing_.get();
      if (!enabled_) LogDisabled();
    }
  }

  std::optional<SceneFrame> TryPrepare() {
    if (!enabled_ || closing_.valid()) return std::nullopt;
    const auto now = MonotonicMs();
    try {
      if (!input_) {
        if (now < retry_at_) return std::nullopt;
        input_ = std::make_unique<siglip::SiglipFrameSource>(config_.live);
        epoch_ = detection::UuidV4();
        sequence_ = 0;
        last_frame_ = now;
        next_tick_ = now + phase_ms_;
      }
      if (now < next_tick_) return std::nullopt;
      std::unique_ptr<GstSample, SampleDeleter> sample(input_->TryPull());
      if (!sample) {
        if (now - last_frame_ >= kFrameTimeoutMs) throw std::runtime_error("scene frame timeout");
        return std::nullopt;
      }
      last_frame_ = now;
      const auto elapsed_ticks = (now - next_tick_) / kSampleIntervalMs;
      const auto tick = next_tick_ + elapsed_ticks * kSampleIntervalMs;
      sequence_ += elapsed_ticks + 1;
      next_tick_ = tick + kSampleIntervalMs;

      SceneFrame prepared;
      prepared.tick = tick;
      auto& frame = prepared.snapshot;
      frame.camera_id = config_.camera_id;
      frame.frame_id = "siglip2-" + epoch_ + "-" + std::to_string(sequence_);
      frame.timestamp_ms = siglip::NowMs();
      if (!media::AnomalySnapshotService::CopySampleToPackedNv12(
              sample.get(), frame.packed_nv12, frame.width, frame.height))
        throw std::runtime_error("cannot copy scene snapshot frame");
      prepared.rgb = preprocess_.Prepare(sample.get());
      if (offline_) {
        std::cout << "[SIGLIP_SCENE_SOURCE_RECOVERED] camera=" << config_.camera_id << std::endl;
        offline_ = false;
      }
      return prepared;
    } catch (const std::exception& error) {
      if (!offline_) {
        std::cerr << "[SIGLIP_SCENE_RECONNECT] camera=" << config_.camera_id
                  << " error=" << error.what() << std::endl;
        offline_ = true;
      }
      input_.reset();
      retry_at_ = MonotonicMs() + kSourceRetryMs;
      return std::nullopt;
    }
  }

  void Publish(SceneFrame prepared, const Embedding& embedding,
               adapter::NatsAdapter& nats, media::FrameSnapshotCache& cache) const {
    const auto frame_id = prepared.snapshot.frame_id;
    const auto timestamp = prepared.snapshot.timestamp_ms;
    if (!cache.Put(std::move(prepared.snapshot))) throw std::runtime_error("cannot cache scene frame");

    for (std::size_t index = 0; index < config_.prompts.size(); ++index) {
      const auto& pair = config_.prompts[index];
      const auto& vectors = text_embeddings_[index];
      using media::MediaReadyEvent;
      std::ostringstream message;
      message.imbue(std::locale::classic());
      message.precision(15);
      message << "{\"schema_version\":1,\"camera_id\":\""
              << MediaReadyEvent::EscapeJson(config_.camera_id)
              << "\",\"scene\":\"" << MediaReadyEvent::EscapeJson(pair.scene)
              << "\",\"frame_id\":\"" << frame_id << "\",\"stream_epoch\":\"" << epoch_
              << "\",\"sample_sequence\":" << sequence_ << ",\"capture_time_ms\":" << timestamp
              << ",\"monotonic_ms\":" << prepared.tick << ",\"prompt_version\":\""
              << MediaReadyEvent::EscapeJson(pair.version)
              << "\",\"clutter_score\":" << Score(embedding, vectors.positive)
              << ",\"clean_score\":" << Score(embedding, vectors.negative)
              << ",\"roi_xyxy\":[" << config_.roi_xyxy[0] << ',' << config_.roi_xyxy[1]
              << ',' << config_.roi_xyxy[2] << ',' << config_.roi_xyxy[3] << "]}";
      const auto payload = message.str();
      if (nats.Publish(kScoreSubject, payload)) {
        std::cout << "[SIGLIP_SCENE_SCORE] " << payload << std::endl;
      } else {
        std::cerr << "[SIGLIP_SCENE_SCORE_DROPPED] frame_id=" << frame_id
                  << " scene=" << pair.scene << '\n';
      }
    }
  }

 private:
  void LogDisabled() const {
    std::cout << "[SIGLIP_SCENE_DISABLED] camera=" << CameraId() << std::endl;
  }

  const SceneConfig& config_;
  const std::vector<TextEmbeddings> text_embeddings_;
  SceneImagePreprocessor preprocess_;
  const std::uint64_t phase_ms_;
  std::unique_ptr<siglip::SiglipFrameSource> input_;
  std::future<void> closing_;
  std::string epoch_;
  std::uint64_t sequence_ = 0;
  std::uint64_t next_tick_ = 0;
  std::uint64_t last_frame_ = 0;
  std::uint64_t retry_at_ = 0;
  bool offline_ = false;
  bool enabled_ = true;
};

void RunStreams(const WorkerConfig& config, std::vector<CameraStream>& cameras,
                adapter::NatsAdapter& nats, media::FrameSnapshotCache& cache,
                runtime::DisabledCameras& disabled_cameras) {
  siglip::SiglipPipelineBuilder image(config);
  image.WaitReady();
  while (!stopping) {
    bool inferred = false;
    for (auto& camera : cameras) {
      if (stopping) return;
      disabled_cameras.Refresh();
      camera.SetEnabled(!disabled_cameras.Contains(camera.CameraId()));
      auto prepared = camera.TryPrepare();
      if (!prepared) continue;
      // Infer waits for the matching PTS before the next camera can submit a frame.
      const auto embedding = image.Infer(std::move(prepared->rgb), kInferTimeoutMs, [] {
        if (stopping) throw std::runtime_error("scene stopping");
      });
      disabled_cameras.Refresh();
      if (disabled_cameras.Contains(camera.CameraId())) {
        camera.SetEnabled(false);
        continue;
      }
      camera.Publish(std::move(*prepared), embedding, nats, cache);
      inferred = true;
    }
    if (!inferred) std::this_thread::sleep_for(10ms);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: aibox_siglip_scene CONFIG.json\n";
    return 2;
  }
  std::signal(SIGINT, Stop);
  std::signal(SIGTERM, Stop);
  gst_init(nullptr, nullptr);
  try {
    const auto configs = LoadScenes(argv[1]);
    const auto& config = configs.front();
    adapter::NatsAdapter nats;
    adapter::NatsAdapter::Config nats_config;
    nats_config.nats_url = config.nats_url;
    nats_config.client_name = "aibox-siglip-scene";
    nats_config.max_pending = 0;
    if (!nats.Connect(nats_config)) throw std::runtime_error("scene NATS connection failed");
    media::MediaFileWriter writer(config.media_dir);
    if (!writer.EnsureDirectory()) throw std::runtime_error("scene media directory is unavailable");
    media::GstSnapshotEncoder jpeg;
    media::GstThumbnailEncoder thumbnail;
    media::NatsMediaReadyTransport transport(nats);
    media::FrameCacheConfig cache_config;
    cache_config.ttl_ms = 30'000;
    cache_config.max_frames_per_camera = 32;
    // Preserve the per-camera cache window for the unified 1080p frame sockets.
    constexpr std::size_t kFrameBytes1080p = 1920u * 1080u * 3u / 2u;
    cache_config.max_total_bytes = std::max(cache_config.max_total_bytes,
        kFrameBytes1080p * cache_config.max_frames_per_camera * configs.size());
    media::FrameSnapshotCache cache(cache_config);
    media::SnapshotZoneOverlay snapshot_zones(nats);
    if (!snapshot_zones.Start()) {
      std::cerr << "[WARN] Could not subscribe to snapshot Zone updates" << std::endl;
    }
    media::AnomalySnapshotService snapshot(jpeg, thumbnail, writer, transport);
    snapshot.SetFrameOverlay(
        [&snapshot_zones](const std::string& camera_id, std::vector<uint8_t>& packed_nv12,
                          uint32_t width, uint32_t height,
                          const std::vector<uint8_t>* source) {
          snapshot_zones.Draw(camera_id, packed_nv12, width, height, source);
        });
    snapshot.SetFrameCache(&cache);
    std::vector<std::string> camera_ids;
    for (const auto& camera : configs) camera_ids.push_back(camera.camera_id);
    media::SnapshotRequestSubscriber subscriber(
        nats, snapshot, media::SnapshotRequestSubscriber::kSiglip2Subject, std::move(camera_ids));
    snapshot.Start();
    try {
      if (!subscriber.Start()) throw std::runtime_error("scene snapshot subscription failed");
      std::vector<CameraStream> cameras;
      cameras.reserve(configs.size());
      {
        siglip::SiglipPipelineBuilder text(config.text);
        text.WaitReady();
        for (std::size_t i = 0; i < configs.size(); ++i) {
          auto embeddings = EncodePrompts(text, configs[i]);
          cameras.emplace_back(configs[i], std::move(embeddings),
                               kSampleIntervalMs * i / configs.size());
        }
        // Release the text context on the HTP before creating the image encoder.
        text.Stop();
      }
      std::cout << "[SIGLIP_SCENE_TEXT_READY] pipeline=NULL cameras="
                << cameras.size() << std::endl;
      auto disabled_cameras = runtime::DisabledCameras::FromEnvironment();
      while (!stopping) {
        try {
          RunStreams(config.image, cameras, nats, cache, disabled_cameras);
        } catch (const std::exception& error) {
          if (stopping) break;
          if (cache.Frames() == 0) throw;
          std::cerr << "[SIGLIP_SCENE_RECONNECT] encoder error=" << error.what() << std::endl;
          std::this_thread::sleep_for(1s);
        }
      }
    } catch (...) {
      snapshot.Stop();
      subscriber.Stop();
      throw;
    }
    snapshot.Stop();
    subscriber.Stop();
  } catch (const std::exception& error) {
    if (stopping) return 0;
    std::cerr << "[SIGLIP_SCENE_FAILED] " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
