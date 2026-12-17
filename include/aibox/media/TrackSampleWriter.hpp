#pragma once

#include "aibox/reid/BodyIdentityManager.hpp"
#include "aibox/reid/BodyQuality.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace aibox::media {

struct SampleImage {
    unsigned width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

struct TrackSample {
    bool face = false;
    std::string camera, session, track, box_run;
    uint64_t person = 0, temporary = 0, timestamp_ms = 0, frame = 0;
    reid::IdentityDecision identity;
    unsigned identity_samples = 0;
    unsigned frame_width = 0, frame_height = 0;
    std::array<double, 4> bbox{};
    reid::BodyFeature feature{};
    std::shared_ptr<const SampleImage> image;
    double geometry = 0, fiqa = 0, detection = 0;
    reid::BodyQuality body;
};

class TrackSampleWriter {
public:
    explicit TrackSampleWriter(std::filesystem::path media_dir);
    ~TrackSampleWriter();
    TrackSampleWriter(const TrackSampleWriter&) = delete;
    TrackSampleWriter& operator=(const TrackSampleWriter&) = delete;
    bool TryEnqueue(TrackSample sample);
    void Stop();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace aibox::media
