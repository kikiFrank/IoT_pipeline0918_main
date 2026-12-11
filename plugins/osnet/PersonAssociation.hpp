#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace aibox::reid {

using Feature = std::array<float, adaface::kFeatureSize>;

struct Person {
    uint32_t local_id;
    uint32_t x, y, width, height;
    uint64_t global_id = 0;
    bool sampleable = true;
};

struct AssociationPolicy {
    float similarity = 0.80f;
    float new_person_ceiling = 0.70f;
    float margin = 0.06f;
    int64_t identity_ttl_us = 120'000'000;
    std::size_t identity_limit = 256;
};

class PersonAssociation {
public:
    explicit PersonAssociation(AssociationPolicy policy = {}) : policy_(policy) {}
    std::optional<Person> Observe(const std::string& camera, uint64_t epoch,
                                  int64_t now, std::vector<Person>& people);
    void MarkSample(const std::string& camera, uint64_t epoch, uint32_t track_id, int64_t now);
    void Forget(const std::string& camera, uint64_t epoch);
    void Accept(const std::string& camera, uint64_t epoch,
                const adaface::Result& result, int64_t now);

private:
    struct Track {
        uint64_t global_id = 0;
        uint64_t last_result_frame = 0;
        int64_t last_seen = 0;
        int64_t last_sample = 0;
        std::deque<uint64_t> votes;
        std::vector<Feature> new_person_samples;
    };
    struct Camera {
        uint64_t epoch = 0;
        std::map<uint32_t, Track> tracks;
    };
    struct Template {
        std::string camera;
        Feature feature;
    };
    struct Identity {
        int64_t last_seen;
        std::deque<Template> templates;
    };

    void AddTemplate(Identity& identity, const std::string& camera,
                     const Feature& feature, int64_t now);
    bool HeldByAnother(const Camera& camera, const Track& track, uint64_t id, int64_t now) const;

    const AssociationPolicy policy_;
    std::mutex mutex_;
    std::map<std::string, Camera> cameras_;
    std::map<uint64_t, Identity> identities_;
    uint64_t next_id_ = 1;
};

}  // namespace aibox::reid
