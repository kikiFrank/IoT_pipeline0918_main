#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <chrono>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace aibox::reid {

using BodyFeature = std::array<float, adaface::kFeatureSize>;
bool Normalize(BodyFeature& feature);
float Cosine(const BodyFeature& left, const BodyFeature& right);

struct BodyTemplate {
    BodyFeature feature{};
    double quality = 0;
    uint64_t frame = 0;
};

class BodySamples {
public:
    bool Add(BodyTemplate sample, float similarity);
    BodyFeature Query() const;
    const std::vector<BodyTemplate>& Templates() const { return templates_; }
    unsigned Support() const { return support_; }

private:
    std::vector<BodyTemplate> templates_;
    std::vector<BodyTemplate> alternate_;  // At most one provisional observation.
    uint64_t last_frame_ = 0;
    unsigned support_ = 0;
};

struct BodyIdentityPolicy {
    float similarity = .80f;
    float margin = .06f;
    float new_person_ceiling = .70f;
    size_t capacity = 256;
    std::chrono::seconds ttl{120};
};

struct IdentityObservation {
    std::string track;
    BodySamples samples;
    std::set<uint64_t> excluded;
    std::set<uint64_t> active;
    uint64_t assigned = 0;
};

struct IdentityDecision {
    uint64_t id = 0;
    bool created = false;
    float score = -1;
    float margin = 0;
};

// A single background consumer owns this object. It commits a proposal only
// after TrackManager confirms that its track and evidence are still current.
class BodyIdentityManager {
public:
    using Time = std::chrono::steady_clock::time_point;

    explicit BodyIdentityManager(BodyIdentityPolicy policy) : policy_(policy) {}
    IdentityDecision Decide(const IdentityObservation& observation, Time now);
    void Commit(const IdentityObservation& observation, IdentityDecision decision, Time now);
    void Expire(Time now, const std::set<uint64_t>& active);
    size_t Size() const { return identities_.size(); }

private:
    struct Source {
        std::vector<BodyTemplate> templates;
        Time seen;
    };
    struct Identity {
        std::map<std::string, Source> sources;
        Time seen;
    };

    BodyIdentityPolicy policy_;
    std::map<uint64_t, Identity> identities_;
    uint64_t next_id_ = 1;
};

}  // namespace aibox::reid
