#pragma once

#include "aibox/face/AdaFaceProtocol.hpp"

#include <chrono>
#include <deque>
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
    uint64_t timestamp_ms = 0;
    double detection = 0;
};

class BodySamples {
public:
    bool Add(BodyTemplate sample, size_t capacity, float diversity_threshold = 2.f);
    // Only recent, mutually consistent observations enter the query.
    std::vector<BodyTemplate> Consensus(size_t count, float similarity) const;
    std::vector<BodyTemplate> Evidence(size_t count, float similarity) const;
    void DiscardBefore(uint64_t frame);
    const std::deque<BodyTemplate>& History() const { return history_; }

private:
    std::deque<BodyTemplate> history_;
};

struct BodyIdentityPolicy {
    float similarity = .70f;
    float margin = .06f;
    float uncertain_margin = .08f;
    // Negative uses similarity minus uncertain_margin.
    float learn_similarity = -1;
    float duplicate_similarity = .985f;
    double learn_min_quality = 0;
    size_t capacity = 0;
    std::chrono::seconds ttl{0};
    size_t max_per_identity = 20;
    size_t max_per_track = 5;
    size_t top_k = 3;
    size_t pending_samples = 3;
    bool evidence_policy = false;
    float single_match_similarity = .76f;
    double single_min_quality = .70;
    std::chrono::milliseconds independent_min_observed{1500};
    size_t actor_slots = 0;
    bool camera_pairs = false;
    double enrollment_detection = 0;
    float NewPersonCeiling() const;
    float LearnFloor() const;
};

enum class IdentityStatus { Pending, Matched, New, Uncertain, Short, NoEmbedding };
const char* StatusName(IdentityStatus status);

struct IdentityObservation {
    std::string track;
    std::vector<BodyTemplate> samples;
    std::set<uint64_t> excluded;
    std::set<uint64_t> active;
    bool final = false;
    bool budget_spent = false;
    size_t history_count = 0;
    bool settle = false;
    std::chrono::milliseconds observed_for{0};
    // A calibrated scene has independent location evidence for contemporaneous tracks.
    float appearance_floor = 0;
    bool corroborated_views = false;
    std::set<uint64_t> reserved{};
    std::set<uint64_t> incompatible{};
    uint64_t rejected = 0;
    bool displaced = false;
    bool reviewing_revocation = false;
};

struct IdentityDecision {
    uint64_t id = 0;
    IdentityStatus status = IdentityStatus::Pending;
    float score = -1;
    float margin = 0;
    const char* reason = "insufficient_evidence";
    uint64_t candidate = 0, blocked = 0;
    float blocked_score = -1;
    const char* veto = "none";
};

// Accessed only by the identity worker.
class BodyIdentityManager {
public:
    using Time = std::chrono::steady_clock::time_point;

    explicit BodyIdentityManager(BodyIdentityPolicy policy);
    bool LoadActorCalibration(const std::string& path);
    bool ActorSwitch(uint64_t id, const std::vector<BodyTemplate>& recent) const;
    IdentityDecision Decide(const IdentityObservation& observation, Time now) const;
    bool Bind(const IdentityObservation& observation, const IdentityDecision& decision, Time now);
    // Only a confirmed face may seed a reserved identity without body evidence.
    void BindActor(uint64_t id, const std::string& track, const std::vector<BodyTemplate>& samples, Time now);
    void Learn(uint64_t id, const std::string& track, const BodyTemplate& sample, Time now);
    void Revoke(uint64_t id, const std::string& track);
    float Score(uint64_t id, const BodyFeature& query) const;
    bool Consistent(uint64_t id, const BodyFeature& query) const;
    void Expire(Time now, const std::set<uint64_t>& active);
    bool Contains(uint64_t id) const { return identities_.count(id) != 0; }
    size_t Size() const { return identities_.size(); }
    size_t TemplateCount() const { return template_count_; }
    size_t EvictedCount() const { return evicted_count_; }
    size_t ExpiredCount() const { return expired_count_; }
    size_t EmptyReclaimedCount() const { return empty_reclaimed_count_; }

private:
    using Samples = std::vector<BodyTemplate>;
    struct Projection { BodyFeature weights{}; float bias = 0; };
    std::vector<Projection> calibration_;
    struct Prediction { uint64_t slot = 0; float top = 0, next = 0; };
    Prediction Predict(const BodyFeature& query) const;
    bool Eligible(const BodyTemplate& sample, bool displaced = false) const;
    struct Identity {
        std::map<std::string, Samples> sources;
        Time seen;
        size_t size = 0;
        bool guarded = false;
    };
    float Score(const Identity& identity, const BodyFeature& query, const std::string& excluded,
                float* nearest = nullptr) const;
    void Insert(Identity& identity, const std::string& track, const BodyTemplate& sample);
    void InsertPair(Identity& identity, const std::string& track, const BodyTemplate& sample);
    BodyIdentityPolicy policy_;
    std::map<uint64_t, Identity> identities_;
    size_t template_count_ = 0;
    size_t evicted_count_ = 0;
    size_t expired_count_ = 0;
    size_t empty_reclaimed_count_ = 0;
    uint64_t next_id_ = 1;
};

}  // namespace aibox::reid
