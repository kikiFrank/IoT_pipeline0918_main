#include "aibox/reid/BodyIdentityManager.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <numeric>
#include <string_view>

namespace aibox::reid {
namespace {

constexpr float kScoreEpsilon = 1e-6f;
constexpr float kRepeatedViewFloor = .92f;

BodyFeature Query(const std::vector<BodyTemplate>& samples) {
    BodyFeature result{};
    for (const auto& sample : samples)
        std::transform(result.begin(), result.end(), sample.feature.begin(), result.begin(), std::plus<float>{});
    Normalize(result);
    return result;
}

class TopScores {
public:
    explicit TopScores(size_t count) : count_(count) {}
    void Add(float score) {
        if (size_ == count_ && score <= scores_[size_ - 1]) return;
        if (size_ < count_) ++size_;
        size_t i = size_ - 1;
        while (i && score > scores_[i - 1]) {
            scores_[i] = scores_[i - 1];
            --i;
        }
        scores_[i] = score;
    }
    bool Empty() const { return size_ == 0; }
    float Mean() const {
        return size_ ? std::accumulate(scores_.begin(), scores_.begin() + size_, 0.f) / size_ : -1.f;
    }

private:
    // The runtime configuration limits K to 20.
    std::array<float, 20> scores_{};
    size_t count_, size_ = 0;
};

}  // namespace

bool Normalize(BodyFeature& feature) {
    double squares = 0;
    for (float value : feature) squares += double(value) * value;
    const double norm = std::sqrt(squares);
    if (!std::isfinite(norm) || norm < 1e-8) return false;
    for (auto& value : feature) value = static_cast<float>(value / norm);
    return true;
}

float Cosine(const BodyFeature& left, const BodyFeature& right) {
    return std::clamp(std::inner_product(left.begin(), left.end(), right.begin(), 0.f), -1.f, 1.f);
}

bool BodySamples::Add(BodyTemplate sample, size_t capacity, float diversity_threshold) {
    if ((!history_.empty() && sample.frame <= history_.back().frame) ||
        !std::isfinite(sample.quality) || !Normalize(sample.feature)) return false;
    history_.push_back(std::move(sample));
    if (history_.size() > capacity) {
        // Keep the newest three frames for drift detection. In the rest of the
        // history, retire redundant views before dropping a distinct one.
        auto victim = history_.begin();
        const auto recent = std::prev(history_.end(), std::min<size_t>(3, history_.size()));
        if (const auto redundant = std::find_if(history_.begin(), recent, [&](const auto& old) {
                return Cosine(old.feature, history_.back().feature) >= diversity_threshold;
            }); redundant != recent) victim = redundant;
        history_.erase(victim);
    }
    return true;
}

std::vector<BodyTemplate> BodySamples::Consensus(size_t count, float similarity) const {
    std::vector<BodyTemplate> recent;
    for (auto it = history_.rbegin(); it != history_.rend() && recent.size() < count; ++it) {
        if (std::any_of(recent.begin(), recent.end(), [&](const auto& sample) {
                return Cosine(sample.feature, it->feature) + kScoreEpsilon < similarity;
            })) break;
        recent.push_back(*it);
    }
    return recent;
}

std::vector<BodyTemplate> BodySamples::Evidence(size_t count, float similarity) const {
    // Use a recent view as the query anchor. An isolated latest sample can be
    // skipped when the two preceding observations corroborate another view.
    auto fallback = Consensus(1, similarity);
    auto anchor = history_.rbegin();
    for (unsigned attempt = 0; attempt < 2 && anchor != history_.rend(); ++anchor, ++attempt) {
        std::vector<BodyTemplate> view{*anchor};
        for (auto it = std::next(anchor); it != history_.rend() && view.size() < count; ++it) {
            const bool consistent = std::all_of(view.begin(), view.end(), [&](const auto& sample) {
                return Cosine(sample.feature, it->feature) + kScoreEpsilon >= similarity;
            });
            if (consistent) view.push_back(*it);
        }
        if (view.size() >= 2) return view;
    }
    return fallback;
}

void BodySamples::DiscardBefore(uint64_t frame) {
    while (!history_.empty() && history_.front().frame < frame) history_.pop_front();
}

float BodyIdentityPolicy::NewPersonCeiling() const { return std::max(0.f, similarity - uncertain_margin); }
float BodyIdentityPolicy::LearnFloor() const {
    return learn_similarity >= 0 ? learn_similarity : NewPersonCeiling();
}

const char* StatusName(IdentityStatus status) {
    switch (status) {
        case IdentityStatus::Pending: return "PENDING";
        case IdentityStatus::Matched: return "MATCHED";
        case IdentityStatus::New: return "NEW";
        case IdentityStatus::Uncertain: return "UNCERTAIN";
        case IdentityStatus::Short: return "SHORT";
        case IdentityStatus::NoEmbedding: return "NO_EMBEDDING";
    }
    return "PENDING";
}

BodyIdentityManager::BodyIdentityManager(BodyIdentityPolicy policy) : policy_(policy) {
    for (; next_id_ <= policy_.actor_slots; ++next_id_) identities_.try_emplace(next_id_);
}

bool BodyIdentityManager::LoadActorCalibration(const std::string& path) {
    std::ifstream file(path);
    file.imbue(std::locale::classic());
    if (!policy_.actor_slots) return false;
    std::vector<Projection> model(policy_.actor_slots);
    for (auto& row : model) {
        for (float& w : row.weights)
            if (!(file >> w) || !std::isfinite(w)) return false;
        if (!(file >> row.bias) || !std::isfinite(row.bias)) return false;
    }
    if (!(file >> std::ws).eof() || file.bad()) return false;
    calibration_ = std::move(model);
    return true;
}

bool BodyIdentityManager::Eligible(const BodyTemplate& sample, bool displaced) const {
    return sample.quality >= policy_.learn_min_quality &&
           (sample.detection >= policy_.enrollment_detection ||
            (displaced && sample.quality >= policy_.single_min_quality));
}

void BodyIdentityManager::BindActor(uint64_t id, const std::string& track,
                                    const std::vector<BodyTemplate>& samples, Time now) {
    if (!id || id > policy_.actor_slots) return;
    auto& identity = identities_.at(id);
    identity.seen = now;
    for (const auto& sample : samples)
        if (sample.quality >= policy_.learn_min_quality) Insert(identity, track, sample);
}

float BodyIdentityManager::Score(const Identity& identity, const BodyFeature& query,
                                 const std::string& excluded, float* nearest) const {
    const size_t k = std::clamp<size_t>(policy_.top_k, 1, 20);
    TopScores tracks(k);
    for (const auto& [track, samples] : identity.sources) {
        if (track == excluded) continue;
        TopScores scores(k);
        for (const auto& entry : samples) {
            const float score = Cosine(query, entry.feature);
            scores.Add(score);
            if (nearest) *nearest = std::max(*nearest, score);
        }
        if (!scores.Empty()) tracks.Add(scores.Mean());
    }
    return tracks.Mean();
}

BodyIdentityManager::Prediction BodyIdentityManager::Predict(const BodyFeature& query) const {
    Prediction result;
    for (size_t i = 0; i < calibration_.size(); ++i) {
        const auto& row = calibration_[i];
        const float value = std::inner_product(row.weights.begin(), row.weights.end(), query.begin(), row.bias);
        if (value > result.top) result = {i + 1, value, result.top};
        else result.next = std::max(result.next, value);
    }
    return result;
}

bool BodyIdentityManager::ActorSwitch(uint64_t id, const std::vector<BodyTemplate>& recent) const {
    if (!id || id > calibration_.size() || recent.size() < 2) return false;
    const auto a = Predict(recent[0].feature);
    const auto b = Predict(recent[1].feature);
    return a.slot != id && a.slot == b.slot && std::min(a.top, b.top) >= .45f &&
           std::min(a.top - a.next, b.top - b.next) >= .15f;
}

bool BodyIdentityManager::Consistent(uint64_t id, const BodyFeature& query) const {
    if (!calibration_.empty()) {
        const auto [slot, top, next] = Predict(query);
        if (top >= .45f && top - next >= .15f && slot != id) return false;
        if (id <= policy_.actor_slots && top < .16f) return false;
        // Use the same view support as initial admission. A front-view
        // average cannot invalidate a confirmed side or rear view.
        if (id && slot == id && top >= .35f && top - next >= .15f) {
            float peak = -1;
            Score(identities_.at(id), query, {}, &peak);
            return peak >= .55f;
        }
    }
    return Score(id, query) >= policy_.LearnFloor();
}

float BodyIdentityManager::Score(uint64_t id, const BodyFeature& query) const {
    const auto it = identities_.find(id);
    if (it == identities_.end()) return -1.f;
    // Don't revoke a confirmed, nearly identical view merely because the
    // same identity also has very different views on other cameras.
    float nearest = -1;
    const float mean = Score(it->second, query, {},
                             policy_.actor_slots && policy_.evidence_policy ? &nearest : nullptr);
    return nearest >= kRepeatedViewFloor ? nearest : mean;
}

void BodyIdentityManager::Expire(Time now, const std::set<uint64_t>& active) {
    for (auto it = identities_.begin(); it != identities_.end();) {
        if (it->first <= policy_.actor_slots || active.count(it->first)) {
            // Capacity eviction also needs recency when TTL is disabled.
            it->second.seen = now;
            ++it;
        } else if (!it->second.size) {
            it = identities_.erase(it);
            ++empty_reclaimed_count_;
        } else if (policy_.ttl.count() > 0 && now - it->second.seen >= policy_.ttl) {
            template_count_ -= it->second.size;
            it = identities_.erase(it);
            ++expired_count_;
        } else {
            ++it;
        }
    }
}

IdentityDecision BodyIdentityManager::Decide(const IdentityObservation& o, Time now) const {
    const bool single = o.samples.size() == 1;
    const bool trusted_single = policy_.evidence_policy && single &&
        o.samples.front().quality >= std::max(policy_.single_min_quality, policy_.learn_min_quality);
    if (o.samples.size() < 2 && !trusted_single) {
        if ((o.final || o.budget_spent) && !o.samples.empty())
            return {0, IdentityStatus::Uncertain, -1, 0, "inconsistent_samples"};
        return {};
    }
    const auto query = Query(o.samples);
    // Optional fixed-scene, open-set classifier on the same OSNet embedding.
    // Negative examples are other uniforms and background. Never use camera,
    // frame number or time in this decision. A blocked winner stays blocked.
    if (!calibration_.empty()) {
        const auto [slot, top, next] = Predict(query);
        if (slot && top >= (single ? .45f : .35f) && top - next >= .15f) {
            float peak = -1;
            Score(identities_.at(slot), query, o.track, &peak);
            if (peak >= std::max(.55f, o.appearance_floor)) {
                if (o.excluded.count(slot) || o.reserved.count(slot) ||
                    o.incompatible.count(slot) || slot == o.rejected)
                    return {0, IdentityStatus::Uncertain, peak, top - next, "actor_blocked"};
                return {slot, IdentityStatus::Matched, peak, top - next, "actor_body"};
            }
        }
    }
    // Low-confidence stationary objects can also resemble a worker who
    // is already enrolled. Require supporting evidence before either path.
    if (policy_.enrollment_detection > 0 && !o.displaced &&
        std::none_of(o.samples.begin(), o.samples.end(), [&](const auto& s) { return Eligible(s); }))
        return {0, IdentityStatus::Uncertain, -1, 0, "weak_stationary"};
    float best = -1, second = -1;
    uint64_t id = 0;
    uint64_t blocked = 0;
    float blocked_score = -1, runner = -1;
    const char* veto = "none";
    const bool actor_mode = policy_.actor_slots && policy_.evidence_policy;
    float nearest = -1, next_nearest = -1;
    uint64_t nearest_id = 0;
    for (const auto& [candidate, identity] : identities_) {
        if (candidate <= calibration_.size()) continue;
        if (!identity.size || (candidate > policy_.actor_slots && policy_.ttl.count() && now - identity.seen >= policy_.ttl &&
                               !o.active.count(candidate))) continue;
        float peak = -1;
        const auto score = Score(identity, query, o.track, actor_mode ? &peak : nullptr);
        const char* cause = o.excluded.count(candidate) ? "coframe" :
            candidate == o.rejected ? "correction" :
            o.incompatible.count(candidate) ? "spatial" :
            o.reserved.count(candidate) ? "reserved" : nullptr;
        // Rank one peak per identity, including forbidden competitors. Two
        // similar poses from one person must not compete against each other.
        if (peak > nearest) {
            next_nearest = nearest;
            nearest = peak;
            nearest_id = cause ? 0 : candidate;
        } else next_nearest = std::max(next_nearest, peak);
        if (cause) {
            if (score > blocked_score) {
                runner = blocked_score;
                blocked = candidate;
                blocked_score = score;
                veto = cause;
            } else runner = std::max(runner, score);
            continue;
        }
        if (score > best) {
            second = best;
            best = score;
            id = candidate;
        } else {
            second = std::max(second, score);
        }
    }
    const float lead = best - second;
    const bool guarded = id && identities_.at(id).guarded;
    const float threshold = std::max(o.appearance_floor, single || guarded ?
        std::max(policy_.similarity, policy_.single_match_similarity) : policy_.similarity);
    const float margin = single || guarded ? std::max(policy_.margin, .04f) : policy_.margin;
    const bool clear_match = id && !(guarded && single) &&
        best + kScoreEpsilon >= threshold && lead + kScoreEpsilon >= margin;
    const bool repeated = nearest >= kRepeatedViewFloor;
    if (repeated && !single && nearest_id && !clear_match &&
        nearest >= std::max(policy_.similarity, o.appearance_floor) &&
        nearest - next_nearest >= std::max(policy_.margin, .04f))
        return {nearest_id, IdentityStatus::Matched, nearest, nearest - next_nearest, "repeated_view"};
    if (clear_match && (!repeated || nearest_id == id))
        return {id, IdentityStatus::Matched, best, lead, "clear_match"};
    const bool enough = o.samples.size() >= policy_.pending_samples || o.final ||
        (policy_.evidence_policy && o.samples.size() >= 2 && o.budget_spent);
    const bool clear_new = enough && std::max(best, blocked_score) + kScoreEpsilon < policy_.NewPersonCeiling();
    // Blame an exclusion only if removing all vetoes would yield a unique valid match.
    const bool protected_id = blocked && identities_.at(blocked).guarded;
    const bool decisive = blocked && !(protected_id && single) &&
        blocked_score + kScoreEpsilon >= std::max(o.appearance_floor, single || protected_id ?
            std::max(policy_.similarity, policy_.single_match_similarity) : policy_.similarity) &&
        blocked_score + kScoreEpsilon >= std::max(best, runner) +
            (single || protected_id ? std::max(policy_.margin, .04f) : policy_.margin);
    const auto result = [&](uint64_t person, IdentityStatus status, const char* reason) {
        return IdentityDecision{person, status, best, lead, reason, id, blocked, blocked_score, veto};
    };
    // At settlement, an ambiguous match can still have reliable track evidence
    // of its own. Independently seeded IDs start with a stronger reuse gate.
    const bool independent = policy_.evidence_policy && (o.final || o.settle) &&
        o.observed_for >= policy_.independent_min_observed &&
        (o.samples.size() >= 2 || (o.final && trusted_single && o.history_count == 1 && clear_new));
    // Age is necessary but not sufficient in the actor gallery. A timeout
    // or track closure cannot turn a competing identity into a new person.
    // One credible view can rule out novelty even if averaging across
    // different views leaves too little evidence to identify the worker.
    const bool create = actor_mode ?
        !o.rejected && !o.reviewing_revocation && clear_new && !single && !repeated &&
            nearest < policy_.NewPersonCeiling() &&
            o.observed_for >= policy_.independent_min_observed :
        (clear_new && !single) || independent || (o.corroborated_views && !single);
    if (create) {
        if (std::none_of(o.samples.begin(), o.samples.end(), [&](const auto& s) { return Eligible(s, o.displaced); }))
            return result(0, IdentityStatus::Uncertain, "weak_enrollment");
        const bool room = !policy_.capacity || identities_.size() < policy_.capacity ||
            std::any_of(identities_.begin(), identities_.end(),
                        [&](const auto& item) {
                            return item.first > policy_.actor_slots && !o.active.count(item.first);
                        });
        if (!room) return result(0, IdentityStatus::Uncertain, "gallery_full");
        const auto cause = std::string_view(veto);
        return result(next_id_, IdentityStatus::New, o.corroborated_views ? "ground_seed" :
                      single ? "single_at_close" : clear_new ? "no_reliable_candidate" :
                      decisive && cause == "coframe" ? "new_after_camera_conflict" :
                      decisive && cause == "spatial" ? "new_after_spatial_conflict" :
                      decisive && cause == "reserved" ? "new_after_reservation" :
                      decisive ? "new_after_correction" :
                      best + kScoreEpsilon < threshold ? "new_below_match_floor" : "new_after_ambiguous_match");
    }
    const char* reason = decisive ? (std::string_view(veto) == "coframe" ? "same_camera_conflict" : veto) :
        repeated ? "repeated_view_conflict" :
        best >= threshold ? "small_candidate_margin" :
        best >= policy_.NewPersonCeiling() ? "ambiguous_similarity" : "insufficient_evidence";
    return result(0, enough || o.budget_spent ? IdentityStatus::Uncertain : IdentityStatus::Pending, reason);
}

bool BodyIdentityManager::Bind(const IdentityObservation& o, const IdentityDecision& decision, Time now) {
    if (!decision.id) return false;
    if (decision.status == IdentityStatus::New) {
        if (decision.id != next_id_ || std::none_of(o.samples.begin(), o.samples.end(),
            [&](const auto& sample) { return Eligible(sample, o.displaced); })) return false;
        if (policy_.capacity && identities_.size() >= policy_.capacity) {
            auto oldest = identities_.end();
            for (auto it = identities_.begin(); it != identities_.end(); ++it) {
                if (it->first <= policy_.actor_slots || o.active.count(it->first)) continue;
                if (oldest == identities_.end() || it->second.seen < oldest->second.seen) oldest = it;
            }
            if (oldest == identities_.end()) return false;
            template_count_ -= oldest->second.size;
            identities_.erase(oldest);
            ++evicted_count_;
        }
        auto& identity = identities_[next_id_++];
        identity.seen = now;
        identity.guarded = policy_.evidence_policy &&
            (o.samples.size() == 1 || std::string_view(decision.reason) != "no_reliable_candidate");
        for (const auto& sample : o.samples)
            if (Eligible(sample, o.displaced)) Insert(identity, o.track, sample);
        return true;
    }
    const auto found = identities_.find(decision.id);
    // Fragment continuation can reach Bind without a full Decide search.
    if (found == identities_.end() || (decision.id <= policy_.actor_slots && !found->second.size) ||
        (decision.id > policy_.actor_slots && policy_.ttl.count() > 0 &&
        now - found->second.seen >= policy_.ttl && !o.active.count(decision.id))) return false;
    // A confirmed binding is a use, even if learning rejects its templates.
    found->second.seen = now;
    if (found->second.guarded && o.samples.size() >= 2 && decision.score >= policy_.similarity)
        found->second.guarded = false;
    return true;
}

void BodyIdentityManager::Insert(Identity& identity, const std::string& track, const BodyTemplate& sample) {
    if (policy_.camera_pairs) return InsertPair(identity, track, sample);
    const auto own = identity.sources.find(track);
    const bool source_full = own != identity.sources.end() && own->second.size() >= policy_.max_per_track;
    auto worst = identity.sources.end();
    auto duplicate = identity.sources.end();
    size_t duplicate_index = 0;
    size_t worst_index = 0;
    float closest = -1;
    double closest_quality = -1;
    for (auto it = identity.sources.begin(); it != identity.sources.end(); ++it) {
        for (size_t i = 0; i < it->second.size(); ++i) {
            const auto& entry = it->second[i];
            const float score = Cosine(entry.feature, sample.feature);
            if (score > closest || (score == closest && entry.quality > closest_quality)) {
                closest = score;
                closest_quality = entry.quality;
                duplicate = it;
                duplicate_index = i;
            }
            if ((!source_full || it == own) &&
                (worst == identity.sources.end() || entry.quality < worst->second[worst_index].quality)) {
                worst = it;
                worst_index = i;
            }
        }
    }
    if (closest >= policy_.duplicate_similarity && closest_quality >= sample.quality) return;
    // A clearer repeat upgrades this view, never evicts the opposite view.
    // Keep the actual source key so a correction can revoke its contribution.
    const bool upgrade = policy_.actor_slots && policy_.evidence_policy &&
        duplicate != identity.sources.end() && closest >= policy_.duplicate_similarity;
    if (upgrade) {
        if (source_full && duplicate != own) return;
        worst = duplicate;
        worst_index = duplicate_index;
    }
    if (upgrade || source_full || identity.size >= policy_.max_per_identity) {
        if (worst == identity.sources.end() || worst->second[worst_index].quality >= sample.quality) return;
        worst->second.erase(worst->second.begin() + worst_index);
        if (worst->second.empty()) identity.sources.erase(worst);
    } else {
        ++identity.size;
        ++template_count_;
    }
    identity.sources[track].push_back(sample);
}

void BodyIdentityManager::InsertPair(Identity& identity, const std::string& track, const BodyTemplate& sample) {
    // A source is camera/session/track. Keep its full key so a revoked track
    // cannot remove a view contributed by another track on the same camera.
    const auto camera = [](std::string_view source) { return source.substr(0, source.find('/')); };
    struct View {
        decltype(identity.sources.begin()) source;
        size_t index;
        const BodyTemplate* body;
    };
    std::array<View, 3> views{};
    size_t count = 0;
    for (auto it = identity.sources.begin(); it != identity.sources.end(); ++it) {
        if (camera(it->first) != camera(track)) continue;
        for (size_t i = 0; i < it->second.size(); ++i)
            views[count++] = {it, i, &it->second[i]};
    }
    const size_t room = policy_.max_per_identity - (identity.size - count);
    if (!room) return;
    views[count] = {identity.sources.end(), 0, &sample};
    size_t best = 0;
    for (size_t i = 1; i <= count; ++i)
        if (views[i].body->quality > views[best].body->quality) best = i;

    // Prefer a different appearance among already admitted, quality-checked
    // views. A camera observing a single pose need not fill both positions.
    size_t other = views.size();
    float closest_allowed = policy_.duplicate_similarity;
    const auto& best_track = best == count ? track : views[best].source->first;
    for (size_t i = 0; room >= 2 && i <= count; ++i) {
        if (i == best) continue;
        if (policy_.max_per_track == 1 && (i == count ? track : views[i].source->first) == best_track) continue;
        const float score = Cosine(views[best].body->feature, views[i].body->feature);
        if (score < closest_allowed || (score == closest_allowed && other < views.size() &&
            views[i].body->quality > views[other].body->quality)) {
            closest_allowed = score;
            other = i;
        }
    }
    if (best != count && other != count) return;
    // Erase higher indices first in case both old views have the same source.
    for (size_t i = count; i > 0; --i) {
        if (i - 1 == best || i - 1 == other) continue;
        auto& old = views[i - 1];
        auto& samples = old.source->second;
        samples.erase(samples.begin() + old.index);
        if (samples.empty()) identity.sources.erase(old.source);
        --identity.size;
        --template_count_;
    }
    identity.sources[track].push_back(sample);
    ++identity.size;
    ++template_count_;
}

void BodyIdentityManager::Learn(uint64_t id, const std::string& track, const BodyTemplate& sample, Time now) {
    // Calibrated slots receive live templates only from face-confirmed BindActor.
    if (id && id <= calibration_.size()) return;
    auto it = identities_.find(id);
    if (it == identities_.end()) return;
    it->second.seen = now;
    if (Eligible(sample) &&
        Score(it->second, sample.feature, {}) + kScoreEpsilon >= policy_.LearnFloor())
        Insert(it->second, track, sample);
}

void BodyIdentityManager::Revoke(uint64_t id, const std::string& track) {
    const auto it = identities_.find(id);
    if (it == identities_.end()) return;
    const auto source = it->second.sources.find(track);
    if (source == it->second.sources.end()) return;
    it->second.size -= source->second.size();
    template_count_ -= source->second.size();
    it->second.sources.erase(source);
    // Expire checks the active bindings across all cameras before reclaiming
    // the last, now empty, source. There is no template left to match.
}

}  // namespace aibox::reid
