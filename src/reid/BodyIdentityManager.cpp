#include "aibox/reid/BodyIdentityManager.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string_view>

namespace aibox::reid {
namespace {

constexpr float kScoreEpsilon = 1e-6f;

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

float BodyIdentityManager::Score(const Identity& identity, const BodyFeature& query,
                                 const std::string& excluded) const {
    const size_t k = std::clamp<size_t>(policy_.top_k, 1, 20);
    TopScores tracks(k);
    for (const auto& [track, samples] : identity.sources) {
        if (track == excluded) continue;
        TopScores scores(k);
        for (const auto& entry : samples) scores.Add(Cosine(query, entry.feature));
        if (!scores.Empty()) tracks.Add(scores.Mean());
    }
    return tracks.Mean();
}

float BodyIdentityManager::Score(uint64_t id, const BodyFeature& query) const {
    const auto it = identities_.find(id);
    return it == identities_.end() ? -1.f : Score(it->second, query, {});
}

void BodyIdentityManager::Expire(Time now, const std::set<uint64_t>& active) {
    if (policy_.ttl.count() == 0) return;
    for (auto it = identities_.begin(); it != identities_.end();) {
        if (active.count(it->first)) {
            it->second.seen = now;
            ++it;
        } else if (now - it->second.seen >= policy_.ttl) {
            template_count_ -= it->second.size;
            it = identities_.erase(it);
        } else {
            ++it;
        }
    }
}

IdentityDecision BodyIdentityManager::Decide(const IdentityObservation& o, Time) const {
    const bool single = o.samples.size() == 1;
    const bool trusted_single = policy_.evidence_policy && single &&
        o.samples.front().quality >= std::max(policy_.single_min_quality, policy_.learn_min_quality);
    if (o.samples.size() < 2 && !trusted_single) {
        if ((o.final || o.budget_spent) && !o.samples.empty())
            return {0, IdentityStatus::Uncertain, -1, 0, "inconsistent_samples"};
        return {};
    }
    const auto query = Query(o.samples);
    float best = -1, second = -1;
    uint64_t id = 0;
    bool conflict = false;
    for (const auto& [candidate, identity] : identities_) {
        const auto score = Score(identity, query, o.track);
        if (o.excluded.count(candidate)) {
            conflict |= score + kScoreEpsilon >= policy_.NewPersonCeiling();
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
    const float threshold = single || guarded ? std::max(policy_.similarity, policy_.single_match_similarity)
                                               : policy_.similarity;
    const float margin = single || guarded ? std::max(policy_.margin, .04f) : policy_.margin;
    if (id && !(guarded && single) && best + kScoreEpsilon >= threshold && lead + kScoreEpsilon >= margin)
        return {id, IdentityStatus::Matched, best, lead, "clear_match"};
    const bool enough = o.samples.size() >= policy_.pending_samples || o.final ||
        (policy_.evidence_policy && o.samples.size() >= 2 && o.budget_spent);
    const bool clear_new = enough && !conflict && best + kScoreEpsilon < policy_.NewPersonCeiling();
    // At settlement, an ambiguous match can still have reliable track evidence
    // of its own. Independently seeded IDs start with a stronger reuse gate.
    const bool independent = policy_.evidence_policy && (o.final || o.settle) &&
        o.observed_for >= policy_.independent_min_observed &&
        (o.samples.size() >= 2 || (o.final && trusted_single && o.history_count == 1 && clear_new));
    if ((clear_new && !single) || independent) {
        const bool room = !policy_.capacity || identities_.size() < policy_.capacity ||
            std::any_of(identities_.begin(), identities_.end(),
                        [&](const auto& item) { return !o.active.count(item.first); });
        if (room) return {next_id_, IdentityStatus::New, best, lead, single ? "single_at_close" :
                         clear_new ? "no_reliable_candidate" : conflict ? "new_after_camera_conflict" :
                         "new_after_ambiguous_match"};
        return {0, IdentityStatus::Uncertain, best, lead, "gallery_full"};
    }
    const char* reason = conflict ? "same_camera_conflict" :
        best >= policy_.similarity ? "small_candidate_margin" :
        best >= policy_.NewPersonCeiling() ? "ambiguous_similarity" : "insufficient_evidence";
    return {0, enough || o.budget_spent ? IdentityStatus::Uncertain : IdentityStatus::Pending, best, lead, reason};
}

bool BodyIdentityManager::Bind(const IdentityObservation& o, const IdentityDecision& decision, Time now) {
    if (!decision.id) return false;
    if (decision.status == IdentityStatus::New) {
        if (decision.id != next_id_ || std::none_of(o.samples.begin(), o.samples.end(),
            [&](const auto& sample) { return sample.quality >= policy_.learn_min_quality; })) return false;
        if (policy_.capacity && identities_.size() >= policy_.capacity) {
            auto oldest = identities_.end();
            for (auto it = identities_.begin(); it != identities_.end(); ++it) {
                if (o.active.count(it->first)) continue;
                if (oldest == identities_.end() || it->second.seen < oldest->second.seen) oldest = it;
            }
            if (oldest == identities_.end()) return false;
            template_count_ -= oldest->second.size;
            identities_.erase(oldest);
        }
        auto& identity = identities_[next_id_++];
        identity.seen = now;
        identity.guarded = policy_.evidence_policy &&
            (o.samples.size() == 1 || std::string_view(decision.reason) != "no_reliable_candidate");
        for (const auto& sample : o.samples)
            if (sample.quality >= policy_.learn_min_quality) Insert(identity, o.track, sample);
        return true;
    }
    const auto found = identities_.find(decision.id);
    if (found == identities_.end()) return false;
    if (found->second.guarded && o.samples.size() >= 2) found->second.guarded = false;
    return true;
}

void BodyIdentityManager::Insert(Identity& identity, const std::string& track, const BodyTemplate& sample) {
    const auto own = identity.sources.find(track);
    const bool source_full = own != identity.sources.end() && own->second.size() >= policy_.max_per_track;
    auto worst = identity.sources.end();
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
            }
            if ((!source_full || it == own) &&
                (worst == identity.sources.end() || entry.quality < worst->second[worst_index].quality)) {
                worst = it;
                worst_index = i;
            }
        }
    }
    if (closest >= policy_.duplicate_similarity && closest_quality >= sample.quality) return;
    if (source_full || identity.size >= policy_.max_per_identity) {
        if (worst == identity.sources.end() || worst->second[worst_index].quality >= sample.quality) return;
        worst->second.erase(worst->second.begin() + worst_index);
        if (worst->second.empty()) identity.sources.erase(worst);
    } else {
        ++identity.size;
        ++template_count_;
    }
    identity.sources[track].push_back(sample);
}

void BodyIdentityManager::Learn(uint64_t id, const std::string& track, const BodyTemplate& sample, Time now) {
    auto it = identities_.find(id);
    if (it == identities_.end()) return;
    it->second.seen = now;
    if (sample.quality >= policy_.learn_min_quality &&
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
    // Another camera can still have a binding. Keep its ID until normal expiry,
    // but the empty entry cannot be used to recognize another track.
}

}  // namespace aibox::reid
