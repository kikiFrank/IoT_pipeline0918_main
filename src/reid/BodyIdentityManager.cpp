#include "aibox/reid/BodyIdentityManager.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aibox::reid {
namespace {

constexpr size_t kSamples = 3;
constexpr size_t kSources = 4;
constexpr float kDuplicate = .985f;
constexpr float kScoreEpsilon = 1e-6f;

float TopMean(std::vector<float>& scores) {
    if (scores.empty()) return -1.f;
    const auto count = std::min(kSamples, scores.size());
    std::partial_sort(scores.begin(), scores.begin()+count, scores.end(), std::greater<float>{});
    return std::accumulate(scores.begin(), scores.begin()+count, 0.f) / count;
}

}  // namespace

bool Normalize(BodyFeature& feature) {
    double squares = 0;
    for (const auto value : feature) squares += double(value) * value;
    const double norm = std::sqrt(squares);
    if (!std::isfinite(norm) || norm < 1e-8) return false;
    for (auto& value : feature) value = static_cast<float>(value / norm);
    return true;
}

float Cosine(const BodyFeature& left, const BodyFeature& right) {
    return std::clamp(std::inner_product(left.begin(), left.end(), right.begin(), 0.f), -1.f, 1.f);
}

bool BodySamples::Add(BodyTemplate sample, float similarity) {
    if ((support_ && sample.frame <= last_frame_) || !std::isfinite(sample.quality) ||
        !Normalize(sample.feature)) return false;
    last_frame_ = sample.frame;
    // The first view can be a transient occlusion. Until two observations
    // agree, allow a second pair to displace that single unconfirmed view.
    if (support_ == 1 && Cosine(templates_.front().feature, sample.feature) < similarity) {
        if (alternate_.empty() || Cosine(alternate_.front().feature, sample.feature) < similarity) {
            alternate_.assign(1, std::move(sample));
            return false;
        }
        templates_.swap(alternate_);
    }
    alternate_.clear();
    auto duplicate = templates_.end();
    for (auto it = templates_.begin(); it != templates_.end(); ++it) {
        const auto score = Cosine(it->feature, sample.feature);
        if (score < similarity) return false;
        if (score >= kDuplicate) duplicate = it;
    }
    if (support_ < std::numeric_limits<unsigned>::max()) ++support_;
    if (duplicate != templates_.end()) {
        if (sample.quality > duplicate->quality) *duplicate = std::move(sample);
    } else if (templates_.size() < kSamples) {
        templates_.push_back(std::move(sample));
    } else {
        auto worst = std::min_element(templates_.begin(), templates_.end(),
            [](const auto& a, const auto& b) { return a.quality < b.quality; });
        if (sample.quality > worst->quality) *worst = std::move(sample);
    }
    return true;
}

BodyFeature BodySamples::Query() const {
    BodyFeature result{};
    for (const auto& sample : templates_)
        std::transform(result.begin(), result.end(), sample.feature.begin(), result.begin(), std::plus<float>{});
    Normalize(result);
    return result;
}

void BodyIdentityManager::Expire(Time now, const std::set<uint64_t>& active) {
    for (auto it = identities_.begin(); it != identities_.end();) {
        if (active.count(it->first)) {
            it->second.seen = now;
            ++it;
        } else if (now - it->second.seen >= policy_.ttl) {
            it = identities_.erase(it);
        } else {
            ++it;
        }
    }
}

IdentityDecision BodyIdentityManager::Decide(const IdentityObservation& o, Time now) {
    Expire(now, o.active);
    if (o.samples.Support() < 2) return {};
    if (o.assigned && identities_.count(o.assigned)) return {o.assigned, false};
    const auto query = o.samples.Query();
    float best = -1, second = -1;
    uint64_t id = 0;
    bool conflict = false;
    for (const auto& [candidate, identity] : identities_) {
        std::vector<float> by_track;
        for (const auto& [track, source] : identity.sources) {
            if (track == o.track) continue;
            std::vector<float> scores;
            for (const auto& entry : source.templates) scores.push_back(Cosine(query, entry.feature));
            if (!scores.empty()) by_track.push_back(TopMean(scores));
        }
        if (by_track.empty()) continue;
        const float score = TopMean(by_track);
        if (o.excluded.count(candidate)) {
            conflict |= score >= policy_.new_person_ceiling;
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
    if (id && best >= policy_.similarity && best - second + kScoreEpsilon >= policy_.margin)
        return {id, false, best, best - second};
    if (!conflict && best < policy_.new_person_ceiling) {
        const bool room = identities_.size() < policy_.capacity ||
            std::any_of(identities_.begin(), identities_.end(),
                        [&](const auto& item) { return !o.active.count(item.first); });
        if (room) return {next_id_, true, best, best - second};
    }
    return {0, false, best, best - second};
}

void BodyIdentityManager::Commit(const IdentityObservation& o, IdentityDecision decision, Time now) {
    if (!decision.id) return;
    if (decision.created) {
        if (identities_.size() >= policy_.capacity) {
            auto oldest = identities_.end();
            for (auto it = identities_.begin(); it != identities_.end(); ++it) {
                if (o.active.count(it->first)) continue;
                if (oldest == identities_.end() || it->second.seen < oldest->second.seen) oldest = it;
            }
            if (oldest == identities_.end()) return;
            identities_.erase(oldest);
        }
        ++next_id_;
    }
    auto& identity = identities_[decision.id];
    if (!identity.sources.count(o.track) && identity.sources.size() >= kSources) {
        const auto oldest = std::min_element(identity.sources.begin(), identity.sources.end(),
            [](const auto& a, const auto& b) { return a.second.seen < b.second.seen; });
        identity.sources.erase(oldest);
    }
    identity.sources[o.track] = {o.samples.Templates(), now};
    identity.seen = now;
}

}  // namespace aibox::reid
