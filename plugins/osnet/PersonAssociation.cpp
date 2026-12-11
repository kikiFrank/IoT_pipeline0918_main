#include "PersonAssociation.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>

namespace aibox::reid {
namespace {
constexpr int64_t kTrackActiveUs = 600'000;
constexpr int64_t kTrackKeepUs = 5'000'000;
constexpr int64_t kRefreshUs = 3'000'000;
constexpr int64_t kSampleSpacingUs = 150'000;
constexpr std::size_t kTemplatesPerId = 4;
constexpr std::size_t kVoteWindow = 5;
constexpr std::size_t kAgreement = 3;

float Cosine(const Feature& a, const Feature& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}
}  // namespace

std::optional<Person> PersonAssociation::Observe(const std::string& camera_id, uint64_t epoch,
                                                  int64_t now, std::vector<Person>& people) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock) return {};
    auto& camera = cameras_[camera_id];
    if (camera.epoch != epoch) {
        camera = {};
        camera.epoch = epoch;
    }
    for (auto it = camera.tracks.begin(); it != camera.tracks.end();) {
        if (now - it->second.last_seen > kTrackKeepUs) it = camera.tracks.erase(it);
        else ++it;
    }
    Person* selected = nullptr;
    int64_t oldest = now;
    for (auto& person : people) {
        auto& track = camera.tracks[person.local_id];
        track.last_seen = now;
        if (const auto identity = identities_.find(track.global_id); identity != identities_.end()) {
            identity->second.last_seen = now;
            person.global_id = track.global_id;
        } else {
            track.global_id = 0;
        }
        const auto interval = track.global_id ? kRefreshUs : kSampleSpacingUs;
        if (person.sampleable && now - track.last_sample >= interval &&
            (!selected || track.last_sample < oldest)) {
            selected = &person;
            oldest = track.last_sample;
        }
    }
    return selected ? std::optional<Person>(*selected) : std::nullopt;
}

void PersonAssociation::MarkSample(const std::string& camera_id, uint64_t epoch,
                                   uint32_t track_id, int64_t now) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock) return;
    const auto camera = cameras_.find(camera_id);
    if (camera == cameras_.end() || camera->second.epoch != epoch) return;
    const auto track = camera->second.tracks.find(track_id);
    if (track != camera->second.tracks.end()) track->second.last_sample = now;
}

void PersonAssociation::Forget(const std::string& camera, uint64_t epoch) {
    std::lock_guard lock(mutex_);
    const auto it = cameras_.find(camera);
    if (it != cameras_.end() && it->second.epoch == epoch) cameras_.erase(it);
}

bool PersonAssociation::HeldByAnother(const Camera& camera, const Track& track,
                                       uint64_t id, int64_t now) const {
    return std::any_of(camera.tracks.begin(), camera.tracks.end(), [&](const auto& entry) {
        return &entry.second != &track && entry.second.global_id == id &&
               now - entry.second.last_seen <= kTrackActiveUs;
    });
}

void PersonAssociation::AddTemplate(Identity& identity, const std::string& camera,
                                     const Feature& feature, int64_t now) {
    auto prior = std::find_if(identity.templates.begin(), identity.templates.end(),
                             [&](const Template& sample) { return sample.camera == camera; });
    if (prior != identity.templates.end()) identity.templates.erase(prior);
    else if (identity.templates.size() >= kTemplatesPerId) identity.templates.pop_front();
    identity.templates.push_back({camera, feature});
    identity.last_seen = now;
}

void PersonAssociation::Accept(const std::string& camera_id, uint64_t epoch,
                                const adaface::Result& result, int64_t now) {
    std::lock_guard lock(mutex_);
    const auto camera = cameras_.find(camera_id);
    if (camera == cameras_.end() || camera->second.epoch != epoch) return;
    const auto row = camera->second.tracks.find(result.request.face_index);
    if (row == camera->second.tracks.end()) return;
    auto& track = row->second;
    if (now - track.last_seen > kTrackActiveUs ||
        now - result.request.sample_mono_us > kTrackKeepUs ||
        result.request.frame_id <= track.last_result_frame) return;
    track.last_result_frame = result.request.frame_id;

    uint64_t best_id = 0;
    float best = 0.0f;
    float second = 0.0f;
    for (auto it = identities_.begin(); it != identities_.end();) {
        if (now - it->second.last_seen > policy_.identity_ttl_us) {
            it = identities_.erase(it);
            continue;
        }
        float score = 0.0f;
        for (const auto& sample : it->second.templates)
            score = std::max(score, Cosine(sample.feature, result.embedding));
        if (score > best) {
            second = best;
            best = score;
            best_id = it->first;
        } else {
            second = std::max(second, score);
        }
        ++it;
    }
    const bool clear = best_id && best >= policy_.similarity && best - second >= policy_.margin;
    if (track.global_id) {
        if (clear && best_id == track.global_id)
            AddTemplate(identities_.at(best_id), camera_id, result.embedding, now);
        return;
    }

    const bool available = clear && !HeldByAnother(camera->second, track, best_id, now);
    track.votes.push_back(available ? best_id : 0);
    if (track.votes.size() > kVoteWindow) track.votes.pop_front();
    const char* decision = "match";
    const auto agreements = static_cast<std::size_t>(
        std::count(track.votes.begin(), track.votes.end(), best_id));
    if (available && agreements >= kAgreement) {
        track.global_id = best_id;
    } else if (best < policy_.new_person_ceiling) {
        auto& samples = track.new_person_samples;
        if (!std::all_of(samples.begin(), samples.end(), [&](const Feature& feature) {
                return Cosine(feature, result.embedding) >= policy_.similarity;
            })) samples.clear();
        samples.push_back(result.embedding);
        if (samples.size() >= kAgreement && identities_.size() < policy_.identity_limit) {
            track.global_id = next_id_++;
            identities_.emplace(track.global_id, Identity{now, {}});
            decision = "new";
        }
        if (samples.size() >= kAgreement) samples.erase(samples.begin());
    } else {
        track.new_person_samples.clear();
    }
    if (track.global_id) {
        AddTemplate(identities_.at(track.global_id), camera_id, result.embedding, now);
        track.votes.clear();
        track.new_person_samples.clear();
        std::fprintf(stderr, "[OSNET_ID] camera=%s frame=%llu local=%u global=%llu decision=%s similarity=%.4f margin=%.4f\n",
                     camera_id.c_str(), static_cast<unsigned long long>(result.request.frame_id),
                     result.request.face_index, static_cast<unsigned long long>(track.global_id),
                     decision, best, best - second);
    }
}

}  // namespace aibox::reid
