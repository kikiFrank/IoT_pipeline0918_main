#pragma once

#include "aibox/reid/BodyIdentityManager.hpp"

namespace aibox::reid {

struct ActorMatch {
    uint64_t id = 0;
    float score = -1, margin = 0;
};

// One registration file per embedding space. Never mix face and body features.
class ActorGallery {
public:
    bool Load(const std::string& path);
    bool Ready() const { return !slots_[0].empty(); }
    const auto& Slots() const { return slots_; }
    // Raw best actor and lead over the next actor. The caller decides acceptance.
    ActorMatch Match(const BodyFeature& feature) const;

private:
    std::array<std::vector<BodyFeature>, 3> slots_;
};

struct FaceRect {
    double x1, y1, x2, y2;
};

struct PersonRect {
    uint32_t id;
    FaceRect box;
};

// All boxes must be in the same frame coordinates. Zero means no unique owner.
uint32_t FaceOwner(FaceRect face, const std::vector<PersonRect>& people);

}  // namespace aibox::reid
