#pragma once

#include "aibox/reid/BodyIdentityManager.hpp"

#include <optional>

namespace aibox::reid {

// Original sensor pixels, Brown-Conrady distortion, inverse plane transform in metres.
struct GroundCamera {
    double fx, fy, cx, cy;
    std::array<double, 5> distortion;
    std::array<double, 9> plane;
};

struct GroundPoint {
    uint64_t time_ms;
    double x, y;
};

using GroundPath = std::deque<GroundPoint>;
std::map<std::string, GroundCamera> ParseGroundCameras(const char* config);
std::optional<GroundPoint> ProjectFoot(const GroundCamera& model, uint64_t time_ms,
                                       double u, double v);

struct GroundPolicy {
    unsigned sync_ms = 160;
    double radius_m = .65;
    float min_cosine = .50f;
    float seed_cosine = .70f;
};

// Two time-separated path matches are required to revise a lone new assignment.
struct GroundReview {
    uint64_t candidate = 0, since = 0;
    bool Confirm(uint64_t id, uint64_t now);
};

// Paths are short snapshots. Only the identity thread compares paths and embeddings.
struct GroundPeer {
    uint64_t id;
    std::string source;
    GroundPath path;
    BodyFeature feature;
};

struct GroundMatch {
    uint64_t id = 0;
    float cosine = -1;
    double distance_m = 0;
    std::string source;
    std::set<uint64_t> incompatible;
};

// Reject a stalled decoder and its catch-up burst. Compare deltas only,
// since RTSP presentation clocks can start at different offsets.
bool GroundTimeGap(uint64_t last_ms, uint64_t now_ms, uint64_t last_pts_ms,
                   uint64_t pts_ms, unsigned sync_ms);

GroundMatch AssociateGround(const GroundPolicy& policy, const GroundPath& query,
                            const BodyFeature& feature, const std::vector<GroundPeer>& peers,
                            const std::vector<GroundPath>& neighbours);

}  // namespace aibox::reid
