#include "aibox/reid/GroundAssociation.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace aibox::reid {

bool GroundReview::Confirm(uint64_t id, uint64_t now) {
    if (!id || candidate != id || now <= since || now - since > 1600) {
        candidate = id;
        since = now;
        return false;
    }
    return now - since >= 650;
}

std::map<std::string, GroundCamera> ParseGroundCameras(const char* config) {
    std::map<std::string, GroundCamera> result;
    std::istringstream input(config ? config : "");
    std::string camera;
    while (input >> camera) {
        GroundCamera model{};
        input >> model.fx >> model.fy >> model.cx >> model.cy;
        for (auto& value : model.distortion) input >> value;
        for (auto& value : model.plane) input >> value;
        if (!input || model.fx <= 0 || model.fy <= 0 || !result.emplace(camera, model).second)
            return {};
    }
    return result;
}

std::optional<GroundPoint> ProjectFoot(const GroundCamera& m, uint64_t time_ms, double u, double v) {
    const auto [k1, k2, p1, p2, k3] = m.distortion;
    const double a = (u - m.cx) / m.fx, b = (v - m.cy) / m.fy;
    double x = a, y = b;
    // Same fixed-point inverse as undistortPoints with the original five coefficients.
    for (int i = 0; i < 5; ++i) {
        const auto r = x*x + y*y;
        const auto radial = 1 + r * (k1 + r * (k2 + r * k3));
        if (radial <= 0) return {};
        const auto dx = 2*p1*x*y + p2*(r + 2*x*x);
        const auto dy = 2*p2*x*y + p1*(r + 2*y*y);
        x = (a - dx) / radial;
        y = (b - dy) / radial;
    }
    const auto& h = m.plane;
    const auto z = h[6]*x + h[7]*y + h[8];
    if (!(z > 1e-8)) return {};
    const auto gx = (h[0]*x + h[1]*y + h[2]) / z;
    const auto gy = (h[3]*x + h[4]*y + h[5]) / z;
    if (!time_ms || !std::isfinite(gx) || !std::isfinite(gy)) return {};
    return GroundPoint{time_ms, gx, gy};
}

namespace {
uint64_t Delta(uint64_t a, uint64_t b) { return a > b ? a - b : b - a; }

struct Alignment {
    double distance, motion_error;
    unsigned count;
};

std::optional<Alignment> Compare(const GroundPath& a, const GroundPath& b, unsigned sync_ms) {
    if (a.empty() || b.empty() || Delta(a.back().time_ms, b.back().time_ms) > sync_ms * 2)
        return {};
    // Pair distinct observations, newest first. A stalled stream cannot supply multiple votes.
    auto j = b.rbegin();
    double total = 0, first_x = 0, first_y = 0, motion_error = 0;
    uint64_t start = 0, span = 0;
    unsigned n = 0;
    for (auto i = a.rbegin(); i != a.rend() && j != b.rend(); ++i) {
        if (Delta(i->time_ms, a.back().time_ms) > 1200) break;
        while (std::next(j) != b.rend() &&
               Delta(std::next(j)->time_ms, i->time_ms) < Delta(j->time_ms, i->time_ms)) ++j;
        if (Delta(j->time_ms, i->time_ms) > sync_ms) continue;
        const double dx = i->x - j->x, dy = i->y - j->y;
        if (!n) {
            start = i->time_ms;
            first_x = dx;
            first_y = dy;
        }
        span = Delta(start, i->time_ms);
        total += std::hypot(dx, dy);
        motion_error = std::hypot(dx - first_x, dy - first_y);
        ++n;
        ++j;
    }
    if (n < 4 || span < 360 || Delta(start, a.back().time_ms) > 2 * sync_ms) return {};
    return Alignment{total / n, motion_error, n};
}
}  // namespace

bool GroundTimeGap(uint64_t last_ms, uint64_t now_ms, uint64_t last_pts_ms,
                   uint64_t pts_ms, unsigned sync_ms) {
    return now_ms < last_ms || now_ms - last_ms > 500 || pts_ms < last_pts_ms ||
           Delta(now_ms - last_ms, pts_ms - last_pts_ms) > 2 * sync_ms;
}

GroundMatch AssociateGround(const GroundPolicy& p, const GroundPath& query,
                            const BodyFeature& feature, const std::vector<GroundPeer>& peers,
                            const std::vector<GroundPath>& neighbours) {
    GroundMatch result;
    const GroundPeer* winner = nullptr;
    double best = 1e9, second = 1e9;
    for (const auto& peer : peers) {
        const auto path = Compare(query, peer.path, p.sync_ms);
        if (!path) continue;
        if (peer.id && path->distance > 1.65 * p.radius_m) result.incompatible.insert(peer.id);
        if (path->distance > p.radius_m || path->motion_error > p.radius_m) continue;
        const auto sim = Cosine(feature, peer.feature);
        // Neither side has an established identity to check. A short close pass
        // must not create a persistent shared ID from weak appearance alone.
        if (!peer.id && sim < p.seed_cosine) continue;
        if (sim < p.min_cosine || ((sim < .65f || !peer.id) &&
            (path->count < 5 || path->distance > .72*p.radius_m || path->motion_error > .8*p.radius_m)))
            continue;
        const double cost = path->distance + .65 * (1 - sim) + (peer.id ? 0 : .18);
        const bool same = winner && (peer.id ? peer.id == winner->id : peer.source == winner->source);
        if (cost < best) {
            if (!same) second = best;
            best = cost;
            winner = &peer;
            result.cosine = sim;
            result.distance_m = path->distance;
        } else if (!same) {
            second = std::min(second, cost);
        }
    }
    if (!winner || second - best < .20 || result.incompatible.count(winner->id)) return result;
    for (const auto& path : neighbours) {
        const auto other = Compare(path, winner->path, p.sync_ms);
        if (other && other->distance <= result.distance_m + .16) return result;
    }
    result.id = winner->id;
    result.source = winner->source;
    return result;
}

}  // namespace aibox::reid
