#include "aibox/reid/BodyIdentityManager.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace aibox::reid;
using namespace std::chrono_literals;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "BodyIdentityManager: %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}
BodyFeature Angle(double degrees) {
    BodyFeature e{};
    const double r = degrees * std::acos(-1.) / 180.;
    e[0] = std::cos(r);
    e[1] = std::sin(r);
    return e;
}
}  // namespace

int main() {
    const auto withScore = [](float value) {
        BodyFeature f{};
        f[0] = value;
        f[1] = std::sqrt(1.f - value * value);
        return f;
    };
    BodySamples invalid;
    Check(!invalid.Add({{}, 1., 1}, .8f), "zero vector");
    for (float v : {NAN, INFINITY}) {
        BodyFeature bad = Angle(0);
        bad[9] = v;
        Check(!invalid.Add({bad, 1., 2}, .8f), "non-finite vector");
    }
    BodySamples recovered;
    Check(recovered.Add({Angle(90), .4, 0}, .8f) &&
          !recovered.Add({Angle(0), .85, 1}, .8f) && recovered.Support() == 1 &&
          recovered.Add({Angle(12), .9, 2}, .8f) && recovered.Support() == 2 &&
          Cosine(recovered.Query(), Angle(6)) > .99999f, "recover after first outlier");
    Check(!recovered.Add({Angle(90), 1., 3}, .8f) && !recovered.Add({Angle(90), 1., 4}, .8f) &&
          Cosine(recovered.Query(), Angle(6)) > .99999f, "do not replace a confirmed pair");
    BodySamples pool;
    for (unsigned i = 0; i < 4; ++i) {
        constexpr double quality[]{.70, .95, .80, .90};
        Check(pool.Add({Angle(12*i), quality[i], i+1}, .80f), "consistent observation");
    }
    Check(pool.Templates().size() == 3 && Cosine(pool.Query(), Angle(24)) > .99999f, "quality Top-3");
    Check(!pool.Add({Angle(36), .99, 4}, .8f), "duplicate frame");
    Check(pool.Add({Angle(13), .21, 5}, .8f) && pool.Templates().size() == 3 &&
          Cosine(pool.Query(), Angle(24)) > .99999f, "near duplicate does not replace better sample");
    Check(!pool.Add({Angle(180), 1., 6}, .8f), "inconsistent sample");
    BodyIdentityPolicy policy{};
    policy.capacity = 1;
    BodyIdentityManager gallery(policy);
    const auto now = BodyIdentityManager::Time{} + 1s;
    IdentityObservation a{}, b{}, different{};
    a.track = "A105";
    a.samples.Add({Angle(0), .9, 1}, .8f);
    Check(!gallery.Decide(a, now).id, "single frame must remain pending");
    a.samples.Add({Angle(0), .9, 2}, .8f);
    const auto first = gallery.Decide(a, now);
    Check(first.created && gallery.Size() == 0, "proposal defers write");
    gallery.Commit(a, first, now);
    b.track = "B28";
    b.samples = a.samples;
    b.active.insert(first.id);
    Check(gallery.Decide(b, now).id == first.id, "cross-camera association");
    b.excluded.insert(first.id);
    Check(!gallery.Decide(b, now).id, "same-camera conflict");
    different.track = "B29";
    different.samples.Add({Angle(90), .9, 1}, .8f);
    different.samples.Add({Angle(90), .9, 2}, .8f);
    different.active = b.active;
    Check(!gallery.Decide(different, now).id, "full gallery preserves active identity");
    gallery.Expire(now + 119s, {});
    Check(gallery.Size() == 1, "TTL not elapsed");
    gallery.Expire(now + 120s, {});
    Check(gallery.Size() == 0 && gallery.Decide(different, now + 120s).created, "idle TTL");

    // Seed source tracks directly to isolate score and margin decisions.
    const auto decide = [&](float first, float second = -1.f, bool two_sources = false) {
        BodyIdentityManager m({});
        auto seed = [&](int id, const char* track, float score, bool created) {
            IdentityObservation source;
            source.track = track;
            source.samples.Add({withScore(score), .9, 1}, .8f);
            if (two_sources && id == 1 && created) {
                auto f = withScore(.88f);
                f[2] = f[1];
                f[1] = 0.f;
                Check(source.samples.Add({f, .8, 2}, .8f), "second template");
            }
            m.Commit(source, {static_cast<uint64_t>(id), created}, now);
        };
        seed(1, "left", first, true);
        if (two_sources) seed(1, "right", .78f, false);
        if (second >= 0) seed(2, "another", second, true);
        return m.Decide(a, now);
    };
    Check(decide(.69f).created && !decide(.70f).id && !decide(.79f).id &&
          decide(.80f).id == 1, "new, pending, match boundaries");
    Check(decide(.86f, .80f).id == 1 && !decide(.859f, .80f).id, "margin boundary");
    auto tied = decide(.92f, .82f, true);
    Check(!tied.id && std::abs(tied.score-.84f) < 1e-5 &&
          decide(.92f, .77f, true).id == 1, "mean per track, then mean per identity");
    BodyIdentityManager full({});
    IdentityObservation probe = different;
    probe.active.clear();
    for (uint64_t id = 1; id <= 256; ++id) {
        full.Commit(a, {id, true}, now);
        probe.active.insert(id);
    }
    Check(full.Size() == 256 && !full.Decide(probe, now).id, "all active at capacity");
    probe.active.erase(13);
    auto replacement = full.Decide(probe, now);
    Check(replacement.created && replacement.id == 257, "single inactive eviction");
    full.Commit(probe, replacement, now);
    Check(full.Size() == 256, "capacity bounded after eviction");
}
