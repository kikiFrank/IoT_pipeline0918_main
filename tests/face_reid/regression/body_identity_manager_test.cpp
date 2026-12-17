#include "aibox/reid/BodyIdentityManager.hpp"

#include <algorithm>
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

BodyFeature Feature(unsigned index, float first = .9f) {
    BodyFeature e{};
    e[0] = first;
    e.at(index + 1) = std::sqrt(1 - first * first);
    return e;
}

IdentityObservation Samples(const BodyFeature& value, std::string source, unsigned count = 3) {
    IdentityObservation result;
    result.track = std::move(source);
    for (unsigned i = 0; i < count; ++i) result.samples.push_back({value, .90, i});
    return result;
}
}  // namespace

int main() {
    const auto now = BodyIdentityManager::Time{} + 1s;
    BodySamples history;
    Check(!history.Add({{}, 1, 0}, 32), "zero vector rejected");
    Check(history.Add({Feature(1, 0), .85, 1}, 32), "first sample");
    Check(history.Add({Feature(0, 1), .8, 2}, 32), "new view retained independently");
    Check(history.Add({Feature(0, 1), .9, 3}, 32) &&
          history.Consensus(3, .8).size() == 2, "two consistent samples displace first outlier");
    Check(!history.Add({Feature(0, 1), .9, 3}, 32), "same frame rejected");
    for (unsigned i = 4; i <= 33; ++i) Check(history.Add({Feature(0, 1), .9, i}, 32), "append history");
    Check(history.History().size() == 32 && history.History().front().frame == 2, "32-frame ring");
    for (unsigned i = 34; i <= 36; ++i) history.Add({Feature(1, 0), .9, i}, 32);
    Check(history.Consensus(3, .8).size() == 3 && history.Consensus(3, .8).back().frame == 34,
          "recent epoch recovers after multiple old samples");
    history.Add({Feature(0, 1), .9, 37}, 32, .985f);
    Check(history.Consensus(2, .75).size() == 1 &&
          history.Evidence(2, .75).size() == 2, "a retained view can support the latest frame");
    history.DiscardBefore(34);
    Check(history.History().front().frame == 34, "discard templates predating a correction");

    const auto seed = [&](BodyIdentityManager& gallery, BodyFeature value, const char* source) {
        const auto o = Samples(value, source);
        const auto d = gallery.Decide(o, now);
        Check(d.status == IdentityStatus::New && gallery.Bind(o, d, now), "seed new ID");
        return d.id;
    };
    BodyIdentityManager m({});
    const auto id = seed(m, Feature(0, 1), "A1");
    auto o = Samples(Feature(1, .75f), "B1", 2);
    Check(m.Decide(o, now).id == id, "0.75 allows early cross-camera reuse");
    o.excluded.insert(id);
    Check(!m.Decide(o, now).id, "same camera conflict disallows reuse");
    o.excluded.clear();
    o.samples = Samples(Feature(1, .66f), "B1").samples;
    const auto uncertain = m.Decide(o, now);
    Check(uncertain.status == IdentityStatus::Uncertain && !uncertain.id && m.Size() == 1,
          "0.66 yields isolated provisional state");
    o.samples.resize(2);
    Check(m.Decide(o, now).status == IdentityStatus::Pending, "pending before sample budget");
    o.budget_spent = true;
    Check(m.Decide(o, now).status == IdentityStatus::Uncertain, "pending timeout exits into provisional state");
    o.samples = Samples(Feature(1, .4f), "B1", 2).samples;
    o.final = true;
    Check(m.Decide(o, now).status == IdentityStatus::New, "final decision with two consistent samples");
    BodyIdentityManager two({});
    auto a = Samples(Feature(1, .85f), "A");
    auto b = Samples(Feature(2, .82f), "B");
    Check(two.Bind(a, {1, IdentityStatus::New}, now) && two.Bind(b, {2, IdentityStatus::New}, now),
          "two synthetic candidates");
    Check(two.Decide(Samples(Feature(9, 1), "C"), now).status == IdentityStatus::Uncertain,
          "0.85 versus 0.82 remains uncertain");
    BodyIdentityManager twelve({});
    const auto main = seed(twelve, Feature(0, 1), "seed");
    for (unsigned i = 1; i <= 6; ++i) twelve.Learn(main, "seed", {Feature(i), .90, i}, now);
    Check(twelve.TemplateCount() == 5, "per-source quota");
    for (unsigned i = 7; i <= 18; ++i)
        twelve.Learn(main, std::to_string((i - 7) / 3), {Feature(i), .80, i}, now);
    Check(twelve.TemplateCount() == 17, "more than four source tracks");
    for (unsigned i = 19; i <= 21; ++i) twelve.Learn(main, "fifth", {Feature(i), .8, i}, now);
    Check(twelve.TemplateCount() == 20, "full identity quota");
    twelve.Learn(main, "duplicate", {Feature(20), .7, 22}, now);
    twelve.Learn(main, "low", {Feature(22), .1, 23}, now);
    twelve.Revoke(main, "duplicate");
    twelve.Revoke(main, "low");
    Check(twelve.TemplateCount() == 20, "duplicates and low quality rejected");
    twelve.Learn(main, "high", {Feature(23), .99, 24}, now);
    twelve.Revoke(main, "high");
    Check(twelve.TemplateCount() == 19, "quality eviction and exact source revocation");
    twelve.Learn(main, "far", {Feature(24, 0), .99, 25}, now);
    Check(twelve.TemplateCount() == 19, "learning rejects inconsistent embedding");
    m.Expire(now + 121s, {});
    Check(m.Size() == 1, "TTL zero preserves IDs");
    BodyIdentityManager unlimited({});
    for (unsigned i = 0; i < 300; ++i) {
        auto direct = Samples(Feature(i, 0), "A");
        Check(unlimited.Bind(direct, {i + 1, IdentityStatus::New}, now), "unlimited identity count");
    }
    Check(unlimited.Size() == 300 && unlimited.TemplateCount() == 300, "exceeds prior 256 limit");
    // Deterministic stress with 1,000 full galleries (20,000 vectors).
    BodyIdentityManager stress({});
    const auto started = std::chrono::steady_clock::now();
    for (unsigned id = 1; id <= 1000; ++id) {
        auto direct = Samples(Feature(0, 1), "seed");
        Check(stress.Bind(direct, {id, IdentityStatus::New}, now), "stress seed");
        for (unsigned i = 1; i < 20; ++i)
            stress.Learn(id, std::to_string(i / 4), {Feature(i), .91, i}, now);
    }
    Check(stress.TemplateCount() == 20000, "full-scale template population");
    const auto query = Samples(Feature(300, 0), "query");
    const auto began = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < 30; ++i)
        Check(stress.Decide(query, now).status == IdentityStatus::New, "full-gallery query");
    const auto ended = std::chrono::steady_clock::now();
    std::printf("population_ms=%.1f gallery_1000x20_mean_ms=%.2f\n",
                std::chrono::duration<double, std::milli>(began - started).count(),
                std::chrono::duration<double, std::milli>(ended - began).count() / 30.);
    BodyIdentityPolicy limited;
    limited.capacity = 1;
    limited.ttl = 120s;
    BodyIdentityManager capped(limited);
    auto active = seed(capped, Feature(0, 1), "A");
    o = Samples(Feature(9, 0), "B");
    o.active.insert(active);
    Check(capped.Decide(o, now).status == IdentityStatus::Uncertain, "capacity has no inactive entry");
    capped.Expire(now + 120s, {});
    Check(capped.Size() == 0 && capped.TemplateCount() == 0, "positive TTL expires cleanly");

    BodyIdentityPolicy relaxed;
    relaxed.evidence_policy = true;
    relaxed.pending_samples = 2;
    relaxed.margin = .02f;
    relaxed.uncertain_margin = .04f;
    BodyIdentityManager settlement(relaxed);
    auto seen = seed(settlement, Feature(0, 1), "camera-a");
    o = Samples(Feature(2, .8f), "camera-b", 1);
    Check(settlement.Decide(o, now).id == seen, "trusted single sample can reuse a confirmed identity");
    o.excluded.insert(seen);
    Check(!settlement.Decide(o, now).id, "single sample cannot override same-camera exclusion");
    o.samples.push_back(o.samples.front());
    o.samples.back().frame = 1;
    o.settle = true;
    Check(!settlement.Decide(o, now).id, "an ambiguous brief fragment does not seed an extra ID");
    o.observed_for = 2s;
    const auto independent = settlement.Decide(o, now);
    Check(independent.status == IdentityStatus::New && independent.id != seen &&
          settlement.Bind(o, independent, now), "consistent conflicting track gets an independent identity");
    o.excluded.clear();
    o.track = "camera-c";
    o.samples.resize(1);
    Check(!settlement.Decide(o, now).id, "guarded identity cannot propagate via one sample");
    o.samples.push_back(o.samples.front());
    o.samples.back().frame = 1;
    Check(settlement.Decide(o, now).id == independent.id, "independent track can corroborate a guarded identity");
}
