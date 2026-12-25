#include "aibox/reid/BodyIdentityManager.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <string_view>

using namespace aibox::reid;
using namespace std::chrono_literals;

namespace {

BodyTemplate Sample(float angle, double quality = .9) {
    BodyTemplate sample;
    sample.quality = quality;
    sample.feature[0] = std::cos(angle);
    sample.feature[1] = std::sin(angle);
    return sample;
}

IdentityObservation Observation(float angle) {
    IdentityObservation o;
    o.track = "cam-003/s/a";
    o.samples = {Sample(angle), Sample(angle)};
    o.final = true;
    return o;
}

void ActorLifetime() {
    BodyIdentityManager::Time now{};
    BodyIdentityPolicy policy;
    policy.actor_slots = 3;
    policy.ttl = 2s;
    policy.capacity = 4;
    policy.learn_min_quality = .6;
    BodyIdentityManager g(policy);
    const auto person = Observation(0);
    g.BindActor(1, "cam-001/s/a", {}, now);
    g.BindActor(2, "cam-001/s/b", {Sample(0, .5)}, now);
    g.BindActor(0, "cam-001/s/c", {Sample(0)}, now);
    g.BindActor(4, "cam-001/s/d", {Sample(0)}, now);
    assert(g.Size() == 3 && g.TemplateCount() == 0);
    assert(!g.Bind(person, {1, IdentityStatus::Matched}, now));
    assert(g.Decide(person, now).id == 4);
    g.BindActor(1, "cam-001/s/a", person.samples, now);
    now += 3s;
    auto match = g.Decide(person, now);
    assert(match.id == 1 && match.status == IdentityStatus::Matched);
    assert(g.Bind(person, match, now));
    auto blocked = person;
    blocked.excluded.insert(1);
    assert(g.Decide(blocked, now).id != 1);
    auto worker = Observation(1.57f);
    const auto d = g.Decide(worker, now);
    assert(d.id == 4 && g.Bind(worker, d, now));
    auto second = Observation(3.14f);
    second.active.insert(4);
    assert(!g.Decide(second, now).id);
    second.active.clear();
    const auto replacement = g.Decide(second, now);
    assert(replacement.id == 5 && g.Bind(second, replacement, now));
    assert(!g.Contains(4) && g.EvictedCount() == 1);
    g.Expire(now + 3s, {});
    assert(g.Size() == 3 && g.ExpiredCount() == 1 && g.TemplateCount() == 1);
    assert(g.Decide(person, now + 3s).id == 1);
    g.Revoke(1, "cam-001/s/a");
    g.Expire(now + 6s, {});
    assert(g.Contains(1) && g.TemplateCount() == 0 && g.Decide(person, now + 6s).id == 6);
}

void EnrollmentEvidence() {
    BodyIdentityPolicy p;
    p.actor_slots = 3;
    p.evidence_policy = true;
    p.pending_samples = 2;
    BodyIdentityManager g(p);
    auto worker = Observation(0);
    worker.observed_for = 1499ms;
    worker.settle = true;
    worker.corroborated_views = true;
    assert(!g.Decide(worker, {}).id);
    worker.observed_for = 1500ms;
    auto one = worker;
    one.samples.resize(1);
    one.history_count = 1;
    assert(!g.Decide(one, {}).id);
    worker.corroborated_views = false;
    worker.final = false;
    worker.reviewing_revocation = true;
    assert(!g.Decide(worker, {}).id);
    worker.reviewing_revocation = false;
    const auto first = g.Decide(worker, {});
    assert(first.id == 4 && g.Bind(worker, first, {}));
    worker.track = "cam-003/next/other";
    worker.final = true;
    worker.reviewing_revocation = true;
    assert(g.Decide(worker, {}).id == 4);
    worker.reviewing_revocation = false;
    worker.excluded.insert(4);
    assert(!g.Decide(worker, {}).id);
    worker.excluded.clear();
    worker.reserved.insert(4);
    assert(!g.Decide(worker, {}).id);
    worker.reserved.clear();
    worker.rejected = 4;
    assert(!g.Decide(worker, {}).id);
    worker.rejected = 0;
    worker.incompatible.insert(4);
    assert(!g.Decide(worker, {}).id);
    worker.incompatible.clear();
    g.BindActor(1, "cam-004/s/x", {Sample(.08f)}, {});
    assert(!g.Decide(worker, {}).id); // high scores for both people
    worker.samples = {Sample(1.57f), Sample(1.57f)};
    assert(g.Decide(worker, {}).id == 5);
}

void RepeatedView() {
    BodyIdentityPolicy p;
    p.evidence_policy = true;
    p.pending_samples = 2;
    auto first = Observation(.35f);
    first.samples = {Sample(0), Sample(.70f)};
    first.observed_for = 3s;
    auto next = Observation(-.32f);
    next.track = "cam-003/replay/other";
    next.observed_for = 3s;
    // Top-2 mean = (.949 + .523) / 2. Dilute it further with a third
    // distinct but consistent body template before replaying the first pose.
    const auto seed = [&](BodyIdentityManager& g) {
        auto d = g.Decide(first, {});
        assert(d.status == IdentityStatus::New && g.Bind(first, d, {}));
        g.Learn(d.id, first.track, Sample(1.05f), {});
        assert(g.TemplateCount() == 3);
    };
    BodyIdentityManager old(p);
    seed(old);
    assert(old.Decide(next, {}).status == IdentityStatus::New);
    p.actor_slots = 3;
    BodyIdentityManager g(p);
    seed(g);
    auto uncertain = Observation(-.6f);
    uncertain.observed_for = 5s;
    uncertain.track = "cam-003/replay/uncertain";
    // Peak .825, mean below the creation floor. No duplicate enrollment.
    assert(!g.Decide(uncertain, {}).id);
    auto borderline = Observation(-.81f);
    borderline.observed_for = 5s;
    borderline.track = uncertain.track;
    // A .689 peak is inside the uncertainty band even if the mean is low.
    assert(!g.Decide(borderline, {}).id);
    for (int i = 1; i <= 5; ++i) {
        auto d = g.Decide(next, i * 20min + BodyIdentityManager::Time{});
        assert(d.id == 4 && std::string_view(d.reason) == "repeated_view");
        assert(g.Bind(next, d, {}) && g.Size() == 4);
    }
    next.excluded.insert(4);
    assert(!g.Decide(next, {}).id);
    next.excluded.clear();
    next.appearance_floor = .98f;
    assert(!g.Decide(next, {}).id);
    next.appearance_floor = 0;
    g.BindActor(1, "cam-002/s/x", {Sample(.02f), Sample(1.5f)}, {});
    assert(!g.Decide(next, {}).id); // near-tie on a second person's peak
}

void Calibration() {
    BodyIdentityPolicy p;
    p.actor_slots = 3;
    p.evidence_policy = true;
    p.enrollment_detection = .80;
    BodyIdentityManager g(p);
    const auto file = std::filesystem::temp_directory_path() /
        ("actor-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        std::ofstream out(file);
        for (int slot = 0; slot < 3; ++slot) {
            for (int i = 0; i < 512; ++i) out << (slot == i ? 2 : 0) << ' ';
            out << "-1.2\n";
        }
    }
    assert(g.LoadActorCalibration(file.string()));
    std::filesystem::remove(file);
    assert(!g.LoadActorCalibration(file.string()));
    g.BindActor(1, "registered", {Sample(0)}, {});
    auto o = Observation(0);
    assert(g.Decide(o, {}).id == 1);
    assert(g.ActorSwitch(2, o.samples) && !g.ActorSwitch(1, o.samples));
    assert(!g.ActorSwitch(2, {Sample(0)}));
    assert(!g.ActorSwitch(2, {Sample(0), Sample(1.57f)}));
    assert(!g.ActorSwitch(4, o.samples));
    g.BindActor(1, "side", {Sample(1.5f)}, {});
    g.BindActor(1, "rear", {Sample(2.f)}, {});
    assert(g.Score(1, Sample(.42f).feature) < p.LearnFloor());
    assert(g.Consistent(1, Sample(.42f).feature));
    assert(!g.Consistent(1, Sample(1.57f).feature));
    g.Revoke(1, "side");
    g.Revoke(1, "rear");
    o.reserved.insert(1);
    assert(!g.Decide(o, {}).id);
    o = Observation(3.14f);
    o.observed_for = 3s;
    assert(!g.Decide(o, {}).id);
    auto walking = o;
    walking.displaced = true;
    for (auto& item : walking.samples) item.detection = .72;
    assert(g.Decide(walking, {}).id == 4);
    for (auto& item : walking.samples) item.quality = .5;
    assert(!g.Decide(walking, {}).id);
    o.samples.front().detection = .91;
    assert(g.Decide(o, {}).id == 4 && g.Bind(o, g.Decide(o, {}), {}));
    assert(g.TemplateCount() == 2);
    o.track = "repeat";
    o.samples.front().detection = .6;
    assert(!g.Decide(o, {}).id);
    o.displaced = true;
    assert(g.Decide(o, {}).id == 4);
}

void WorkerViews() {
    BodyIdentityPolicy p;
    p.actor_slots = 3;
    p.evidence_policy = true;
    p.max_per_identity = 2;
    p.pending_samples = 2;
    BodyIdentityManager g(p);
    auto o = Observation(0);
    o.observed_for = 2s;
    o.samples = {Sample(0, .8), Sample(.65f, .7)};
    const auto d = g.Decide(o, {});
    assert(d.id == 4 && g.Bind(o, d, {}));
    auto dark = Observation(3.14f);
    dark.track = o.track;
    dark.observed_for = 30s;
    dark.rejected = d.id;
    for (int i = 0; i < 5; ++i)
        assert(!g.Decide(dark, BodyIdentityManager::Time{} + i * 1s).id);
    assert(g.Size() == 4 && g.TemplateCount() == 2);
    g.Learn(4, "new", Sample(.01f, .95), {});
    g.Learn(4, "worse", Sample(.02f, .9), {});
    g.Expire(BodyIdentityManager::Time{} + 24h, {});
    assert(g.TemplateCount() == 2 && !g.ExpiredCount());
    g.Revoke(4, "new");
    assert(g.TemplateCount() == 1 && g.Score(4, Sample(.65f).feature) > .999f);
}

void CameraPairs() {
    BodyIdentityPolicy policy;
    policy.actor_slots = 3;
    policy.camera_pairs = true;
    policy.top_k = 1;
    policy.max_per_identity = 4;
    BodyIdentityManager g(policy);
    const std::string a = "cam-001/s/a", b = "cam-001/s2/b", c = "cam-002/s/c";
    const auto front = Sample(0, 1), back = Sample(.75f), side = Sample(.35f);
    g.BindActor(2, a, {front, side, Sample(.01f)}, {});
    assert(g.TemplateCount() == 2);
    g.Learn(2, b, back, {});
    assert(g.TemplateCount() == 2 && g.Score(2, back.feature) > .999f);
    assert(g.Score(2, side.feature) < .99f);
    g.Learn(2, c, front, {});
    g.Learn(2, c, back, {});
    assert(g.TemplateCount() == 4);
    g.Learn(2, "cam-003/s/d", front, {});
    assert(g.TemplateCount() == 4);
    g.Revoke(2, c);
    g.Revoke(2, b);
    assert(g.TemplateCount() == 1 && g.Score(2, front.feature) > .999f);
    g.BindActor(2, b, {front}, {});
    assert(g.TemplateCount() == 1);
    g.Revoke(2, a);
    assert(g.TemplateCount() == 0);
    g.BindActor(2, c, {Sample(0), Sample(.3f), Sample(.15f, 1)}, {});
    assert(g.TemplateCount() == 1);
    g.Revoke(2, c);
    assert(g.TemplateCount() == 0);
    policy.max_per_track = 1;
    BodyIdentityManager limited(policy);
    limited.BindActor(3, a, {side, front, back}, {});
    assert(limited.TemplateCount() == 1 && limited.Score(3, front.feature) > .999f);
    limited.BindActor(3, b, {back}, {});
    assert(limited.TemplateCount() == 2);
}

}  // namespace

int main() {
    ActorLifetime();
    EnrollmentEvidence();
    RepeatedView();
    CameraPairs();
    WorkerViews();
    Calibration();
    BodyIdentityManager legacy({});
    auto o = Observation(0);
    const auto d = legacy.Decide(o, {});
    assert(d.id == 1 && legacy.Bind(o, d, {}));
    legacy.Learn(1, o.track, Sample(.3f), {});
    legacy.Learn(1, o.track, Sample(.6f), {});
    assert(legacy.TemplateCount() == 3);
    std::cout << "actor lifetime, camera pairs, legacy passed\n";
}
