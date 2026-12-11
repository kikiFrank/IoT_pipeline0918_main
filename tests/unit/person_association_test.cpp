#include "PersonAssociation.hpp"

#include <cstdlib>
#include <iostream>

using aibox::reid::PersonAssociation;

int main() {
    PersonAssociation association;
    uint64_t frame = 0;
    int64_t now = 1'000'000;
    const auto step = [&](const std::string& camera, uint64_t epoch, uint32_t track, unsigned feature) {
        now += 200'000;
        std::vector<aibox::reid::Person> people{{track, 0, 0, 64, 128}};
        association.Observe(camera, epoch, now, people);
        aibox::adaface::Result result{};
        result.request.frame_id = ++frame;
        result.request.face_index = track;
        result.request.sample_mono_us = now;
        result.embedding[feature] = 1.0f;
        association.Accept(camera, epoch, result, now);
        association.Observe(camera, epoch, now, people);
        return people.front().global_id;
    };
    const auto check = [](bool ok, const char* label) {
        if (!ok) { std::cerr << label << '\n'; std::exit(1); }
    };
    check(step("A", 1, 7, 0) == 0, "unknown before agreement");
    check(step("A", 1, 7, 0) == 0, "requires three samples");
    const auto first = step("A", 1, 7, 0);
    check(first != 0, "create an identity");
    check(step("B", 2, 23, 0) == 0, "cross-camera vote 1");
    check(step("B", 2, 23, 0) == 0, "cross-camera vote 2");
    check(step("B", 2, 23, 0) == first, "reuse identity across cameras");
    for (int sample = 0; sample < 4; ++sample) {
        std::vector<aibox::reid::Person> active{{23, 0, 0, 64, 128}, {29, 0, 0, 64, 128}};
        association.Observe("B", 2, now, active);
        check(step("B", 2, 29, 0) == 0, "active same-camera track keeps its identity");
    }
    association.Forget("B", 2);
    check(step("B", 3, 23, 1) == 0, "camera epoch reset invalidates local binding");
    aibox::adaface::Result stale{};
    stale.embedding[0] = 1.0f;
    stale.request.face_index = 23;
    stale.request.frame_id = 1000;
    stale.request.sample_mono_us = now;
    association.Accept("B", 2, stale, now);
    check(step("B", 3, 23, 1) == 0, "late old-session result ignored");
    const auto second = step("B", 3, 23, 1);
    check(second && second != first, "different person gets a different identity");

    std::vector<aibox::reid::Person> pending{{41, 0, 0, 64, 128}, {42, 0, 0, 64, 128}};
    const auto next = [&](int64_t time) {
        const auto person = association.Observe("C", 4, time, pending);
        return person ? person->local_id : 0;
    };
    check(next(now) == 41 && next(now + 200'000) == 41,
          "a rate-limited candidate does not count as sampled");
    association.MarkSample("C", 4, 41, now + 200'000);
    check(next(now + 400'000) == 42, "rotate only after an admitted sample");
    return 0;
}
