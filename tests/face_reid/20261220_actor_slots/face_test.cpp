#include "aibox/reid/ActorGallery.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

using namespace aibox::reid;

namespace {

void Check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::string Row(int slot, float x, float y, float z = 0) {
    std::ostringstream out;
    out << slot << '\t' << "HKT"[slot - 1] << '\t' << x << ' ' << y << ' ' << z;
    for (size_t i = 3; i < BodyFeature{}.size(); ++i) out << " 0";
    return out.str() + '\n';
}

void TestGallery() {
    ActorGallery gallery;
    const BodyFeature query{1, 0};
    const auto path = "actor-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tsv";
    const auto load = [&](const std::string& data) {
        std::ofstream(path) << data;
        const bool ok = gallery.Load(path);
        std::remove(path.c_str());
        return ok;
    };
    Check(!gallery.Load(path) && !gallery.Ready(), "missing file");
    const auto h = Row(1, .6, .8) + Row(1, -.8, .6) + Row(1, 1, 0) + Row(1, .8, .6);
    const auto k = Row(2, 0, 1) + Row(2, .6, .8) + Row(2, 0, .8, .6);
    const auto t = Row(3, 0, 0, 1) + Row(3, 0, .6, .8) + Row(3, 0, -.6, .8);
    const auto good = t + h + k;
    Check(load(good) && gallery.Ready(), "valid interleaved templates");
    const auto match = gallery.Match(query);
    Check(match.id == 1 && std::abs(match.score - .8f) < 1e-5 &&
          std::abs(match.margin - .6f) < 1e-5, "top three mean and inter-actor lead");
    Check(gallery.Match({0, 1}).id == 2 && gallery.Match({0, 0, 1}).id == 3, "K/T slots");
    Check(!gallery.Match({}).id && !gallery.Match({std::numeric_limits<float>::quiet_NaN()}).id,
          "invalid query");
    Check(load(good + Row(3, .6, .8)) && gallery.Match(query).margin > .59, "second place tie");
    Check(load(t + Row(1, 1, 0) + Row(1, 1, 0) + Row(1, 1, 0) +
               Row(2, 1, 0) + Row(2, 1, 0) + Row(2, 1, 0)) &&
               gallery.Match(query).margin == 0, "best tie has no lead");
    Check(!load(h + k) && !gallery.Ready() && !gallery.Match(query).id, "no stale gallery");
    Check(!load(h + k + Row(3, 0, 1)), "incomplete top three");
    Check(!load(good + Row(1, 2, 0)), "non-unit template");
    Check(!load(good + "1\tH\t0"), "truncated template");
    Check(!load(good.substr(0, good.size() - 1) + " 0"), "extra component");
    Check(!load("3\tH" + good.substr(3)), "slot label mismatch");
    Check(!load("0" + good.substr(1)), "invalid slot");
}

void TestOwner() {
    const FaceRect face{40, 15, 60, 45};
    const PersonRect center{1, {0, 0, 100, 200}};
    const PersonRect off{2, {30, 0, 130, 200}};
    Check(FaceOwner(face, {off, center}) == 1 && FaceOwner(face, {center, off}) == 1,
          "prefer centered head when both contain face");
    Check(FaceOwner(face, {center, {3, {4, 0, 104, 200}}}) == 0, "near tie");
    Check(FaceOwner(face, {{2, center.box}, center}) == 0, "exact tie");
    Check(FaceOwner({40, 125, 60, 155}, {center}) == 0, "lower body");
    Check(FaceOwner({-10, 10, 10, 30}, {center}) == 0, "insufficient containment");
    Check(FaceOwner({5, 5, 5, 9}, {center}) == 0 && !FaceOwner(face, {}), "invalid or absent box");
}

}  // namespace

int main() {
    TestGallery();
    TestOwner();
}
