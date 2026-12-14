// Pipe six OSNet observations (3+3) per case. No files or gallery persist.
#include "aibox/reid/BodyIdentityManager.hpp"
#include <chrono>
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    using namespace aibox::reid;
    std::array<BodyFeature, 6> samples;
    const auto start = BodyIdentityManager::Time{};
    while (std::cin.read(reinterpret_cast<char*>(samples.data()), sizeof(samples))) {
        BodyIdentityManager gallery({});
        auto observe = [&](const std::string& name, unsigned i) {
            IdentityObservation o;
            o.track = name;
            o.samples.Add({samples[i], .8, 1}, .8f);
            o.samples.Add({samples[i+1], .8, 2}, .8f);
            o.samples.Add({samples[i+2], .8, 3}, .8f);
            return o;
        };
        auto a = observe("source", 0);
        auto b = observe("second", 3);
        const auto first = gallery.Decide(a, start);
        gallery.Commit(a, first, start);
        const auto second = gallery.Decide(b, start + std::chrono::seconds(15));
        if (!first.id) std::cout << "no_source\n";
        else if (!second.id) std::cout << "pending\n";
        else std::cout << (second.id == first.id ? "reuse\n" : "new\n");
    }
    return std::cin.eof() && !std::cin.gcount() ? 0 : 1;
}
