// Reproduce the two-walker OSNet replay with the production identity manager.
#include "aibox/reid/BodyIdentityManager.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

using namespace aibox::reid;

struct Views {
    std::vector<BodyTemplate> front, back;
};

using Dataset = std::map<std::string, Views>;

std::string Key(int camera, char walker) {
    return std::to_string(camera) + "/session/" + walker;
}

Dataset Read(const char* path) {
    std::ifstream rows(path);
    if (!rows) throw std::runtime_error("cannot open features.tsv");
    Dataset data;
    size_t count = 0;
    for (std::string line; std::getline(rows, line);) {
        std::istringstream stream(line);
        std::string name;
        if (!(stream >> name)) continue;
        name.erase(0, name.find_last_of("/\\") + 1);
        if (name.size() < 10 || name[2] != '_' || name[6] != '_' || name[8] != '_')
            throw std::runtime_error("expected CC_SSS_P_V.raw");
        BodyTemplate item;
        for (auto& value : item.feature)
            if (!(stream >> value)) throw std::runtime_error("incomplete vector");
        if (!Normalize(item.feature)) throw std::runtime_error("invalid vector");
        item.frame = std::stoul(name.substr(3, 3));
        item.quality = .9;
        auto& row = data[Key(std::stoi(name.substr(0, 2)), name[7])];
        if (name[9] == 'F') row.front.push_back(item);
        else if (name[9] == 'B') row.back.push_back(item);
        else if (name[9] != 'S') throw std::runtime_error("unknown view");
        ++count;
    }
    if (count != 65) throw std::runtime_error("expected 65 samples");
    for (auto& row : data) {
        for (auto* seq : {&row.second.front, &row.second.back})
            std::sort(seq->begin(), seq->end(), [](auto& a, auto& b) { return a.frame < b.frame; });
    }
    return data;
}

void Replay(const Dataset& data, std::string mode, size_t history) {
    BodyIdentityPolicy policy;
    policy.evidence_policy = true;
    policy.pending_samples = 2;
    policy.margin = .02f;
    policy.uncertain_margin = .04f;
    policy.learn_similarity = .66f;
    policy.camera_pairs = mode == "dynamic_pair";
    const BodyIdentityManager::Time now{};
    size_t total = 0, correct = 0, wrong = 0, stored = 0;
    std::string missed;
    for (int source : {4, 6, 8, 9}) {
        BodyIdentityManager g(policy);
        for (uint64_t id : {1, 2}) {
            IdentityObservation o;
            o.track = Key(source, id == 1 ? 'b' : 'w');
            const auto& v = data.at(o.track);
            o.samples = {v.front.at(0), mode == "manual_pair" ? v.back.at(0) : v.front.at(1)};
            if (!g.Bind(o, {id, IdentityStatus::New, 0, 0, "no_reliable_candidate"}, now))
                throw std::runtime_error("seed failed");
            if (mode == "manual_pair") continue;
            for (size_t i = 2; i < v.front.size(); ++i) g.Learn(id, o.track, v.front[i], now);
            for (const auto& sample : v.back) g.Learn(id, o.track, sample, now);
        }
        stored += g.TemplateCount();
        for (int target : {4, 6, 7, 8, 9}) {
            if (source == target) continue;
            for (uint64_t id : {1, 2}) {
                BodySamples recent;
                IdentityObservation query;
                const char who = id == 1 ? 'b' : 'w';
                query.track = Key(target, who);
                for (const auto& sample : data.at(query.track).back) {
                    if (!recent.Add(sample, history, policy.duplicate_similarity))
                        throw std::runtime_error("invalid sample order");
                    ++query.history_count;
                }
                query.budget_spent = true;
                query.samples = recent.Evidence(2, .75f);
                const auto result = g.Decide(query, now);
                ++total;
                if (result.status == IdentityStatus::Matched) {
                    if (result.id == id) ++correct;
                    else ++wrong;
                } else {
                    if (!missed.empty()) missed += " ";
                    missed += std::to_string(source) + ">" + std::to_string(target) + who;
                }
            }
        }
    }
    std::cout << mode << ',' << history << ',' << stored << ',' << total << ',' << correct << ','
              << wrong << ',' << total - correct - wrong << ',' << missed << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: replay features.tsv");
    const auto data = Read(argv[1]);
    std::cout << "mode,history,stored,queries,correct,wrong,unresolved,missed\n";
    for (auto mode : {"multi", "manual_pair", "dynamic_pair"})
        for (size_t history : {32, 3, 2, 1}) Replay(data, mode, history);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
