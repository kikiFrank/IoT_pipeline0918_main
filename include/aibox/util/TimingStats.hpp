#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace aibox {

class TimingStats {
public:
    void Add(uint64_t us) {
        ++count_;
        sum_ += us;
        max_ = std::max(max_, us);
        size_t index = 0;
        while (index + 1 < buckets_.size() && us >= (1ull << index)) ++index;
        ++buckets_[index];
    }

    void Report(const char* stage, const char* stream = "-") const {
        if (!count_) return;
        std::fprintf(stderr, "[AIBOX_TIMING] stage=%s stream=%s n=%llu mean_us=%llu p95_us=%llu "
                     "p99_us=%llu max_us=%llu\n", stage, stream,
                     static_cast<unsigned long long>(count_), static_cast<unsigned long long>(sum_ / count_),
                     static_cast<unsigned long long>(Percentile(95)),
                     static_cast<unsigned long long>(Percentile(99)), static_cast<unsigned long long>(max_));
    }

    uint64_t Count() const { return count_; }

private:
    uint64_t Percentile(unsigned p) const {
        uint64_t n = 0;
        for (size_t i = 0; i + 1 < buckets_.size(); ++i) {
            n += buckets_[i];
            if (n * 100 >= count_ * p) return std::min(max_, uint64_t{(1ull << i) - 1});
        }
        return max_;
    }

    std::array<uint64_t, 23> buckets_{};
    uint64_t count_ = 0, sum_ = 0, max_ = 0;
};

}  // namespace aibox
