#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace agx {

struct LatencySummary {
    uint32_t minimum = 0;
    uint32_t median = 0;
    uint32_t p95 = 0;
    uint32_t maximum = 0;
    double mean = 0.0;
    double zero_fraction = 0.0;
};

inline LatencySummary summarizeLatencies(std::vector<uint32_t> values) {
    LatencySummary summary;
    if (values.empty()) {
        return summary;
    }

    uint64_t total = 0;
    size_t zero_count = 0;
    for (uint32_t value : values) {
        total += value;
        zero_count += value == 0 ? 1 : 0;
    }

    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    const size_t p95_index = static_cast<size_t>(0.95 * (values.size() - 1));
    summary.minimum = values.front();
    summary.median = values[middle];
    summary.p95 = values[p95_index];
    summary.maximum = values.back();
    summary.mean = static_cast<double>(total) / values.size();
    summary.zero_fraction = static_cast<double>(zero_count) / values.size();
    return summary;
}

} // namespace agx
