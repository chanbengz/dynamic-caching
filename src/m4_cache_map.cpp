#include "metal_context.hpp"
#include "stats.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

// 64 MiB buffer = 16,777,216 uint32_t words
constexpr size_t kBufferBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kBufferWords = kBufferBytes / sizeof(uint32_t);

// Build a single random cycle of `num_nodes` lines separated by `stride_bytes`,
// starting at `base_word`. Node i lives at `base_word + i * (stride_bytes / 4)`.
// The value at `node + 2` is always 0 (for single-access mode 2).
void buildRandomCycle(uint32_t* arr, uint32_t base_word, uint32_t num_nodes,
                      uint32_t stride_bytes, uint32_t seed = 42) {
    const uint32_t stride_words = stride_bytes / sizeof(uint32_t);
    std::vector<uint32_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0u);
    if (num_nodes > 1) {
        std::mt19937 rng(seed);
        // Keep node 0 at perm[0] so cycle starts at base_word
        std::shuffle(perm.begin() + 1, perm.end(), rng);
    }
    for (uint32_t i = 0; i < num_nodes; ++i) {
        const uint32_t cur = base_word + perm[i] * stride_words;
        const uint32_t nxt = base_word + perm[(i + 1) % num_nodes] * stride_words;
        arr[cur] = nxt;
        arr[cur + 2] = 0u;
    }
}

void printDeviceInfo(MTL::Device* dev) {
    std::printf("=== Apple GPU Device Info ===\n");
    std::printf("Name: %s\n", dev->name()->utf8String());
    std::printf("maxThreadgroupMemoryLength: %lu bytes (%lu KB)\n",
                static_cast<unsigned long>(dev->maxThreadgroupMemoryLength()),
                static_cast<unsigned long>(dev->maxThreadgroupMemoryLength() / 1024));
    std::printf("maxBufferLength: %llu MB\n",
                static_cast<unsigned long long>(dev->maxBufferLength() / (1024ull * 1024ull)));
    std::printf("recommendedMaxWorkingSetSize: %llu MB\n",
                static_cast<unsigned long long>(dev->recommendedMaxWorkingSetSize() / (1024ull * 1024ull)));
    std::printf("hasUnifiedMemory: %s\n", dev->hasUnifiedMemory() ? "yes" : "no");
    std::printf("supportsFamily(Apple7/M1): %s\n", dev->supportsFamily(MTL::GPUFamilyApple7) ? "yes" : "no");
    std::printf("supportsFamily(Apple8/M2): %s\n", dev->supportsFamily(MTL::GPUFamilyApple8) ? "yes" : "no");
    std::printf("supportsFamily(Apple9/M3+): %s\n", dev->supportsFamily(MTL::GPUFamilyApple9) ? "yes" : "no");

    NS::Array* counterSets = dev->counterSets();
    std::printf("MTLCounterSets count: %lu\n",
                counterSets ? static_cast<unsigned long>(counterSets->count()) : 0ul);
    if (counterSets) {
        for (NS::UInteger i = 0; i < counterSets->count(); ++i) {
            auto* cs = static_cast<MTL::CounterSet*>(counterSets->object(i));
            std::printf("  CounterSet[%lu]: %s\n", static_cast<unsigned long>(i),
                        cs->name()->utf8String());
        }
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    uint32_t warps = 31;
    uint32_t stride_bytes = 128; // Test 64 vs 128
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--warps" && i + 1 < argc) {
            warps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (std::string(argv[i]) == "--stride" && i + 1 < argc) {
            stride_bytes = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        }
    }

    agx::MetalContext metal;
    if (!metal.initialize("build/m4_cache_map.metallib")) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }

    printDeviceInfo(metal.device());

    MTL::ComputePipelineState* pipe = metal.createPipeline("probe_cache_hierarchy");
    if (!pipe) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }
    std::printf("Pipeline maxTotalThreadsPerThreadgroup: %lu, threadExecutionWidth: %lu, staticTGMem: %lu\n\n",
                static_cast<unsigned long>(pipe->maxTotalThreadsPerThreadgroup()),
                static_cast<unsigned long>(pipe->threadExecutionWidth()),
                static_cast<unsigned long>(pipe->staticThreadgroupMemoryLength()));

    MTL::Buffer* array = metal.createBuffer(kBufferBytes, true);
    MTL::Buffer* result = metal.createBuffer(2048 * sizeof(uint32_t), true);
    MTL::Buffer* params = metal.createBuffer(8 * sizeof(uint32_t), true);
    if (!array || !result || !params) {
        std::fprintf(stderr, "%s\n", metal.error().c_str());
        return 1;
    }

    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* res = static_cast<uint32_t*>(result->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    const uint32_t base_word = 64;

    // 1. Empty window baseline
    par[0] = 0; par[1] = base_word; par[2] = 128; par[3] = 0;
    par[4] = 0; par[5] = 0; par[6] = warps;
    metal.dispatchTimerKernel(pipe, array, result, params);
    {
        std::vector<uint32_t> s(res + 4, res + 128);
        auto st = agx::summarizeLatencies(s);
        std::printf("[Mode 0: Empty window (0 loads)] min=%u p50=%u p95=%u max=%u mean=%.2f\n\n",
                    st.minimum, st.median, st.p95, st.maximum, st.mean);
    }

    // 2. Pointer-chase chain latency sweep (Mode 3): working set from 1 KB to 32 MB
    // Measures EXACT per-load latency across the entire cache hierarchy!
    std::printf("=== Mode 3: Pointer-Chase Latency Sweep (stride=%u B, warps=%u) ===\n",
                stride_bytes, warps);
    std::printf("ws_kb,nodes,chain_len,min_ticks,p50_ticks,p95_ticks,ticks_per_load,wall_ns_per_load\n");

    const std::vector<size_t> ws_kb_list = {
        1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32,
        40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256,
        384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
        12288, 16384, 24576, 32768
    };

    for (size_t ws_kb : ws_kb_list) {
        const size_t ws_bytes = ws_kb * 1024ull;
        const uint32_t nodes = static_cast<uint32_t>(ws_bytes / stride_bytes);
        if (nodes < 2 || base_word + static_cast<size_t>(nodes) * (stride_bytes / 4) >= kBufferWords) {
            continue;
        }
        buildRandomCycle(arr, base_word, nodes, stride_bytes);
        const uint32_t chain_len = (ws_kb <= 512) ? 256 : (ws_kb <= 4096 ? 128 : 64);
        const uint32_t samples = 64;

        par[0] = 3;
        par[1] = base_word;
        par[2] = samples;
        par[3] = nodes;
        par[4] = stride_bytes / 4;
        par[5] = chain_len;
        par[6] = warps;

        const auto t0 = std::chrono::steady_clock::now();
        if (!metal.dispatchTimerKernel(pipe, array, result, params)) {
            std::fprintf(stderr, "Dispatch failed at %zu KB: %s\n", ws_kb, metal.error().c_str());
            break;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double wall_ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        std::vector<uint32_t> s(res + 4, res + samples); // skip first 4 warmup samples
        auto st = agx::summarizeLatencies(s);
        // Subtract empty window baseline (~27 ticks) for ticks/load estimate
        const double ticks_per_load = static_cast<double>(st.median) / chain_len;
        // Total pointer-chase loads in kernel ~ 2*nodes + samples*chain_len
        const double total_loads = 2.0 * nodes + static_cast<double>(samples) * chain_len;
        std::printf("%zu,%u,%u,%u,%u,%u,%.3f,%.2f\n",
                    ws_kb, nodes, chain_len, st.minimum, st.median, st.p95,
                    ticks_per_load, wall_ns / total_loads);
    }

    // 3. Single-access Prime+Probe with randomized pointer-chase eviction (Mode 2)
    std::printf("\n=== Mode 2: Single-Access Timed Load after Random-Cycle Eviction (stride=%u B) ===\n",
                stride_bytes);
    std::printf("ws_kb,nodes,min,p50,p95,max,mean\n");
    const std::vector<size_t> single_ws_kb = {
        0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 16384
    };
    for (size_t ws_kb : single_ws_kb) {
        const uint32_t nodes = (ws_kb == 0) ? 1u : static_cast<uint32_t>((ws_kb * 1024ull) / stride_bytes);
        buildRandomCycle(arr, base_word, nodes, stride_bytes);
        const uint32_t samples = (ws_kb <= 2048) ? 64 : 16;

        par[0] = 2;
        par[1] = base_word;
        par[2] = samples;
        par[3] = nodes;
        par[4] = stride_bytes / 4;
        par[5] = 0;
        par[6] = warps;

        if (!metal.dispatchTimerKernel(pipe, array, result, params)) {
            std::fprintf(stderr, "Dispatch failed at %zu KB: %s\n", ws_kb, metal.error().c_str());
            break;
        }
        std::vector<uint32_t> s(res + 2, res + samples);
        auto st = agx::summarizeLatencies(s);
        std::printf("%zu,%u,%u,%u,%u,%u,%.2f\n",
                    ws_kb, nodes, st.minimum, st.median, st.p95, st.maximum, st.mean);
    }

    array->release();
    result->release();
    params->release();
    pipe->release();
    return 0;
}
