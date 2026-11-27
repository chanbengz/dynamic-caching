#include "metal_context.hpp"
#include "stats.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr size_t kBufferBytes = 128ull * 1024ull * 1024ull; // 128 MiB
constexpr size_t kBufferWords = kBufferBytes / sizeof(uint32_t);

void buildRandomCycle(uint32_t* arr, uint32_t base_word, uint32_t num_nodes,
                      uint32_t stride_bytes, uint32_t seed = 1337) {
    const uint32_t stride_words = stride_bytes / sizeof(uint32_t);
    std::vector<uint32_t> perm(num_nodes);
    std::iota(perm.begin(), perm.end(), 0u);
    if (num_nodes > 1) {
        std::mt19937 rng(seed);
        std::shuffle(perm.begin() + 1, perm.end(), rng);
    }
    for (uint32_t i = 0; i < num_nodes; ++i) {
        const uint32_t cur = base_word + perm[i] * stride_words;
        const uint32_t nxt = base_word + perm[(i + 1) % num_nodes] * stride_words;
        arr[cur] = nxt;
    }
}

double runGpuTimed(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                   MTL::Buffer* array, MTL::Buffer* out, MTL::Buffer* params,
                   uint32_t tg_threads) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(array, 0, 0);
    enc->setBuffer(out, 0, 1);
    enc->setBuffer(params, 0, 2);
    enc->dispatchThreads(MTL::Size(tg_threads, 1, 1), MTL::Size(tg_threads, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    const double dt_s = cb->GPUEndTime() - cb->GPUStartTime();
    cb->release();
    return dt_s * 1e9; // nanoseconds
}

bool runTimedFlexible(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                      MTL::Buffer* array, MTL::Buffer* result, MTL::Buffer* params,
                      uint32_t tg_threads) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(array, 0, 0);
    enc->setBuffer(result, 0, 1);
    enc->setBuffer(params, 0, 2);
    enc->setThreadgroupMemoryLength(16, 0);
    enc->setThreadgroupMemoryLength(16, 1);
    enc->dispatchThreads(MTL::Size(tg_threads, 1, 1), MTL::Size(tg_threads, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    const bool ok = (cb->status() == MTL::CommandBufferStatusCompleted);
    cb->release();
    return ok;
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* queue = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_cache_fine.metallib", NS::ASCIIStringEncoding);
    MTL::Library* lib = dev->newLibrary(path, &err);
    path->release();
    if (!lib) {
        std::fprintf(stderr, "Failed to load metallib\n");
        return 1;
    }

    auto makePipe = [&](const char* name) {
        NS::String* n = NS::String::string(name, NS::ASCIIStringEncoding);
        MTL::Function* fn = lib->newFunction(n);
        n->release();
        MTL::ComputePipelineState* p = dev->newComputePipelineState(fn, &err);
        fn->release();
        return p;
    };

    MTL::ComputePipelineState* pipe1 = makePipe("chase_1thread");
    MTL::ComputePipelineState* pipeT = makePipe("chase_timed");

    MTL::Buffer* array = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out = dev->newBuffer(4096 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(8 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* res = static_cast<uint32_t*>(out->contents());
    auto* par = static_cast<uint32_t*>(params->contents());
    const uint32_t base_word = 64;

    // Warm up GPU clocks first
    buildRandomCycle(arr, base_word, 64, 128);
    par[0] = base_word; par[1] = 1000; par[2] = 200000;
    for (int i = 0; i < 5; ++i) runGpuTimed(queue, pipe1, array, out, params, 1);

    // Experiment A: 1-thread (0 TG mem, 1 warp!) fine sweep from 1 KB to 64 MiB at stride = 128 B
    std::printf("=== Exp A: 1-Thread GPU-Timestamp Pointer Chase (0 TG mem, 1 warp) ===\n");
    std::printf("stride_B,ws_kb,nodes,ns_per_load\n");

    // Helper: measure differential (meas = 2*N minus meas = N) to eliminate warmup & dispatch overhead!
    auto measure1Thread = [&](uint32_t stride_bytes, size_t ws_kb) -> double {
        const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / stride_bytes);
        if (nodes < 2 || base_word + static_cast<size_t>(nodes) * (stride_bytes / 4) >= kBufferWords) return -1.0;
        buildRandomCycle(arr, base_word, nodes, stride_bytes);
        const uint32_t warm = std::min<uint32_t>(nodes * 3u, 200000u);
        const uint32_t n1 = (ws_kb <= 512) ? 100000u : (ws_kb <= 4096 ? 40000u : 15000u);
        const uint32_t n2 = n1 * 2u;

        std::vector<double> vals;
        for (int t = 0; t < 3; ++t) {
            par[0] = base_word; par[1] = warm; par[2] = n1;
            const double t1 = runGpuTimed(queue, pipe1, array, out, params, 1);
            par[0] = base_word; par[1] = warm; par[2] = n2;
            const double t2 = runGpuTimed(queue, pipe1, array, out, params, 1);
            vals.push_back((t2 - t1) / static_cast<double>(n1));
        }
        std::sort(vals.begin(), vals.end());
        return vals[1];
    };

    // Fine sweep at stride = 128B across ALL tiers (L0?, L1, L2, SLC, DRAM)
    const std::vector<size_t> fine_ws = {
        1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 96, 128,
        144, 160, 176, 192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 320, 384, 512,
        768, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 6144,
        8192, 12288, 16384, 24576, 32768, 49152, 65536
    };
    for (size_t ws : fine_ws) {
        double ns = measure1Thread(128, ws);
        if (ns > 0) std::printf("128,%zu,%u,%.2f\n", ws, static_cast<uint32_t>((ws * 1024ull) / 128), ns);
    }

    // Experiment B: Line-size test at L1 cliff (~192-256 KB) and L2 cliff (~2-4 MB)
    std::printf("\n=== Exp B: Stride/Line-Size Probe around L1 cliff & L2 cliff (1-thread) ===\n");
    std::printf("region,stride_B,nodes,span_kb,ns_per_load\n");
    for (uint32_t stride : {32u, 64u, 128u, 256u, 512u}) {
        // Test node counts around 1536..4096 for L1
        for (uint32_t nodes : {512u, 1024u, 1408u, 1536u, 1664u, 1792u, 2048u, 3072u, 3584u, 4096u}) {
            const size_t span_kb = (static_cast<size_t>(nodes) * stride) / 1024ull;
            if (span_kb == 0 || base_word + static_cast<size_t>(nodes) * (stride / 4) >= kBufferWords) continue;
            buildRandomCycle(arr, base_word, nodes, stride);
            par[0] = base_word; par[1] = nodes * 3u; par[2] = 60000u;
            double t1 = runGpuTimed(queue, pipe1, array, out, params, 1);
            par[0] = base_word; par[1] = nodes * 3u; par[2] = 120000u;
            double t2 = runGpuTimed(queue, pipe1, array, out, params, 1);
            std::printf("L1,%u,%u,%zu,%.2f\n", stride, nodes, span_kb, (t2 - t1) / 60000.0);
        }
    }
    for (uint32_t stride : {32u, 64u, 128u, 256u, 512u}) {
        // Test node counts around 16K..64K for L2
        for (uint32_t nodes : {16384u, 24576u, 32768u, 40960u, 49152u, 65536u}) {
            const size_t span_kb = (static_cast<size_t>(nodes) * stride) / 1024ull;
            if (base_word + static_cast<size_t>(nodes) * (stride / 4) >= kBufferWords) continue;
            buildRandomCycle(arr, base_word, nodes, stride);
            par[0] = base_word; par[1] = nodes * 2u; par[2] = 20000u;
            double t1 = runGpuTimed(queue, pipe1, array, out, params, 1);
            par[0] = base_word; par[1] = nodes * 2u; par[2] = 40000u;
            double t2 = runGpuTimed(queue, pipe1, array, out, params, 1);
            std::printf("L2,%u,%u,%zu,%.2f\n", stride, nodes, span_kb, (t2 - t1) / 20000.0);
        }
    }

    // Experiment C: Does L1 cliff move with threadgroup warp count (2, 8, 16, 32 warps)?
    std::printf("\n=== Exp C: L1 Cliff vs Threadgroup Warp Count (stride=128 B) ===\n");
    std::printf("tg_warps,ws_kb,p50_ticks_per_load\n");
    for (uint32_t tg_warps : {2u, 8u, 16u, 32u}) {
        const uint32_t counter_warps = tg_warps - 1u;
        for (size_t ws_kb : {128, 160, 176, 192, 208, 224, 240, 256, 384}) {
            const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
            buildRandomCycle(arr, base_word, nodes, 128);
            par[0] = base_word; par[1] = nodes; par[2] = 32; par[3] = 256; par[4] = counter_warps;
            runTimedFlexible(queue, pipeT, array, out, params, tg_warps * 32u);
            std::vector<uint32_t> s(res + 4, res + 32);
            auto st = agx::summarizeLatencies(s);
            std::printf("%u,%zu,%.3f\n", tg_warps, ws_kb, static_cast<double>(st.median) / 256.0);
        }
    }

    array->release();
    out->release();
    params->release();
    pipe1->release();
    pipeT->release();
    lib->release();
    queue->release();
    dev->release();
    return 0;
}
