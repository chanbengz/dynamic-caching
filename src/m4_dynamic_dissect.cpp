#include "metal_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr size_t kBufferBytes = 64ull * 1024ull * 1024ull;

void buildRandomCycleWords(uint32_t* arr, uint32_t base_word, uint32_t num_nodes,
                           uint32_t stride_words, uint32_t seed = 1337) {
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

double runKernel(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                 MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
                 uint32_t num_tgs, uint32_t threads_per_tg) {
    if (b3) std::memset(b3->contents(), 0, 64 * sizeof(uint32_t));
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    enc->setBuffer(b2, 0, 2);
    if (b3) enc->setBuffer(b3, 0, 3);
    enc->dispatchThreadgroups(MTL::Size(num_tgs, 1, 1), MTL::Size(threads_per_tg, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    if (cb->status() != MTL::CommandBufferStatusCompleted) {
        std::fprintf(stderr, "Metal dispatch error!\n");
        cb->release();
        return -1.0;
    }
    const double dt_ns = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e9;
    cb->release();
    return dt_ns;
}

double measureDiffNs(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                     MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
                     uint32_t* par, uint32_t n1,
                     uint32_t num_tgs, uint32_t threads_per_tg) {
    std::vector<double> vals;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg);
        par[2] = n1 * 2u;
        double t2 = runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg);
        if (t1 < 0 || t2 < 0) return -1.0;
        vals.push_back((t2 - t1) / static_cast<double>(n1));
    }
    std::sort(vals.begin(), vals.end());
    return vals[1];
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* queue = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_dynamic_dissect.metallib", NS::ASCIIStringEncoding);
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
        if (p) {
            std::printf("Pipeline %-18s maxThreads=%4lu execW=%2lu staticTG=%lu\n",
                        name,
                        static_cast<unsigned long>(p->maxTotalThreadsPerThreadgroup()),
                        static_cast<unsigned long>(p->threadExecutionWidth()),
                        static_cast<unsigned long>(p->staticThreadgroupMemoryLength()));
        }
        return p;
    };

    struct VgprKernel { const char* name; uint32_t regs; MTL::ComputePipelineState* pipe; };
    std::vector<VgprKernel> vks = {
        {"vgpr_16",        16,  makePipe("vgpr_16")},
        {"vgpr_32",        32,  makePipe("vgpr_32")},
        {"vgpr_48",        48,  makePipe("vgpr_48")},
        {"vgpr_64",        64,  makePipe("vgpr_64")},
        {"vgpr_80",        80,  makePipe("vgpr_80")},
        {"vgpr_96",        96,  makePipe("vgpr_96")},
        {"vgpr_112",       112, makePipe("vgpr_112")},
        {"vgpr_160_spill", 160, makePipe("vgpr_160_spill")},
    };
    auto* pStackStride = makePipe("stack_stride_chase");
    auto* pDevStride   = makePipe("dev_stride_chase");
    auto* pStackVsL1   = makePipe("stack_vs_l1");

    MTL::Buffer* array  = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out    = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* sync   = dev->newBuffer(1024 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    // Warmup clocks
    buildRandomCycleWords(arr, 0, 64, 32);
    par[0] = 0; par[1] = 1000; par[2] = 200000;
    for (int i = 0; i < 4; ++i) runKernel(queue, pDevStride, array, out, params, nullptr, 1, 1);

    // =========================================================================
    // TEST 1: PURE VGPRs (ZERO alloca!) vs 192 KB Unified L1 Cache!
    // Sweep regs = 16..160, active_warps = 31 (and 15 for high regs), modes 0/1/2/3!
    // =========================================================================
    std::printf("\n=== TEST 1A: Pure VGPRs (31 active warps) vs Unified L1 Capacity ===\n");
    std::printf("kernel,regs,active_warps,est_rf_kb,mode,ws16,ws32,ws64,ws96,ws128,ws160,ws192,ws224\n");
    const std::vector<size_t> ws_cols = {16, 32, 64, 96, 128, 160, 192, 224};

    for (auto& vk : vks) {
        if (!vk.pipe) continue;
        const uint32_t max_t = static_cast<uint32_t>(vk.pipe->maxTotalThreadsPerThreadgroup());
        const uint32_t active_w = (max_t / 32u) - 1u;
        const double est_rf_kb = (active_w * 32.0 * vk.regs * 4.0) / 1024.0;
        for (uint32_t mode : {0u, 1u, 2u, 3u}) {
            std::printf("%s,%u,%u,%.1f,%u", vk.name, vk.regs, active_w, est_rf_kb, mode);
            for (size_t ws_kb : ws_cols) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycleWords(arr, 0, nodes, 32); // 128 B stride
                par[0] = 0; par[1] = nodes * 3u; par[3] = mode; par[4] = active_w;
                double ns = measureDiffNs(queue, vk.pipe, array, out, params, sync, par, 25000, 1, max_t);
                std::printf(",%.2f", ns);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }

    // TEST 1B: Sweep active_warps (1, 4, 8, 12, 16, 20, 24, 28, 31) for vgpr_96 and vgpr_64 (mode 1)!
    std::printf("\n=== TEST 1B: Active Warps Sweep (vgpr_64 & vgpr_96, mode 1) ===\n");
    std::printf("kernel,active_warps,est_rf_kb,ws32,ws64,ws96,ws128,ws160,ws192,ws224\n");
    const std::vector<size_t> ws_cols2 = {32, 64, 96, 128, 160, 192, 224};
    for (int idx : {3, 5}) { // vgpr_64, vgpr_96
        auto& vk = vks[idx];
        for (uint32_t aw : {1u, 4u, 8u, 12u, 16u, 20u, 24u, 28u, 31u}) {
            const uint32_t tg_threads = (aw + 1u) * 32u;
            const double est_rf_kb = (aw * 32.0 * vk.regs * 4.0) / 1024.0;
            std::printf("%s,%u,%.1f", vk.name, aw, est_rf_kb);
            for (size_t ws_kb : ws_cols2) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycleWords(arr, 0, nodes, 32);
                par[0] = 0; par[1] = nodes * 3u; par[3] = 1u; par[4] = aw;
                double ns = measureDiffNs(queue, vk.pipe, array, out, params, sync, par, 25000, 1, tg_threads);
                std::printf(",%.2f", ns);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }

    // =========================================================================
    // TEST 2: Explicit Stack vs L1 (Evictable or Pinned? Live vs Dead?)
    // =========================================================================
    std::printf("\n=== TEST 2: Explicit Stack (thread uint priv[]) vs Unified L1 ===\n");
    std::printf("warps,words_per_thr,total_stack_kb,keep_live,ws32,ws64,ws96,ws128,ws160,ws192\n");
    for (uint32_t words : {0u, 16u, 32u, 64u, 128u, 256u}) {
        for (uint32_t keep_live : {0u, 1u}) {
            if (words == 0u && keep_live == 1u) continue;
            const uint32_t aw = 31u;
            const double tot_kb = (aw * 32.0 * words * 4.0) / 1024.0;
            std::printf("%u,%u,%.1f,%u", aw, words, tot_kb, keep_live);
            for (size_t ws_kb : {32, 64, 96, 128, 160, 192}) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycleWords(arr, 0, nodes, 32);
                par[0] = 0; par[1] = nodes * 3u; par[3] = words; par[4] = aw; par[5] = keep_live;
                double ns = measureDiffNs(queue, pStackVsL1, array, out, params, nullptr, par, 25000, 1, 1024);
                std::printf(",%.2f", ns);
            }
            std::printf("\n");
        }
    }

    // =========================================================================
    // TEST 3: Dissect the 2 KB/lane Stack Cliff (L1 Set Conflict vs PTC!)
    // Compare device stride vs stack stride!
    // =========================================================================
    std::printf("\n=== TEST 3A: Device L1 Set-Associativity Probe (Power-of-2 Strides) ===\n");
    std::printf("dev_stride_B,n8,n12,n16,n20,n24,n28,n32,n48,n64\n");
    for (uint32_t sB : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u}) {
        std::printf("%u", sB);
        for (uint32_t n : {8u, 12u, 16u, 20u, 24u, 28u, 32u, 48u, 64u}) {
            buildRandomCycleWords(arr, 0, n, sB / 4u);
            par[0] = 0; par[1] = n * 4u;
            double ns = measureDiffNs(queue, pDevStride, array, out, params, nullptr, par, 40000, 1, 1);
            std::printf(",%.2f", ns);
        }
        std::printf("\n");
    }

    std::printf("\n=== TEST 3B: Thread-Private Stack Stride Sweep (1 active lane!) ===\n");
    std::printf("priv_stride_words,n8,n12,n16,n20,n24,n32,n48,n64,n128,n256,n512\n");
    for (uint32_t sw : {1u, 2u, 4u, 8u, 16u, 32u, 33u, 64u}) {
        std::printf("%u", sw);
        for (uint32_t n : {8u, 12u, 16u, 20u, 24u, 32u, 48u, 64u, 128u, 256u, 512u}) {
            const uint32_t init_words = n * sw;
            if (init_words > 16384u) {
                std::printf(",-");
                continue;
            }
            std::memset(arr, 0, init_words * sizeof(uint32_t));
            buildRandomCycleWords(arr, 0, n, sw);
            par[0] = init_words; par[1] = n * 4u; par[3] = 1u;
            double ns = measureDiffNs(queue, pStackStride, array, out, params, nullptr, par, 30000, 1, 32);
            std::printf(",%.2f", ns);
        }
        std::printf("\n");
    }

    array->release();
    out->release();
    params->release();
    sync->release();
    for (auto& vk : vks) if (vk.pipe) vk.pipe->release();
    pStackStride->release();
    pDevStride->release();
    pStackVsL1->release();
    lib->release();
    queue->release();
    dev->release();
    return 0;
}
