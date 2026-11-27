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
                 MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
                 uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    if (b2) enc->setBuffer(b2, 0, 2);
    if (tg_bytes > 0) enc->setThreadgroupMemoryLength(tg_bytes, 0);
    enc->dispatchThreadgroups(MTL::Size(num_tgs, 1, 1), MTL::Size(threads_per_tg, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    const double ns = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e9;
    cb->release();
    return ns;
}

double measureDiffNs(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                     MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
                     uint32_t* par, uint32_t n1,
                     uint32_t num_tgs, uint32_t threads_per_tg) {
    par[2] = n1;
    runKernel(queue, pipe, b0, b1, b2, num_tgs, threads_per_tg);
    std::vector<double> vals;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runKernel(queue, pipe, b0, b1, b2, num_tgs, threads_per_tg);
        par[2] = n1 * 2u;
        double t2 = runKernel(queue, pipe, b0, b1, b2, num_tgs, threads_per_tg);
        vals.push_back((t2 - t1) / static_cast<double>(n1));
    }
    std::sort(vals.begin(), vals.end());
    return vals[1];
}

double medianRunUs(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                   MTL::Buffer* b0, MTL::Buffer* b1,
                   uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    runKernel(queue, pipe, b0, b1, nullptr, num_tgs, threads_per_tg, tg_bytes);
    std::vector<double> v;
    for (int t = 0; t < 3; ++t) {
        v.push_back(runKernel(queue, pipe, b0, b1, nullptr, num_tgs, threads_per_tg, tg_bytes) / 1e3);
    }
    std::sort(v.begin(), v.end());
    return v[1];
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* queue = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_topology_occ.metallib", NS::ASCIIStringEncoding);
    MTL::Library* lib = dev->newLibrary(path, &err);
    path->release();
    if (!lib) { std::fprintf(stderr, "Failed to load metallib\n"); return 1; }

    auto makePipe = [&](const char* name) {
        NS::String* n = NS::String::string(name, NS::ASCIIStringEncoding);
        MTL::Function* fn = lib->newFunction(n);
        n->release();
        MTL::ComputePipelineState* p = dev->newComputePipelineState(fn, &err);
        fn->release();
        return p;
    };

    auto* pPair    = makePipe("core_warp_pair_chase");
    auto* pMask    = makePipe("core_warpmask_chase");
    auto* pOcc16   = makePipe("occ_vgpr16");
    auto* pOcc32   = makePipe("occ_vgpr32");
    auto* pOcc64   = makePipe("occ_vgpr64");
    auto* pOcc96   = makePipe("occ_vgpr96");
    auto* pOcc128  = makePipe("occ_vgpr128");
    auto* pOccStk  = makePipe("occ_stack_16kb");

    MTL::Buffer* array  = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out    = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    // Warmup clocks
    const uint32_t rstride = 128 * 1024; // 512 KB
    buildRandomCycleWords(arr, 0, 1536, 32, 100);
    buildRandomCycleWords(arr, rstride, 1536, 32, 200);
    par[0] = rstride; par[1] = 4000; par[2] = 60000; par[3] = 0;
    for (int i = 0; i < 4; ++i) runKernel(queue, pPair, array, out, params, 1, 1024);

    // =========================================================================
    // PART 1: Warp-Pair Cache Slice Conflict Matrix on 1 Single Core (1 TG = 1024 thr)
    // Warp 0 chases 192 KB ring 0; Warp K chases disjoint 192 KB ring 1!
    // SAME slice => ~81 ns (MISS); DIFFERENT slice => ~44 ns (HIT)!
    // =========================================================================
    std::printf("=== PART 1: Single-Core Warp-Pair (warp 0 + warp K, each 192 KB) ===\n");
    std::printf("partner_warp,ns_per_load,relation\n");
    for (uint32_t k = 0; k < 32; ++k) {
        par[0] = rstride; par[1] = 1536 * 3u; par[3] = k;
        double ns = measureDiffNs(queue, pPair, array, out, params, par, 30000, 1, 1024);
        std::printf("%2u,%.2f,%s\n", k, ns, (k == 0) ? "solo" : (ns < 52.0 ? "DIFFERENT_SLICE" : "SAME_SLICE"));
    }

    // Also test warp_mask with 2, 3, 4, 8 warps across ALL slices to measure TRUE total L1 per core!
    std::printf("\n=== PART 2: Single-Core Multi-Warp Mask Sweep (ws = 192 KB per warp!) ===\n");
    std::printf("mask_hex,num_warps,total_kb,ns_per_load\n");
    for (uint32_t w = 0; w < 16; ++w) {
        buildRandomCycleWords(arr, w * rstride, 1536, 32, 300 + w);
    }
    const std::vector<uint32_t> masks = {
        0x0001u, // {0} -> 192 KB
        0x0003u, // {0,1} -> 384 KB
        0x0005u, // {0,2} -> 384 KB
        0x0011u, // {0,4} -> 384 KB
        0x0101u, // {0,8} -> 384 KB
        0x000Fu, // {0,1,2,3} -> 768 KB
        0x0055u, // {0,2,4,6} -> 768 KB
        0x1111u, // {0,4,8,12} -> 768 KB
    };
    for (uint32_t m : masks) {
        uint32_t nw = __builtin_popcount(m);
        par[0] = rstride; par[1] = 1536 * 3u; par[3] = m;
        double ns = measureDiffNs(queue, pMask, array, out, params, par, 30000, 1, 1024);
        std::printf("0x%04x,%u,%u,%.2f\n", m, nw, nw * 192u, ns);
    }

    // =========================================================================
    // PART 3: Occupancy Sweep (Pure ALU Spin — measures max concurrent warps/TGs per core!)
    // Launch 10..160 TGs of 256 threads (8 warps/TG) so 10 TGs = 8 warps/core, 80 TGs = 64 warps/core!
    // =========================================================================
    std::printf("\n=== PART 3A: VGPR Occupancy (256 thr/TG = 8 warps/TG, time in us vs num_tgs across 10 cores) ===\n");
    std::printf("kernel,bmode,tg10,tg20,tg30,tg40,tg50,tg60,tg80,tg100,tg120,tg160\n");
    struct OccCfg { const char* name; MTL::ComputePipelineState* p; };
    std::vector<OccCfg> ocfgs = {
        {"vgpr16", pOcc16}, {"vgpr32", pOcc32}, {"vgpr64", pOcc64}, {"vgpr96", pOcc96}, {"vgpr128", pOcc128}
    };
    const uint32_t spin_iters = 200000u;
    for (auto& oc : ocfgs) {
        for (uint32_t bmode : {0u, 1u}) {
            if (bmode == 1u && std::string(oc.name) != "vgpr96" && std::string(oc.name) != "vgpr128") continue;
            std::printf("%s,%u", oc.name, bmode);
            for (uint32_t ntgs : {10u, 20u, 30u, 40u, 50u, 60u, 80u, 100u, 120u, 160u}) {
                par[0] = spin_iters; par[1] = 0; par[2] = bmode;
                double us = medianRunUs(queue, oc.p, out, params, ntgs, 256, 16);
                std::printf(",%.1f", us);
            }
            std::printf("\n");
        }
    }

    // PART 3B: Threadgroup Memory Occupancy (0, 8, 16, 24, 32 KB — declared vs touched!)
    std::printf("\n=== PART 3B: Threadgroup Memory Occupancy (vgpr16, 32 thr/TG = 1 warp/TG, time in us vs num_tgs) ===\n");
    std::printf("tg_kb,touched,tg10,tg20,tg30,tg40,tg60,tg80,tg100,tg120\n");
    for (uint32_t tg_kb : {0u, 8u, 16u, 24u, 32u}) {
        for (uint32_t touched : {0u, 1u}) {
            if (tg_kb == 0u && touched == 1u) continue;
            std::printf("%u,%u", tg_kb, touched);
            const size_t alloc_b = (tg_kb == 0u) ? 16ull : (tg_kb * 1024ull);
            for (uint32_t ntgs : {10u, 20u, 30u, 40u, 60u, 80u, 100u, 120u}) {
                par[0] = spin_iters; par[1] = touched ? (tg_kb * 256u) : 0u; par[2] = 0;
                double us = medianRunUs(queue, pOcc16, out, params, ntgs, 32, alloc_b);
                std::printf(",%.1f", us);
            }
            std::printf("\n");
        }
    }

    // PART 3C: Stack-Heavy Occupancy (16 KB/thread declared, 0% vs 50% vs 100% touching!)
    std::printf("\n=== PART 3C: Stack Occupancy (16 KB/thr declared, 256 thr/TG = 8 warps/TG) ===\n");
    std::printf("touch_kb,pct_tgs,tg10,tg20,tg30,tg40,tg60,tg80\n");
    for (auto cfg : std::vector<std::pair<uint32_t,uint32_t>>{{0,0}, {4,50}, {4,100}, {16,50}, {16,100}}) {
        std::printf("%u,%u", cfg.first, cfg.second);
        for (uint32_t ntgs : {10u, 20u, 30u, 40u, 60u, 80u}) {
            par[0] = spin_iters; par[1] = cfg.first * 256u; par[2] = cfg.second;
            double us = medianRunUs(queue, pOccStk, out, params, ntgs, 256, 0);
            std::printf(",%.1f", us);
        }
        std::printf("\n");
    }

    array->release(); out->release(); params->release();
    for (auto* px : {pPair, pMask, pOcc16, pOcc32, pOcc64, pOcc96, pOcc128, pOccStk}) px->release();
    lib->release(); queue->release(); dev->release();
    return 0;
}
