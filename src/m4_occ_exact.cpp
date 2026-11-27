#include "metal_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr size_t kBufferBytes = 64ull * 1024ull * 1024ull;

void buildMultiChunkCycle(uint32_t* arr, const std::vector<uint32_t>& chunk_base_words,
                          uint32_t nodes_per_chunk, uint32_t stride_words = 32, uint32_t seed = 42) {
    std::vector<uint32_t> addrs;
    addrs.reserve(chunk_base_words.size() * nodes_per_chunk);
    for (uint32_t b : chunk_base_words) {
        for (uint32_t i = 0; i < nodes_per_chunk; ++i) addrs.push_back(b + i * stride_words);
    }
    std::mt19937 rng(seed);
    std::shuffle(addrs.begin() + 1, addrs.end(), rng);
    for (size_t i = 0; i < addrs.size(); ++i) arr[addrs[i]] = addrs[(i + 1) % addrs.size()];
}

uint32_t sliceOf(uint64_t gpu_va) {
    return static_cast<uint32_t>(((gpu_va >> 19) ^ (gpu_va >> 20) ^ (gpu_va >> 21)) & 1ull);
}

double runK(MTL::CommandQueue* q, MTL::ComputePipelineState* p,
            MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
            uint32_t ntgs, uint32_t thr, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = q->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(p);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    enc->setBuffer(b2, 0, 2);
    if (b3) enc->setBuffer(b3, 0, 3);
    if (tg_bytes > 0) enc->setThreadgroupMemoryLength(tg_bytes, 0);
    enc->dispatchThreadgroups(MTL::Size(ntgs, 1, 1), MTL::Size(thr, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    double ns = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e9;
    cb->release();
    return ns;
}

uint32_t measurePeakTGs(MTL::CommandQueue* q, MTL::ComputePipelineState* p,
                        MTL::Buffer* ctrs, MTL::Buffer* out, MTL::Buffer* params,
                        uint32_t launch_tgs, uint32_t thr_per_tg, size_t tg_bytes = 16) {
    uint32_t best = 0;
    auto* c = static_cast<uint32_t*>(ctrs->contents());
    for (int t = 0; t < 3; ++t) {
        c[0] = 0; c[1] = 0;
        runK(q, p, ctrs, out, params, nullptr, launch_tgs, thr_per_tg, tg_bytes);
        best = std::max(best, c[1]);
    }
    return best;
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* q = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_occ_exact.metallib", NS::ASCIIStringEncoding);
    MTL::Library* lib = dev->newLibrary(path, &err);
    path->release();
    auto makeP = [&](const char* n) {
        NS::String* s = NS::String::string(n, NS::ASCIIStringEncoding);
        MTL::Function* fn = lib->newFunction(s);
        s->release();
        MTL::ComputePipelineState* p = dev->newComputePipelineState(fn, &err);
        fn->release();
        return p;
    };

    auto* p10Core = makeP("chase_10core_384kb");
    struct PK { const char* name; uint32_t regs; MTL::ComputePipelineState* p; };
    std::vector<PK> pks = {
        {"peak_v16",  16,  makeP("peak_v16")},
        {"peak_v32",  32,  makeP("peak_v32")},
        {"peak_v48",  48,  makeP("peak_v48")},
        {"peak_v64",  64,  makeP("peak_v64")},
        {"peak_v80",  80,  makeP("peak_v80")},
        {"peak_v96",  96,  makeP("peak_v96")},
        {"peak_v112", 112, makeP("peak_v112")},
        {"peak_v160", 160, makeP("peak_v160")},
    };
    auto* pStk64 = makeP("peak_stack64kb");

    MTL::Buffer* array  = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out    = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* starts = dev->newBuffer(64 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* ctrs   = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());
    auto* st  = static_cast<uint32_t*>(starts->contents());

    // =========================================================================
    // EXP 1: 10-Core Aggregate 3.84 MiB L1 Proof!
    // Give each of 10 TGs TWO disjoint 512 KB blocks (one Slice 0, one Slice 1)!
    // =========================================================================
    std::printf("=== EXP 1: 10-Core Dual-Slice Aggregate L1 Test (10 TGs x 2 slices = up to 3.84 MiB!) ===\n");
    std::vector<uint32_t> s0_blks, s1_blks;
    const uint64_t gpu_base = array->gpuAddress();
    for (uint32_t b = 0; b < 120; ++b) {
        uint64_t va = gpu_base + static_cast<uint64_t>(b) * 512ull * 1024ull;
        if (sliceOf(va) == 0) s0_blks.push_back(b * 128u * 1024u);
        else                  s1_blks.push_back(b * 128u * 1024u);
    }
    // Warmup
    buildMultiChunkCycle(arr, {s0_blks[0]}, 512, 32);
    st[0] = s0_blks[0]; par[1] = 2000; par[2] = 100000;
    for (int i = 0; i < 4; ++i) runK(q, p10Core, array, out, params, starts, 1, 32);

    std::printf("num_tgs,per_slice_kb,per_core_kb,aggregate_kb,ns_per_load\n");
    for (uint32_t ntgs : {1u, 10u}) {
        for (uint32_t ps_kb : {128u, 160u, 192u, 200u, 224u, 256u}) {
            uint32_t nodes = (ps_kb * 1024u) / 128u;
            for (uint32_t g = 0; g < ntgs; ++g) {
                buildMultiChunkCycle(arr, {s0_blks[g], s1_blks[g]}, nodes, 32, 1000 + g);
                st[g] = s0_blks[g];
            }
            par[1] = nodes * 6u;
            const uint32_t n1 = 30000;
            par[2] = n1; runK(q, p10Core, array, out, params, starts, ntgs, 32);
            std::vector<double> vals;
            for (int t = 0; t < 3; ++t) {
                par[2] = n1; double t1 = runK(q, p10Core, array, out, params, starts, ntgs, 32);
                par[2] = n1 * 2u; double t2 = runK(q, p10Core, array, out, params, starts, ntgs, 32);
                vals.push_back((t2 - t1) / double(n1));
            }
            std::sort(vals.begin(), vals.end());
            std::printf("%u,%u,%u,%u,%.2f\n", ntgs, ps_kb, ps_kb * 2u, ntgs * ps_kb * 2u, vals[1]);
        }
    }

    // =========================================================================
    // EXP 2: Exact Peak Resident Concurrency vs VGPRs & Threadgroup Size!
    // Launch 1000 TGs (or 400 TGs) across 10 cores -> peak / 10 = exact TGs/core!
    // =========================================================================
    std::printf("\n=== EXP 2: Exact Peak Resident Warps/Core vs VGPR Count (10 cores) ===\n");
    std::printf("kernel,regs,bmode,thr32_peakTGs,thr32_warpsPerCore,thr256_peakTGs,thr256_warpsPerCore,thr1024_peakTGs,thr1024_warpsPerCore\n");
    for (auto& pk : pks) {
        for (uint32_t bmode : {0u, 1u}) {
            if (bmode == 1u && pk.regs != 64 && pk.regs != 96 && pk.regs != 160) continue;
            par[0] = 200000; par[1] = 0; par[2] = bmode;
            uint32_t p32   = measurePeakTGs(q, pk.p, ctrs, out, params, 1000, 32);
            uint32_t p256  = measurePeakTGs(q, pk.p, ctrs, out, params, 200, 256);
            uint32_t p1024 = measurePeakTGs(q, pk.p, ctrs, out, params, 60, 1024);
            std::printf("%-10s,%3u,%u,%4u,%.1f,%4u,%.1f,%4u,%.1f\n",
                        pk.name, pk.regs, bmode,
                        p32, p32 / 10.0,
                        p256, (p256 * 8.0) / 10.0,
                        p1024, (p1024 * 32.0) / 10.0);
        }
    }

    // =========================================================================
    // EXP 3: Exact Peak Resident TGs/Core vs Threadgroup Memory (0..32 KB, untouched vs touched!)
    // =========================================================================
    std::printf("\n=== EXP 3: Exact Peak Resident TGs/Core vs TG Memory (peak_v16, 32 thr/TG, 10 cores) ===\n");
    std::printf("tg_kb,untouched_peakTGs,untouched_TGperCore,untouched_totKBperCore,touched_peakTGs,touched_TGperCore\n");
    for (uint32_t tg_kb : {0u, 2u, 4u, 8u, 12u, 16u, 20u, 24u, 28u, 32u}) {
        size_t alloc_b = (tg_kb == 0) ? 16ull : (tg_kb * 1024ull);
        par[0] = 200000; par[1] = 0; par[2] = 0;
        uint32_t pu = measurePeakTGs(q, pks[0].p, ctrs, out, params, 1000, 32, alloc_b);
        par[1] = tg_kb * 256u;
        uint32_t pt = measurePeakTGs(q, pks[0].p, ctrs, out, params, 1000, 32, alloc_b);
        std::printf("%2u,%4u,%.1f,%.1f,%4u,%.1f\n",
                    tg_kb, pu, pu / 10.0, (pu / 10.0) * tg_kb, pt, pt / 10.0);
    }

    // =========================================================================
    // EXP 4: Exact Peak Resident Warps/Core for 64 KB/thread Stack (untouched vs touched!)
    // =========================================================================
    std::printf("\n=== EXP 4: Exact Peak Resident Warps/Core for 64 KB/thr Declared Stack ===\n");
    std::printf("touch_kb,thr32_peakTGs,thr32_warpsPerCore,thr256_peakTGs,thr256_warpsPerCore,thr1024_peakTGs,thr1024_warpsPerCore\n");
    for (uint32_t tkb : {0u, 1u, 4u, 16u, 64u}) {
        par[0] = 200000; par[1] = tkb * 256u; par[2] = 0;
        uint32_t p32   = measurePeakTGs(q, pStk64, ctrs, out, params, 800, 32, 0);
        uint32_t p256  = measurePeakTGs(q, pStk64, ctrs, out, params, 200, 256, 0);
        uint32_t p1024 = measurePeakTGs(q, pStk64, ctrs, out, params, 60, 1024, 0);
        std::printf("%2u,%4u,%.1f,%4u,%.1f,%4u,%.1f\n",
                    tkb, p32, p32 / 10.0, p256, (p256 * 8.0) / 10.0, p1024, (p1024 * 32.0) / 10.0);
    }

    array->release(); out->release(); params->release(); starts->release(); ctrs->release();
    p10Core->release(); pStk64->release();
    for (auto& pk : pks) pk.p->release();
    lib->release(); q->release(); dev->release();
    return 0;
}
