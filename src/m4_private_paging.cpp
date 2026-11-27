#include "metal_context.hpp"
#include "stats.hpp"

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

bool dispatchTimed(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                   MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
                   size_t extra_tg_bytes = 0) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    enc->setBuffer(b2, 0, 2);
    enc->setThreadgroupMemoryLength(16, 0);
    enc->setThreadgroupMemoryLength(16, 1);
    if (extra_tg_bytes > 0) {
        enc->setThreadgroupMemoryLength(extra_tg_bytes, 2);
    }
    enc->dispatchThreads(MTL::Size(1024, 1, 1), MTL::Size(1024, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    const bool ok = (cb->status() == MTL::CommandBufferStatusCompleted);
    cb->release();
    return ok;
}

double runGpuKernel(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                    MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
                    uint32_t num_tgs, uint32_t threads_per_tg) {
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
    const double ns = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e9;
    cb->release();
    return ns;
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* queue = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_private_paging.metallib", NS::ASCIIStringEncoding);
    MTL::Library* lib = dev->newLibrary(path, &err);
    path->release();
    if (!lib) {
        std::fprintf(stderr, "Failed to load m4_private_paging.metallib\n");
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

    auto* pStackPage   = makePipe("probe_stack_paging");
    auto* pTgPage      = makePipe("probe_tg_paging");
    auto* pMystery     = makePipe("stack_mystery_solver");
    auto* pMultiTG     = makePipe("multi_tg_fine");

    MTL::Buffer* out     = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params  = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* scratch = dev->newBuffer(64 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* bigArr  = dev->newBuffer(64ull * 1024ull * 1024ull, MTL::ResourceStorageModeShared);
    MTL::Buffer* offsBuf = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* nextBuf = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    std::memset(scratch->contents(), 0, 64 * sizeof(uint32_t));
    auto* o = static_cast<uint32_t*>(out->contents());
    auto* p = static_cast<uint32_t*>(params->contents());

    // =========================================================================
    // PART 1: Thread-Private Stack Cold Read vs Cold Write+Read vs Warm Read!
    // Sweep stride = 1 word (4 B/lane), 8 words (32 B/lane), 32 words (128 B/lane),
    //              64 words (256 B/lane), 256 words (1 KB/lane) across up to 64 KB/lane!
    // =========================================================================
    std::printf("=== PART 1A: Stack Mode 5 (Cold Read / Cold Write+RB / Warm Read) stride=1 word (first 128 words) ===\n");
    std::printf("step,word_off,lane_byte,warp_kb,cold_rd,cold_wr_rb,warm_rd\n");
    {
        // Average/median over 5 fresh dispatches to kill noise!
        const uint32_t N = 128;
        std::vector<std::vector<uint32_t>> cr(N), cw(N), wr(N);
        p[0] = 5; p[1] = N; p[2] = 1; p[3] = 31; p[4] = 0;
        for (int trial = 0; trial < 5; ++trial) {
            dispatchTimed(queue, pStackPage, out, params, scratch);
            for (uint32_t s = 0; s < N; ++s) {
                cr[s].push_back(o[s * 3 + 0]);
                cw[s].push_back(o[s * 3 + 1]);
                wr[s].push_back(o[s * 3 + 2]);
            }
        }
        auto med = [](std::vector<uint32_t>& v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        for (uint32_t s = 0; s < N; ++s) {
            uint32_t m_cr = med(cr[s]), m_cw = med(cw[s]), m_wr = med(wr[s]);
            if (s < 40 || (s % 8 == 0) || m_cr > 45 || m_cw > 60 || m_wr > 45) {
                std::printf("%u,%u,%u,%.2f,%u,%u,%u\n",
                            s, s, s * 4u, (s * 4.0 * 32.0) / 1024.0, m_cr, m_cw, m_wr);
            }
        }
    }

    std::printf("\n=== PART 1B: Stack Mode 5 (Cold Read / Cold Write+RB / Warm Read) stride=32 words (128 B/lane, 4 KB/warp), 256 steps (32 KB/lane = 1 MB/warp!) ===\n");
    std::printf("step,word_off,lane_byte,warp_kb,cold_rd,cold_wr_rb,warm_rd\n");
    {
        const uint32_t N = 256;
        const uint32_t ST = 32;
        std::vector<std::vector<uint32_t>> cr(N), cw(N), wr(N);
        p[0] = 5; p[1] = N; p[2] = ST; p[3] = 31; p[4] = 0;
        for (int trial = 0; trial < 5; ++trial) {
            dispatchTimed(queue, pStackPage, out, params, scratch);
            for (uint32_t s = 0; s < N; ++s) {
                cr[s].push_back(o[s * 3 + 0]);
                cw[s].push_back(o[s * 3 + 1]);
                wr[s].push_back(o[s * 3 + 2]);
            }
        }
        auto med = [](std::vector<uint32_t>& v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        for (uint32_t s = 0; s < N; ++s) {
            uint32_t m_cr = med(cr[s]), m_cw = med(cw[s]), m_wr = med(wr[s]);
            if (s < 32 || (s % 4 == 0) || m_cr > 45 || m_cw > 70 || m_wr > 45) {
                std::printf("%u,%u,%u,%.1f,%u,%u,%u\n",
                            s, s * ST, s * ST * 4u, (s * ST * 4.0 * 32.0) / 1024.0, m_cr, m_cw, m_wr);
            }
        }
    }

    // Also test Mode 3 (Pass 1 Cold Write+RB vs Pass 2 Warm Write+RB) at stride = 16 words (64 B/lane = 2 KB/warp)!
    std::printf("\n=== PART 1C: Stack Mode 3 (Pass1 Cold Write+RB vs Pass2 Warm Write+RB), stride=16 words (2 KB/warp), 128 steps ===\n");
    std::printf("step,word_off,warp_kb,pass1_cold,pass2_warm,delta\n");
    {
        const uint32_t N = 128;
        const uint32_t ST = 16;
        std::vector<std::vector<uint32_t>> p1(N), p2(N);
        p[0] = 3; p[1] = N; p[2] = ST; p[3] = 31; p[4] = 0;
        for (int trial = 0; trial < 5; ++trial) {
            dispatchTimed(queue, pStackPage, out, params, scratch);
            for (uint32_t s = 0; s < N; ++s) {
                p1[s].push_back(o[s]);
                p2[s].push_back(o[N + s]);
            }
        }
        auto med = [](std::vector<uint32_t>& v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        for (uint32_t s = 0; s < N; ++s) {
            uint32_t m1 = med(p1[s]), m2 = med(p2[s]);
            if (s < 40 || (s % 4 == 0) || (int(m1) - int(m2)) > 15 || m1 > 65) {
                std::printf("%u,%u,%.1f,%u,%u,%d\n",
                            s, s * ST, (s * ST * 4.0 * 32.0) / 1024.0, m1, m2, int(m1) - int(m2));
            }
        }
    }

    // =========================================================================
    // PART 2: Threadgroup Memory Cold Read vs Cold Write+RB vs Warm Read (32 KB)!
    // =========================================================================
    std::printf("\n=== PART 2: Threadgroup Memory (32 KB) Cold Read / Cold Write+RB / Warm Read (stride=32 words=128 B, 256 steps) ===\n");
    std::printf("step,byte_off,cold_rd,cold_wr_rb,warm_rd\n");
    {
        const uint32_t N = 256;
        const uint32_t ST = 32; // 128 B
        std::vector<std::vector<uint32_t>> cr(N), cw(N), wr(N);
        p[0] = N; p[1] = ST; p[2] = 31;
        for (int trial = 0; trial < 5; ++trial) {
            dispatchTimed(queue, pTgPage, out, params, scratch, 32768);
            for (uint32_t s = 0; s < N; ++s) {
                cr[s].push_back(o[s * 3 + 0]);
                cw[s].push_back(o[s * 3 + 1]);
                wr[s].push_back(o[s * 3 + 2]);
            }
        }
        auto med = [](std::vector<uint32_t>& v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        for (uint32_t s = 0; s < N; ++s) {
            uint32_t m_cr = med(cr[s]), m_cw = med(cw[s]), m_wr = med(wr[s]);
            if (s < 32 || (s % 8 == 0) || m_cr > 45 || m_cw > 60 || m_wr > 45) {
                std::printf("%u,%u,%u,%u,%u\n", s, s * ST * 4u, m_cr, m_cw, m_wr);
            }
        }
    }

    // =========================================================================
    // PART 3: Solve the sw=32 vs sw=33 Stack Mystery (Sparse vs Dense init!)
    // =========================================================================
    std::printf("\n=== PART 3: Stack Mystery Solver (Sparse vs Dense Init, 1 Active Lane) ===\n");
    std::printf("init_mode,stride_w,n_nodes,span_words,ns_per_load,checksum\n");
    auto* offs = static_cast<uint32_t*>(offsBuf->contents());
    auto* nxt  = static_cast<uint32_t*>(nextBuf->contents());

    auto runMystery = [&](uint32_t sw, uint32_t n, uint32_t dense_words) {
        std::vector<uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937 rng(777);
        std::shuffle(perm.begin() + 1, perm.end(), rng);
        for (uint32_t i = 0; i < n; ++i) {
            offs[i] = perm[i] * sw;
            nxt[i]  = perm[(i + 1) % n] * sw;
        }
        p[0] = n; p[1] = n * 4u; p[3] = dense_words; p[4] = 1u;
        const uint32_t n1 = 30000;
        p[2] = n1;
        double t1 = runGpuKernel(queue, pMystery, offsBuf, nextBuf, out, params, 1, 32);
        p[2] = n1 * 2u;
        double t2 = runGpuKernel(queue, pMystery, offsBuf, nextBuf, out, params, 1, 32);
        std::printf("%s,%u,%u,%u,%.2f,0x%08x\n",
                    dense_words ? "dense" : "sparse", sw, n, n * sw, (t2 - t1) / n1, o[0]);
    };

    for (uint32_t sw : {1u, 2u, 3u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 129u, 256u}) {
        for (uint32_t n : {16u, 32u, 64u, 128u, 256u}) {
            if (n * sw > 16384u) continue;
            runMystery(sw, n, 0u);       // SPARSE: ONLY touch the n chased words!
        }
    }
    std::printf("--- Now DENSE vs SPARSE head-to-head on sw=32 & sw=33 ---\n");
    for (uint32_t sw : {32u, 33u}) {
        for (uint32_t n : {16u, 24u, 32u, 48u, 64u, 96u, 128u, 192u, 256u}) {
            if (n * sw > 16384u) continue;
            runMystery(sw, n, 0u);
            runMystery(sw, n, n * sw);
        }
    }

    // =========================================================================
    // PART 4: Solve the 40 TGs x 64 KB = 256 KB/core Mystery!
    // =========================================================================
    std::printf("\n=== PART 4: Multi-TG Per-Core Cache Capacity (10, 20, 30, 40, 50, 60 TGs) ===\n");
    std::printf("num_tgs,ws_kb_per_tg,tot_kb_per_core_if_1wave,ns_per_load\n");
    auto* arr = static_cast<uint32_t*>(bigArr->contents());
    const uint32_t ring_stride_words = 128 * 1024; // 512 KB
    for (uint32_t num_tgs : {10u, 20u, 30u, 40u, 50u, 60u}) {
        for (size_t ws_kb : {32, 48, 56, 64, 72, 80, 96, 128}) {
            const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
            for (uint32_t g = 0; g < num_tgs; ++g) {
                std::vector<uint32_t> perm(nodes);
                std::iota(perm.begin(), perm.end(), 0u);
                std::mt19937 rng(500 + g);
                std::shuffle(perm.begin() + 1, perm.end(), rng);
                for (uint32_t i = 0; i < nodes; ++i) {
                    arr[g * ring_stride_words + perm[i] * 32u] = g * ring_stride_words + perm[(i + 1) % nodes] * 32u;
                }
            }
            p[0] = ring_stride_words; p[1] = nodes * 3u;
            const uint32_t n1 = 25000;
            p[2] = n1;
            double t1 = runGpuKernel(queue, pMultiTG, bigArr, out, params, nullptr, num_tgs, 32);
            p[2] = n1 * 2u;
            double t2 = runGpuKernel(queue, pMultiTG, bigArr, out, params, nullptr, num_tgs, 32);
            std::printf("%u,%zu,%.1f,%.2f\n",
                        num_tgs, ws_kb, (num_tgs / 10.0) * ws_kb, (t2 - t1) / n1);
        }
    }

    out->release(); params->release(); scratch->release();
    bigArr->release(); offsBuf->release(); nextBuf->release();
    pStackPage->release(); pTgPage->release(); pMystery->release(); pMultiTG->release();
    lib->release(); queue->release(); dev->release();
    return 0;
}
