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
                 uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    if (b2) enc->setBuffer(b2, 0, 2);
    if (b3) enc->setBuffer(b3, 0, 3);
    if (tg_bytes > 0) enc->setThreadgroupMemoryLength(tg_bytes, 0);
    enc->dispatchThreadgroups(MTL::Size(num_tgs, 1, 1), MTL::Size(threads_per_tg, 1, 1));
    enc->endEncoding();
    enc->release();
    cb->commit();
    cb->waitUntilCompleted();
    if (cb->status() != MTL::CommandBufferStatusCompleted) {
        std::fprintf(stderr, "Dispatch error!\n");
        cb->release();
        return -1.0;
    }
    const double ns = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e9;
    cb->release();
    return ns;
}

double medianRun(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                 MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
                 uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0, int trials = 5) {
    std::vector<double> v;
    for (int i = 0; i < trials; ++i) {
        v.push_back(runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg, tg_bytes));
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double measureDiffNs(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                     MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2, MTL::Buffer* b3,
                     uint32_t* par, uint32_t n1,
                     uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    // 1 warmup + 3 measured pairs
    par[2] = n1;
    runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg, tg_bytes);
    std::vector<double> vals;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg, tg_bytes);
        par[2] = n1 * 2u;
        double t2 = runKernel(queue, pipe, b0, b1, b2, b3, num_tgs, threads_per_tg, tg_bytes);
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
    NS::String* path = NS::String::string("build/m4_paging_and_pool.metallib", NS::ASCIIStringEncoding);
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

    auto* pAlloc     = makePipe("stack_alloc_cost");
    auto* pRdWrL1    = makePipe("stack_rd_vs_wr_l1");
    auto* pCoreMW    = makePipe("single_core_multiwarp_chase");
    auto* pDecoupled = makePipe("stack_dense_decoupled");
    auto* pTgGran    = makePipe("tg_granularity_probe");

    MTL::Buffer* array   = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out     = dev->newBuffer(1024 * 1024 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params  = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* offsBuf = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* nextBuf = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto* arr  = static_cast<uint32_t*>(array->contents());
    auto* par  = static_cast<uint32_t*>(params->contents());
    auto* offs = static_cast<uint32_t*>(offsBuf->contents());
    auto* nxt  = static_cast<uint32_t*>(nextBuf->contents());

    // Warmup GPU clocks!
    buildRandomCycleWords(arr, 0, 64, 32);
    par[0] = 0; par[1] = 1000; par[2] = 200000; par[3] = 1;
    for (int i = 0; i < 6; ++i) runKernel(queue, pCoreMW, array, out, params, nullptr, 1, 32);

    // =========================================================================
    // TEST A1: Cold Stack Allocation Latency (`translate-map` vs `translate-no-map`!)
    // Launch 10 TGs x 1024 threads (10,240 threads = 320 warps across all 10 cores!)
    // Each thread touches `steps` elements at `stride_words` apart -> up to 640 MB total stack!
    // Compare:
    //   mode 0 = cold READ unwritten (`translate-no-map`)
    //   mode 1 = 1-pass cold WRITE (`translate-map`)
    //   mode 2 = 2-pass WRITE (Pass 1 cold + Pass 2 warm) -> warm = T(mode2) - T(mode1), cold_overhead = T(mode1) - warm!
    // =========================================================================
    std::printf("=== TEST A1: Cold Stack Allocation vs Warm Write vs Unwritten Read (10 TGs x 1024 thr = 320 warps) ===\n");
    std::printf("stride_w,steps,span_kb_per_thr,total_span_MB,rd_unwritten_us,wr_1pass_us,wr_2pass_us,warm_wr_us,cold_alloc_extra_us,ns_per_step_rd,ns_per_step_cold_extra\n");
    // Fixed steps=64 across increasing stride_words (1..256 words = 4 B..1 KB/thr = 128 B..32 KB/warp per step!)
    // So loop overhead is IDENTICAL across all strides, ONLY page span changes!!
    for (uint32_t stride_w : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
        const uint32_t steps = 64u;
        const double span_kb = (steps * stride_w * 4.0) / 1024.0;
        const double tot_mb  = (span_kb * 10240.0) / 1024.0;
        par[1] = steps; par[2] = stride_w; par[3] = 0;

        par[0] = 0; double t_rd = medianRun(queue, pAlloc, out, params, nullptr, nullptr, 10, 1024) / 1e3;
        par[0] = 1; double t_w1 = medianRun(queue, pAlloc, out, params, nullptr, nullptr, 10, 1024) / 1e3;
        par[0] = 2; double t_w2 = medianRun(queue, pAlloc, out, params, nullptr, nullptr, 10, 1024) / 1e3;
        double warm = t_w2 - t_w1;
        double extra = t_w1 - warm;
        // Total warp-steps across 10 cores = 320 warps * steps (32 warps/core)
        std::printf("%u,%u,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f\n",
                    stride_w, steps, span_kb, tot_mb, t_rd, t_w1, t_w2, warm, extra,
                    (t_rd * 1e3) / (32.0 * steps), (extra * 1e3) / (32.0 * steps));
    }
    // Also test mode 3 vs mode 4 (Write+Read 1 pass vs 2 passes) with 10 TGs x 320 warps!
    std::printf("\n=== TEST A1b: Write+Read 1-pass vs 2-pass (forces store drain! 10 TGs x 1024 thr, steps=64) ===\n");
    std::printf("stride_w,warp_step_kb,tot_span_MB,wr_rd_1p_us,wr_rd_2p_us,warm_1p_us,cold_alloc_extra_us\n");
    for (uint32_t stride_w : {1u, 4u, 16u, 32u, 64u, 128u, 256u}) {
        const uint32_t steps = 64u;
        const double warp_step_kb = (stride_w * 4.0 * 32.0) / 1024.0;
        const double tot_mb = (steps * stride_w * 4.0 * 10240.0) / (1024.0 * 1024.0);
        par[1] = steps; par[2] = stride_w; par[3] = 0;
        par[0] = 3; double t1 = medianRun(queue, pAlloc, out, params, nullptr, nullptr, 10, 1024) / 1e3;
        par[0] = 4; double t2 = medianRun(queue, pAlloc, out, params, nullptr, nullptr, 10, 1024) / 1e3;
        double warm = t2 - t1;
        double extra = t1 - warm;
        std::printf("%u,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f\n",
                    stride_w, warp_step_kb, tot_mb, t1, t2, warm, extra);
    }

    // =========================================================================
    // TEST A2: Patent [0029] KILLER TEST — Does Reading Unwritten Stack Shrink L1?!
    // =========================================================================
    std::printf("\n=== TEST A2: Patent [0029] translate-no-map Test (Read Unwritten vs Write Stack -> L1 Impact) ===\n");
    std::printf("op,stack_words,total_kb,ws32,ws64,ws96,ws128,ws160,ws192\n");
    for (uint32_t words : {32u, 64u, 256u}) {
        for (uint32_t op : {0u, 1u, 2u}) {
            if (op == 0u && words != 32u) continue;
            const char* opname = (op == 0u) ? "none" : (op == 1u ? "read_unwritten" : "write_alloc");
            std::printf("%s,%u,%.1f", opname, words, (31.0 * 32.0 * words * 4.0) / 1024.0);
            for (size_t ws_kb : {32, 64, 96, 128, 160, 192}) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycleWords(arr, 0, nodes, 32);
                par[0] = 0; par[1] = nodes * 3u; par[3] = words; par[4] = op; par[5] = 0;
                double ns = measureDiffNs(queue, pRdWrL1, array, out, params, nullptr, par, 25000, 1, 1024);
                std::printf(",%.2f", ns);
            }
            std::printf("\n");
        }
    }

    // =========================================================================
    // TEST B1: Single-Core Multi-Warp Disjoint Chase (100% Guaranteed 1 GPU Core!)
    // =========================================================================
    std::printf("\n=== TEST B1: Single-Core Multi-Warp Disjoint Chase (1, 2, 3, 4 warps in 1 TG!) ===\n");
    std::printf("warps,ws_kb_per_warp,total_kb_on_1_core,ns_per_load\n");
    const uint32_t rstride = 128 * 1024; // 512 KB
    for (uint32_t w : {1u, 2u, 3u, 4u}) {
        for (size_t ws_kb : {32, 48, 56, 64, 72, 80, 96, 128, 192, 224}) {
            if (w * ws_kb > 384 && ws_kb > 96) continue;
            const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
            for (uint32_t k = 0; k < w; ++k) buildRandomCycleWords(arr, k * rstride, nodes, 32, 900 + k);
            par[0] = rstride; par[1] = nodes * 3u; par[3] = w;
            double ns = measureDiffNs(queue, pCoreMW, array, out, params, nullptr, par, 30000, 1, w * 32u);
            std::printf("%u,%zu,%zu,%.2f\n", w, ws_kb, w * ws_kb, ns);
        }
    }

    // =========================================================================
    // TEST B2: Fine-Grained TG Allocation Granularity (0..32 KB in 2 KB steps)
    // Measure L1 cliff around 156..200 KB in 4 KB steps!
    // =========================================================================
    std::printf("\n=== TEST B2: TG Allocation Granularity inside 192 KB L1 ===\n");
    std::printf("tg_touch_kb,ws156,ws160,ws164,ws168,ws172,ws176,ws180,ws184,ws188,ws192,ws196,ws200\n");
    for (uint32_t tg_kb : {0u, 1u, 2u, 4u, 6u, 8u, 12u, 16u, 20u, 24u, 28u, 32u}) {
        std::printf("%u", tg_kb);
        for (size_t ws_kb : {156, 160, 164, 168, 172, 176, 180, 184, 188, 192, 196, 200}) {
            const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
            buildRandomCycleWords(arr, 0, nodes, 32);
            par[0] = 0; par[1] = nodes * 3u; par[3] = tg_kb * 1024u;
            double ns = measureDiffNs(queue, pTgGran, array, out, params, nullptr, par, 30000, 1, 32, 32768);
            std::printf(",%.2f", ns);
        }
        std::printf("\n");
    }

    // =========================================================================
    // TEST B3: Decoupled `dense` vs fixed `n=16` nodes (sw=32 vs sw=33)!
    // =========================================================================
    std::printf("\n=== TEST B3: Decoupled Dense Stack Sweep (Fixed n=16 chased nodes, sw=32 vs sw=33) ===\n");
    std::printf("sw,n_nodes,dense_words,dense_lane_kb,dense_warp_kb,ns_per_load\n");
    for (uint32_t sw : {32u, 33u}) {
        const uint32_t n = 16u;
        std::vector<uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937 rng(777);
        std::shuffle(perm.begin() + 1, perm.end(), rng);
        for (uint32_t i = 0; i < n; ++i) {
            offs[i] = perm[i] * sw;
            nxt[i]  = perm[(i + 1) % n] * sw;
        }
        for (uint32_t dw : {0u, 512u, 768u, 1024u, 1536u, 2048u, 3072u, 4096u, 5120u, 6144u, 8192u, 12288u, 16384u}) {
            par[0] = n; par[1] = 256; par[3] = dw;
            double ns = measureDiffNs(queue, pDecoupled, offsBuf, nextBuf, out, params, par, 30000, 1, 32);
            std::printf("%u,%u,%u,%.1f,%.1f,%.2f\n",
                        sw, n, dw, (dw * 4.0) / 1024.0, (dw * 128.0) / 1024.0, ns);
        }
    }

    array->release(); out->release(); params->release(); offsBuf->release(); nextBuf->release();
    for (auto* px : {pAlloc, pRdWrL1, pCoreMW, pDecoupled, pTgGran}) px->release();
    lib->release(); queue->release(); dev->release();
    return 0;
}
