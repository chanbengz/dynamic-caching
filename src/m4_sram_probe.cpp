#include "metal_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr size_t kBufferBytes = 64ull * 1024ull * 1024ull;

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

double runKernel(MTL::CommandQueue* queue, MTL::ComputePipelineState* pipe,
                 MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
                 uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipe);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    enc->setBuffer(b2, 0, 2);
    if (tg_bytes > 0) {
        enc->setThreadgroupMemoryLength(tg_bytes, 0);
    }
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
                     MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
                     uint32_t* par, uint32_t n1,
                     uint32_t num_tgs, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    std::vector<double> vals;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runKernel(queue, pipe, b0, b1, b2, num_tgs, threads_per_tg, tg_bytes);
        par[2] = n1 * 2u;
        double t2 = runKernel(queue, pipe, b0, b1, b2, num_tgs, threads_per_tg, tg_bytes);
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
    NS::String* path = NS::String::string("build/m4_sram_probe.metallib", NS::ASCIIStringEncoding);
    MTL::Library* lib = dev->newLibrary(path, &err);
    path->release();
    if (!lib) {
        std::fprintf(stderr, "Failed to load m4_sram_probe.metallib\n");
        return 1;
    }

    auto makePipe = [&](const char* name) {
        NS::String* n = NS::String::string(name, NS::ASCIIStringEncoding);
        MTL::Function* fn = lib->newFunction(n);
        n->release();
        MTL::ComputePipelineState* p = dev->newComputePipelineState(fn, &err);
        fn->release();
        if (!p) {
            std::fprintf(stderr, "Failed pipeline %s: %s\n", name,
                         err ? err->localizedDescription()->utf8String() : "?");
        } else {
            std::printf("Pipeline %-18s maxThreads=%4lu, execWidth=%2lu, staticTG=%lu\n",
                        name,
                        static_cast<unsigned long>(p->maxTotalThreadsPerThreadgroup()),
                        static_cast<unsigned long>(p->threadExecutionWidth()),
                        static_cast<unsigned long>(p->staticThreadgroupMemoryLength()));
        }
        return p;
    };

    auto* pDevRW   = makePipe("lat_device_rw");
    auto* pConst   = makePipe("lat_constant");
    auto* pTG      = makePipe("lat_threadgroup");
    auto* pMultiTG = makePipe("chase_multi_tg");
    auto* pReg32   = makePipe("chase_regs_32");
    auto* pReg64   = makePipe("chase_regs_64");
    auto* pReg96   = makePipe("chase_regs_96");
    auto* pReg120  = makePipe("chase_regs_120");
    auto* pStack   = makePipe("lat_thread_stack");

    MTL::Buffer* array = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out = dev->newBuffer(65536 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);

    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    // Warmup GPU clocks
    buildRandomCycle(arr, 0, 64, 128);
    par[0] = 0; par[1] = 2000; par[2] = 200000;
    for (int i = 0; i < 4; ++i) runKernel(queue, pDevRW, array, out, params, 1, 1);

    // =========================================================================
    // EXP 1: Latency of every Metal address space (device RW, constant, threadgroup, thread stack)
    // =========================================================================
    std::printf("\n=== EXP 1: Address Space Latency Sweep (1 thread, stride=128 B) ===\n");
    std::printf("space,ws_kb,ns_per_load\n");
    for (size_t ws_kb : {1, 4, 8, 16, 32, 64, 128, 192, 256}) {
        const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
        buildRandomCycle(arr, 0, nodes, 128);
        par[0] = 0; par[1] = nodes * 3u;
        double ns_rw = measureDiffNs(queue, pDevRW, array, out, params, par, 50000, 1, 1);
        double ns_co = measureDiffNs(queue, pConst, array, out, params, par, 50000, 1, 1);
        std::printf("device_rw,%zu,%.2f\n", ws_kb, ns_rw);
        std::printf("constant,%zu,%.2f\n", ws_kb, ns_co);
        if (ws_kb <= 32) {
            par[0] = nodes; par[1] = nodes * 3u; par[3] = static_cast<uint32_t>((ws_kb * 1024ull) / 4);
            double ns_tg = measureDiffNs(queue, pTG, array, out, params, par, 50000, 1, 1, ws_kb * 1024ull);
            std::printf("threadgroup,%zu,%.2f\n", ws_kb, ns_tg);
        }
        if (ws_kb <= 64) {
            par[0] = static_cast<uint32_t>((ws_kb * 1024ull) / 4);
            par[1] = nodes * 3u;
            par[3] = 1; // 1 active lane
            double ns_st = measureDiffNs(queue, pStack, array, out, params, par, 50000, 1, 32);
            std::printf("thread_stack_1lane,%zu,%.2f\n", ws_kb, ns_st);
        }
    }

    // =========================================================================
    // EXP 2: Is the 192 KB cache per-core, per-GP-cluster, or GPU-wide?
    // Launch G concurrent threadgroups with DISJOINT rings of size W KB!
    // =========================================================================
    std::printf("\n=== EXP 2: Cache Scope (Per-Core vs Per-Cluster vs Shared) ===\n");
    std::printf("num_tgs,ws_kb_per_tg,total_kb,ns_per_load\n");
    const uint32_t ring_stride_words = 128 * 1024; // 512 KB stride per TG
    for (uint32_t num_tgs : {1u, 2u, 4u, 8u, 10u, 20u, 40u}) {
        for (size_t ws_kb : {16, 32, 48, 64, 96, 128, 192, 256}) {
            const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
            for (uint32_t g = 0; g < num_tgs; ++g) {
                buildRandomCycle(arr, g * ring_stride_words, nodes, 128, 100 + g);
            }
            par[0] = ring_stride_words;
            par[1] = nodes * 3u;
            par[3] = 0; // no TG touch
            double ns = measureDiffNs(queue, pMultiTG, array, out, params, par, 30000, num_tgs, 32, 16);
            std::printf("%u,%zu,%zu,%.2f\n", num_tgs, ws_kb, ws_kb * num_tgs, ns);
        }
    }

    // =========================================================================
    // EXP 3: Threadgroup Memory vs 192 KB Cache (Does TG memory shrink L1?!)
    // Test BOTH: (A) 1 TG with 0..32 KB TG mem (touched vs untouched)
    //            (B) 40 TGs (4 TGs/core!) each holding 0, 8, 16, 32 KB live TG mem!
    // =========================================================================
    std::printf("\n=== EXP 3A: 1 TG with Threadgroup Memory (0..32 KB, untouched vs touched) ===\n");
    std::printf("tg_kb,touched,ws_kb,ns_per_load\n");
    for (size_t tg_kb : {0, 8, 16, 24, 32}) {
        for (int touched : {0, 1}) {
            if (tg_kb == 0 && touched == 1) continue;
            for (size_t ws_kb : {128, 152, 160, 168, 176, 184, 192, 200, 208, 224}) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycle(arr, 0, nodes, 128);
                par[0] = ring_stride_words;
                par[1] = nodes * 3u;
                par[3] = touched ? static_cast<uint32_t>((tg_kb * 1024ull) / 4) : 0u;
                const size_t alloc_bytes = (tg_kb == 0) ? 16ull : (tg_kb * 1024ull);
                double ns = measureDiffNs(queue, pMultiTG, array, out, params, par, 40000, 1, 32, alloc_bytes);
                std::printf("%zu,%d,%zu,%.2f\n", tg_kb, touched, ws_kb, ns);
            }
        }
    }

    std::printf("\n=== EXP 3B: 40 TGs (4 TGs/core) with Live TG Memory (0, 8, 16, 32 KB/TG) ===\n");
    std::printf("tg_kb_per_tg,touched,ws_kb_per_tg,ns_per_load\n");
    for (size_t tg_kb : {0, 16, 32}) {
        for (int touched : {0, 1}) {
            if (tg_kb == 0 && touched == 1) continue;
            for (size_t ws_kb : {16, 32, 48, 64, 96}) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                for (uint32_t g = 0; g < 40; ++g) {
                    buildRandomCycle(arr, g * ring_stride_words, nodes, 128, 200 + g);
                }
                par[0] = ring_stride_words;
                par[1] = nodes * 3u;
                par[3] = touched ? static_cast<uint32_t>((tg_kb * 1024ull) / 4) : 0u;
                const size_t alloc_bytes = (tg_kb == 0) ? 16ull : (tg_kb * 1024ull);
                double ns = measureDiffNs(queue, pMultiTG, array, out, params, par, 25000, 40, 32, alloc_bytes);
                std::printf("%zu,%d,%zu,%.2f\n", tg_kb, touched, ws_kb, ns);
            }
        }
    }

    // =========================================================================
    // EXP 4: Register Pressure (VGPRs) vs 192 KB Cache!
    // Check live regs (mode 1), untaken branch (mode 2), dead-before-chase (mode 3)
    // =========================================================================
    std::printf("\n=== EXP 4: Live Registers vs 192 KB Cache (1 TG, up to maxThreads) ===\n");
    std::printf("kernel,warps,mode,ws_kb,ns_per_load\n");
    struct RegCfg { const char* name; MTL::ComputePipelineState* pipe; };
    std::vector<RegCfg> reg_cfgs = {
        {"regs32", pReg32}, {"regs64", pReg64}, {"regs96", pReg96}, {"regs120", pReg120}
    };
    for (auto& rc : reg_cfgs) {
        if (!rc.pipe) continue;
        const uint32_t max_threads = static_cast<uint32_t>(rc.pipe->maxTotalThreadsPerThreadgroup());
        const uint32_t max_warps = max_threads / 32u;
        for (uint32_t mode : {0u, 1u, 2u, 3u}) {
            for (size_t ws_kb : {64, 96, 128, 160, 192, 224}) {
                const uint32_t nodes = static_cast<uint32_t>((ws_kb * 1024ull) / 128);
                buildRandomCycle(arr, 0, nodes, 128);
                par[0] = 0; par[1] = nodes * 3u; par[3] = mode; par[4] = max_warps;
                double ns = measureDiffNs(queue, rc.pipe, array, out, params, par, 30000, 1, max_threads);
                std::printf("%s,%u,%u,%zu,%.2f\n", rc.name, max_warps, mode, ws_kb, ns);
            }
        }
    }

    // =========================================================================
    // EXP 5: Thread-Private (Stack) Scaling with Active Lanes (1, 4, 16, 32 lanes in 1 warp!)
    // =========================================================================
    std::printf("\n=== EXP 5: Thread-Private Stack Latency vs Active Lanes (1 warp) ===\n");
    std::printf("active_lanes,kb_per_lane,total_kb,ns_per_load\n");
    for (uint32_t lanes : {1u, 4u, 8u, 16u, 32u}) {
        for (size_t kb : {1, 2, 4, 8, 12, 16, 32, 64}) {
            const uint32_t nodes = static_cast<uint32_t>((kb * 1024ull) / 128);
            buildRandomCycle(arr, 0, nodes, 128);
            par[0] = static_cast<uint32_t>((kb * 1024ull) / 4);
            par[1] = nodes * 3u;
            par[3] = lanes;
            double ns = measureDiffNs(queue, pStack, array, out, params, par, 30000, 1, 32);
            std::printf("%u,%zu,%zu,%.2f\n", lanes, kb, kb * lanes, ns);
        }
    }

    array->release();
    out->release();
    params->release();
    for (auto* p : {pDevRW, pConst, pTG, pMultiTG, pReg32, pReg64, pReg96, pReg120, pStack}) {
        if (p) p->release();
    }
    lib->release();
    queue->release();
    dev->release();
    return 0;
}
