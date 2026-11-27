#include "metal_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

double runK(MTL::CommandQueue* q, MTL::ComputePipelineState* p,
            MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
            uint32_t ntgs, uint32_t thr, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = q->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(p);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    if (b2) enc->setBuffer(b2, 0, 2);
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

double diffNs(MTL::CommandQueue* q, MTL::ComputePipelineState* p,
              MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
              uint32_t* par, uint32_t n1, uint32_t thr, size_t tg_bytes = 0) {
    par[2] = n1;
    runK(q, p, b0, b1, b2, 1, thr, tg_bytes);
    std::vector<double> v;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runK(q, p, b0, b1, b2, 1, thr, tg_bytes);
        par[2] = n1 * 2u;
        double t2 = runK(q, p, b0, b1, b2, 1, thr, tg_bytes);
        v.push_back((t2 - t1) / double(n1));
    }
    std::sort(v.begin(), v.end());
    return v[1];
}

} // namespace

int main() {
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* q = dev->newCommandQueue();
    NS::Error* err = nullptr;
    NS::String* path = NS::String::string("build/m4_final_verify.metallib", NS::ASCIIStringEncoding);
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
    auto* pTG     = makeP("dual_slice_tg_test");
    auto* pV64    = makeP("dual_slice_vgpr64_test");
    auto* pSpill  = makeP("trigger_massive_spill");

    MTL::Buffer* array  = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out    = dev->newBuffer(1024 * 1024 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    std::printf("Buffer GPU virtual address: 0x%llx\n",
                static_cast<unsigned long long>(array->gpuAddress()));

    // Warmup
    buildMultiChunkCycle(arr, {0}, 512);
    par[0] = 0; par[1] = 2000; par[2] = 100000; par[3] = 0;
    for (int i = 0; i < 4; ++i) runK(q, pTG, array, out, params, 1, 32, 32768);

    // 1. Test 0MB + 1MB (BOTH slices simultaneously!) with 0 KB vs 32 KB touched TG!
    std::printf("\n=== 1: Dual-Slice (0MB + 1MB) with 0 KB vs 32 KB Touched TG ===\n");
    for (uint32_t tg_kb : {0u, 32u}) {
        for (uint32_t per_slice_kb : {128u, 152u, 160u, 168u, 176u, 184u, 192u, 200u}) {
            uint32_t nodes = (per_slice_kb * 1024u) / 128u;
            // Single slice 0MB
            buildMultiChunkCycle(arr, {0u}, nodes, 32);
            par[0] = 0; par[1] = nodes * 3u; par[3] = tg_kb * 256u;
            double ns0 = diffNs(q, pTG, array, out, params, par, 25000, 32, 32768);
            // Single slice 1MB
            buildMultiChunkCycle(arr, {1024u * 256u}, nodes, 32);
            par[0] = 1024u * 256u; par[1] = nodes * 3u; par[3] = tg_kb * 256u;
            double ns1 = diffNs(q, pTG, array, out, params, par, 25000, 32, 32768);
            // BOTH 0MB + 1MB simultaneously (total = 2 * per_slice_kb!)
            buildMultiChunkCycle(arr, {0u, 1024u * 256u}, nodes, 32);
            par[0] = 0; par[1] = nodes * 6u; par[3] = tg_kb * 256u;
            double ns01 = diffNs(q, pTG, array, out, params, par, 25000, 32, 32768);
            std::printf("tg=%2uKB per_slice=%3uKB (tot=%3uKB): 0MB=%.2f  1MB=%.2f  0MB+1MB=%.2f\n",
                        tg_kb, per_slice_kb, per_slice_kb * 2u, ns0, ns1, ns01);
        }
    }

    // 2. Test 0MB + 1MB (BOTH slices simultaneously!) with 32 warps of vgpr_64 (256 KB VGPRs!)
    std::printf("\n=== 2: Dual-Slice (0MB + 1MB) with 32 warps of VGPR64 (256 KB VGPRs) ===\n");
    for (uint32_t per_slice_kb : {32u, 48u, 64u, 72u, 80u, 96u, 128u, 160u, 192u}) {
        uint32_t nodes = (per_slice_kb * 1024u) / 128u;
        buildMultiChunkCycle(arr, {0u}, nodes, 32);
        par[0] = 0; par[1] = nodes * 3u;
        double ns0 = diffNs(q, pV64, array, out, params, par, 25000, 1024);

        buildMultiChunkCycle(arr, {1024u * 256u}, nodes, 32);
        par[0] = 1024u * 256u; par[1] = nodes * 3u;
        double ns1 = diffNs(q, pV64, array, out, params, par, 25000, 1024);

        buildMultiChunkCycle(arr, {0u, 1024u * 256u}, nodes, 32);
        par[0] = 0; par[1] = nodes * 6u;
        double ns01 = diffNs(q, pV64, array, out, params, par, 25000, 1024);
        std::printf("vgpr64 per_slice=%3uKB (tot=%3uKB): 0MB=%.2f  1MB=%.2f  0MB+1MB=%.2f\n",
                    per_slice_kb, per_slice_kb * 2u, ns0, ns1, ns01);
    }

    // 3. Print GPU addresses of 16 sequential 512 KB blocks to see exact address hash!
    std::printf("\n=== 3: Exact GPU VA -> Slice Hash (128 KB + 128 KB vs 0MB, 512 KB steps) ===\n");
    const uint64_t gpu_base = array->gpuAddress();
    for (uint32_t b = 0; b < 16; ++b) {
        const uint32_t off_kb = b * 512u;
        buildMultiChunkCycle(arr, {0u, off_kb * 256u}, 1024, 32);
        par[0] = 0; par[1] = 2048 * 3u; par[3] = 0;
        double ns = (b == 0) ? 44.04 : diffNs(q, pTG, array, out, params, par, 20000, 32, 16);
        const uint64_t va = gpu_base + static_cast<uint64_t>(off_kb) * 1024ull;
        std::printf("blk=%2u off=%4uKB gpuVA=0x%llx bits[23:19]=0x%02llx ns=%.2f -> %s\n",
                    b, off_kb, static_cast<unsigned long long>(va),
                    static_cast<unsigned long long>((va >> 19) & 0x1full),
                    ns, (ns < 52.0 ? "SLICE_1(diff)" : "SLICE_0(same)"));
    }

    // 4. Trigger massive spill (100 TGs x 1024 threads x 64 KB/thr = 6.4 GB virtual stack!)
    std::printf("\n=== 4: Massive Spill Trigger (for IOReport Spill Buffer telemetry) ===\n");
    par[0] = 16384; par[1] = 2;
    double ms = runK(q, pSpill, out, params, nullptr, 100, 1024) / 1e6;
    std::printf("trigger_massive_spill (100 TGs x 1024 thr x 64 KB): %.2f ms\n", ms);

    array->release(); out->release(); params->release();
    pTG->release(); pV64->release(); pSpill->release();
    lib->release(); q->release(); dev->release();
    return 0;
}
