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
        for (uint32_t i = 0; i < nodes_per_chunk; ++i) {
            addrs.push_back(b + i * stride_words);
        }
    }
    std::mt19937 rng(seed);
    std::shuffle(addrs.begin() + 1, addrs.end(), rng);
    for (size_t i = 0; i < addrs.size(); ++i) {
        arr[addrs[i]] = addrs[(i + 1) % addrs.size()];
    }
}

double runK(MTL::CommandQueue* q, MTL::ComputePipelineState* p,
            MTL::Buffer* b0, MTL::Buffer* b1, MTL::Buffer* b2,
            uint32_t threads_per_tg, size_t tg_bytes = 0) {
    MTL::CommandBuffer* cb = q->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(p);
    enc->setBuffer(b0, 0, 0);
    enc->setBuffer(b1, 0, 1);
    enc->setBuffer(b2, 0, 2);
    if (tg_bytes > 0) enc->setThreadgroupMemoryLength(tg_bytes, 0);
    enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(threads_per_tg, 1, 1));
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
              uint32_t* par, uint32_t n1, uint32_t threads_per_tg, size_t tg_bytes = 0) {
    par[2] = n1;
    runK(q, p, b0, b1, b2, threads_per_tg, tg_bytes);
    std::vector<double> v;
    for (int t = 0; t < 3; ++t) {
        par[2] = n1;
        double t1 = runK(q, p, b0, b1, b2, threads_per_tg, tg_bytes);
        par[2] = n1 * 2u;
        double t2 = runK(q, p, b0, b1, b2, threads_per_tg, tg_bytes);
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
    NS::String* path = NS::String::string("build/m4_slice_map.metallib", NS::ASCIIStringEncoding);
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
    auto* p1 = makeP("chase_1thr_arb");
    auto* p2 = makeP("chase_slice_with_tg_and_vgpr64");

    MTL::Buffer* array  = dev->newBuffer(kBufferBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* out    = dev->newBuffer(4096 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer* params = dev->newBuffer(16 * sizeof(uint32_t), MTL::ResourceStorageModeShared);
    auto* arr = static_cast<uint32_t*>(array->contents());
    auto* par = static_cast<uint32_t*>(params->contents());

    // Warmup
    buildMultiChunkCycle(arr, {0}, 512);
    par[0] = 0; par[1] = 2000; par[2] = 100000;
    for (int i = 0; i < 4; ++i) runK(q, p1, array, out, params, 1);

    // EXP 1: 1 SINGLE THREAD chasing TWO 192 KB chunks: chunk0 at 0 KB, chunk1 at offset_kb!
    // If chunk0 and chunk1 hit DIFFERENT cache slices -> ~44 ns (384 KB fits in 1 thread!!)!
    // If SAME cache slice -> ~82 ns!
    std::printf("=== EXP 1: 1-Thread Two-Chunk (192 KB + 192 KB = 384 KB) Slice Map ===\n");
    std::printf("chunk1_offset_kb,ns_per_load\n");
    for (uint32_t off_kb : {192u, 256u, 384u, 512u, 768u, 1024u, 1280u, 1536u, 1792u, 2048u, 2560u, 3072u, 3584u, 4096u, 5120u, 6144u, 8192u}) {
        buildMultiChunkCycle(arr, {0u, off_kb * 256u}, 1536, 32);
        par[0] = 0; par[1] = 3072 * 3u;
        double ns = diffNs(q, p1, array, out, params, par, 30000, 1);
        std::printf("%u,%.2f\n", off_kb, ns);
    }

    // EXP 2: Fine 64 KB offset scan from 192 KB to 2048 KB with 192 KB + 192 KB!
    // Also test 128 KB + 128 KB = 256 KB at offsets 128..1024 KB!
    std::printf("\n=== EXP 2: 1-Thread (128 KB + 128 KB = 256 KB) Fine Offset Scan ===\n");
    std::printf("chunk1_offset_kb,ns_per_load\n");
    for (uint32_t off_kb = 128; off_kb <= 2048; off_kb += 128) {
        buildMultiChunkCycle(arr, {0u, off_kb * 256u}, 1024, 32);
        par[0] = 0; par[1] = 2048 * 3u;
        double ns = diffNs(q, p1, array, out, params, par, 30000, 1);
        std::printf("%u,%.2f\n", off_kb, ns);
    }

    // EXP 3: Try 3 chunks and 4 chunks of 192 KB at 0, 1024, 2048, 3072 KB (up to 768 KB in 1 thread!)
    std::printf("\n=== EXP 3: 1-Thread Multi-Chunk (192 KB each) at 0, 1MB, 2MB, 3MB ===\n");
    for (auto cfg : std::vector<std::pair<const char*, std::vector<uint32_t>>>{
        {"0MB",                 {0}},
        {"0MB+1MB",             {0, 1024}},
        {"0MB+2MB",             {0, 2048}},
        {"1MB+2MB",             {1024, 2048}},
        {"0MB+3MB",             {0, 3072}},
        {"0MB+1MB+2MB",         {0, 1024, 2048}},
        {"0MB+1MB+2MB+3MB",     {0, 1024, 2048, 3072}},
    }) {
        std::vector<uint32_t> bases;
        for (uint32_t kb : cfg.second) bases.push_back(kb * 256u);
        buildMultiChunkCycle(arr, bases, 1536, 32);
        par[0] = bases[0]; par[1] = static_cast<uint32_t>(bases.size() * 1536 * 3u);
        double ns = diffNs(q, p1, array, out, params, par, 30000, 1);
        std::printf("%-18s total_kb=%zu  ns=%.2f\n", cfg.first, bases.size() * 192, ns);
    }

    // EXP 4: Does touching 32 KB TG or 248 KB VGPRs shrink 0MB, 1MB, or BOTH?!
    std::printf("\n=== EXP 4: TG (32 KB) and VGPR64 (31w = 248 KB) Impact on 0MB vs 1MB Chunks ===\n");
    for (uint32_t base_kb : {0u, 1024u, 2048u}) {
        for (auto cfg : std::vector<std::tuple<const char*, uint32_t, uint32_t, uint32_t>>{
            {"baseline", 0, 0, 192},
            {"tg32_160", 8192, 0, 160},
            {"tg32_192", 8192, 0, 192},
            {"vgpr64_64", 0, 31, 64},
            {"vgpr64_128", 0, 31, 128},
            {"vgpr64_192", 0, 31, 192},
        }) {
            uint32_t ws = std::get<3>(cfg);
            uint32_t nodes = (ws * 1024u) / 128u;
            buildMultiChunkCycle(arr, {base_kb * 256u}, nodes, 32);
            par[0] = base_kb * 256u; par[1] = nodes * 3u;
            par[3] = std::get<1>(cfg); par[4] = std::get<2>(cfg);
            double ns = diffNs(q, p2, array, out, params, par, 25000, 1024, 32768);
            std::printf("base=%4uKB  %-11s  ws=%3uKB  ns=%.2f\n", base_kb, std::get<0>(cfg), ws, ns);
        }
    }

    array->release(); out->release(); params->release();
    p1->release(); p2->release(); lib->release(); q->release(); dev->release();
    return 0;
}
