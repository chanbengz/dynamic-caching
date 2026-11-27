#include "agx_timer.h"

using namespace metal;

// 1) Baseline empty window (0 loads) vs single start-dependent load after walking N lines
//    of stride S bytes, OR walking a randomized pointer-chase ring!
// params:
//   0: mode (0 = empty, 1 = sequential walk + single timed load,
//            2 = pointer-chase walk of N nodes + single timed load of node 0,
//            3 = chained timed loads: time K dependent pointer-chase steps inside window!)
//   1: base_word
//   2: samples
//   3: walk_steps (lines or nodes)
//   4: stride_words (for mode 1)
//   5: chain_len (for mode 3: number of dependent loads timed)
//   6: counter_warps
kernel void probe_cache_hierarchy(
    device uint* array              [[buffer(0)]],
    device uint* result             [[buffer(1)]],
    constant uint* params           [[buffer(2)]],
    threadgroup atomic_uint* timer  [[threadgroup(0)]],
    threadgroup atomic_uint* stop   [[threadgroup(1)]],
    uint index                      [[thread_position_in_grid]]
) {
    if (index == 0u) {
        agx::resetTimer(timer, stop);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (index == 0u) {
        const uint mode         = params[0];
        const uint base         = params[1];
        const uint samples      = params[2];
        const uint walk_steps   = params[3];
        const uint stride_words = params[4];
        const uint chain_len    = params[5];

        uint sink = array[0];

        if (mode == 0u) {
            // Empty window baseline (measures back-to-back atomic_fetch_add overhead)
            for (uint s = 0u; s < samples; ++s) {
                const uint start = agx::endRead(timer, sink);
                const uint end = agx::endRead(timer, start & 0x80000000u);
                result[s] = end - start;
                sink ^= (start & 1u);
            }
        } else if (mode == 1u) {
            // Single-access Prime + Sequential Walk + Start-Dependent Probe
            // array is initialized to 0, so (start >> 31) is always 0 (for <2^31 ticks)
            // yet creates a true hardware data dependency from `start` -> `load addr` -> `end`!
            for (uint s = 0u; s < samples; ++s) {
                // Prime target line
                sink ^= array[base];
                // Eviction walk
                for (uint i = 1u; i <= walk_steps; ++i) {
                    sink ^= array[base + i * stride_words];
                }
                // Serialize walk completion into start
                const uint start = agx::endRead(timer, sink);
                // True data dependency on `start`: compiler/HW cannot issue load before `start` returns!
                const uint dep_idx = base + 2u + (start >> 31);
                const uint val = array[dep_idx];
                const uint end = agx::endRead(timer, val);
                result[s] = end - start;
                sink ^= val;
            }
        } else if (mode == 2u) {
            // Pointer-chase eviction walk (defeats hardware stride prefetchers!)
            // array[idx] holds the next word index in a cyclic permutation of `walk_steps` lines.
            // Target is at word `base` (node 0), and we probe `base + 2` (same line, holds 0).
            for (uint s = 0u; s < samples; ++s) {
                uint idx = base;
                for (uint i = 0u; i < walk_steps; ++i) {
                    idx = array[idx];
                }
                // Force idx back into sink (all indices < 2^31)
                const uint start = agx::endRead(timer, idx & 0x80000000u);
                // Dependent probe of base + 2 (which is 0, while array[base] was warmed at step 0)
                // Wait: at step 0, we loaded array[base]. Then walk_steps-1 other lines!
                const uint dep_idx = base + 2u + ((start ^ idx) >> 31);
                const uint val = array[dep_idx];
                const uint end = agx::endRead(timer, val);
                result[s] = end - start;
                sink ^= val ^ idx;
            }
        } else if (mode == 3u) {
            // Pointer-chase latency measurement: warm the ring first, then time `chain_len`
            // dependent pointer-chase loads inside [start, end]!
            // This gives ultra-precise per-load latency in ticks & ns!
            uint idx = base;
            // Warmup pass over the ring (2 full passes)
            const uint warm = walk_steps * 2u;
            for (uint i = 0u; i < warm; ++i) {
                idx = array[idx];
            }
            for (uint s = 0u; s < samples; ++s) {
                const uint start = agx::endRead(timer, idx & 0x80000000u);
                uint cur = idx + (start >> 31);
                for (uint k = 0u; k < chain_len; ++k) {
                    cur = array[cur];
                }
                const uint end = agx::endRead(timer, cur & 0x80000000u);
                result[s] = end - start;
                idx = cur;
            }
            sink ^= idx;
        }

        result[samples] = sink;
        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, params[6])) {
        agx::runCounter(timer, stop);
    }
}
