#include "agx_timer.h"

using namespace metal;

constant uint kLineStrideWords = 16; // 64-byte lines / 4-byte words

// params: tier, base_word, samples, l1_lines, memory_lines, line_stride,
//         counter_warps
// tier 0: warm line; tier 1: warm then walk l1_lines;
// tier 2: warm then walk memory_lines.
kernel void cache_primitive(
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
        const uint tier = params[0];
        const uint base = params[1];
        const uint samples = params[2];
        const uint l1_lines = params[3];
        const uint memory_lines = params[4];
        const uint line_stride = params[5];
        uint sink = array[0]; // Warm the initial translation.

        for (uint sample = 0u; sample < samples; ++sample) {
            // base and base+2 share one 64-byte line but are different words.
            sink ^= array[base];

            if (tier == 1u) {
                for (uint way = 1u; way <= l1_lines; ++way) {
                    sink ^= array[base + kLineStrideWords * way * line_stride];
                }
            } else if (tier == 2u) {
                for (uint way = 1u; way <= memory_lines; ++way) {
                    sink ^= array[base + kLineStrideWords * way * line_stride];
                }
            }

            // Depend on sink so the warm/eviction loads complete before the
            // measured window starts. The host zero-initializes the read-only
            // array, so this dependent RMW and endRead both add zero.
            const uint start = agx::endRead(timer, sink);
            const uint value = array[base + 2u];
            const uint end = agx::endRead(timer, value);
            result[sample] = end - start;
        }

        // Keep all warm and eviction loads live without adding them to samples.
        result[samples] = sink;
        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, params[6])) {
        agx::runCounter(timer, stop);
    }
}
