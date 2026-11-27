#include "agx_timer.h"

using namespace metal;

// Pure 1-thread pointer-chase kernel (0 threadgroup memory, minimal registers!)
// Uses Metal hardware GPUStartTime / GPUEndTime on host, so ZERO counter warps needed!
kernel void chase_1thread(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=base, [1]=warm_steps, [2]=meas_steps
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint idx = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) {
        idx = array[idx];
    }
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) {
        idx = array[idx];
        acc ^= idx;
    }
    out[0] = idx ^ acc;
}

// Software-timed pointer-chase kernel with configurable threadgroup size (2..32 warps)
// Used to test if L1 capacity changes with number of warps in the threadgroup!
kernel void chase_timed(
    device const uint* array        [[buffer(0)]],
    device uint* result             [[buffer(1)]],
    constant uint* params           [[buffer(2)]], // [0]=base, [1]=nodes, [2]=samples, [3]=chain_len, [4]=counter_warps
    threadgroup atomic_uint* timer  [[threadgroup(0)]],
    threadgroup atomic_uint* stop   [[threadgroup(1)]],
    uint index                      [[thread_position_in_grid]]
) {
    if (index == 0u) {
        agx::resetTimer(timer, stop);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (index == 0u) {
        uint idx = params[0];
        const uint nodes = params[1];
        const uint samples = params[2];
        const uint chain_len = params[3];

        const uint warm = nodes * 2u;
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
        result[samples] = idx;
        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, params[4])) {
        agx::runCounter(timer, stop);
    }
}
