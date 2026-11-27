#include "agx_timer.h"

using namespace metal;

// params: counter_warps, worker_iterations
// result: start_ticks, end_ticks, spin_sink
kernel void counter(
    device uint* result             [[buffer(0)]],
    constant uint* params           [[buffer(1)]],
    threadgroup atomic_uint* timer  [[threadgroup(0)]],
    threadgroup atomic_uint* stop   [[threadgroup(1)]],
    uint index                      [[thread_position_in_grid]]
) {
    if (index == 0u) {
        agx::resetTimer(timer, stop);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (index == 0u) {
        const uint start = atomic_load_explicit(timer, memory_order_relaxed);
        const uint sink = agx::lcgSpin(params[1], 0x9e3779b9u);
        const uint end = agx::endRead(timer, sink);
        result[0] = start;
        result[1] = end;
        result[2] = sink;
        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, params[0])) {
        agx::runCounter(timer, stop);
    }
}
