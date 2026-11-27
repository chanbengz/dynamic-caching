#pragma once

#include <metal_stdlib>

namespace agx {

using namespace metal;

inline void resetTimer(threadgroup atomic_uint* timer,
                       threadgroup atomic_uint* stop) {
    atomic_store_explicit(timer, 0u, memory_order_relaxed);
    atomic_store_explicit(stop, 0u, memory_order_relaxed);
}

// Thread 0 is the worker. Lane 0 of warps 1..warps advances the shared timer.
inline bool isCounterThread(uint index, uint warps) {
    const uint lane = index & 31u;
    const uint warp = index >> 5;
    return lane == 0u && warp >= 1u && warp <= warps;
}

inline void runCounter(threadgroup atomic_uint* timer,
                       threadgroup atomic_uint* stop) {
    // Poll on every iteration. Burst polling can delay observation of stop.
    while (atomic_load_explicit(stop, memory_order_relaxed) == 0u) {
        atomic_fetch_add_explicit(timer, 1u, memory_order_relaxed);
    }
}

inline uint endRead(threadgroup atomic_uint* timer, uint dependent) {
    // The data-dependent RMW prevents this timer operation from issuing before
    // the probed value arrives. For cache data below 2^31, it adds zero.
    return atomic_fetch_add_explicit(timer, dependent >> 31,
                                     memory_order_relaxed);
}

inline uint lcgSpin(uint iterations, uint seed) {
    uint value = seed;
    for (uint i = 0u; i < iterations; ++i) {
        value = value * 1664525u + 1013904223u;
    }
    return value;
}

} // namespace agx
