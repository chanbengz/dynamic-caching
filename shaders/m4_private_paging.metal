#include "agx_timer.h"

using namespace metal;

// =========================================================================
// Kernel 1: Single-access AGX-timed Cold Read / Cold Write / Warm Read / Warm Write
//           across a 64 KB thread-private stack array (priv[16384])!
//
// params:
//   0: mode
//      0 = cold WRITE sweep: time priv[i * stride] = val (first touch!)
//      1 = cold READ sweep (unwritten! tests translate-no-map!)
//      2 = cold WRITE then immediate WARM READ of same offset (2 samples/step: [2*s]=write, [2*s+1]=read)
//      3 = cold WRITE sweep, THEN warm WRITE sweep (2nd pass)
//      4 = cold WRITE priv[0] only, then cold READ sweep of priv[i*stride] (sector VA-msk probe!)
//      5 = multi-lane check: lane 0 writes priv[i*stride], then lane 1 writes priv[i*stride] (timed!)
//   1: num_steps (max 1024)
//   2: stride_words
//   3: counter_warps
//   4: base_offset_words
// =========================================================================
kernel void probe_stack_paging(
    device uint* out                [[buffer(0)]],
    constant uint* params           [[buffer(1)]],
    device uint* scratch_in         [[buffer(2)]],
    threadgroup atomic_uint* timer  [[threadgroup(0)]],
    threadgroup atomic_uint* stop   [[threadgroup(1)]],
    uint index                      [[thread_position_in_grid]]
) {
    // 16384 words = 64 KB per thread (2 MB per 32-lane warp!)
    thread uint priv[16384];

    if (index == 0u) {
        agx::resetTimer(timer, stop);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mode        = params[0];
    const uint num_steps   = params[1];
    const uint stride      = params[2];
    const uint warps       = params[3];
    const uint base_off    = params[4];

    if (index == 0u) {
        uint sink = scratch_in[0]; // 0

        if (mode == 0u) {
            // Cold first-time WRITE sweep across priv[]
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start = agx::endRead(timer, sink & 0x80000000u);
                const uint val = (start & 0x7fffffffu) ^ s ^ 0x55aa55u;
                // True data dep: off depends on start>>31 (always 0)
                const uint dep_off = off + (start >> 31);
                priv[dep_off] = val;
                // Read back to force store completion / serialization? Wait: test WITHOUT readback first,
                // and in mode 2 we test WITH readback! Actually store alone might be buffered in store buffer!
                // Wait: let's add a fence or dependent load in mode 2, and keep mode 0 pure store!
                const uint end = agx::endRead(timer, (val >> 31) & 0u);
                out[s] = end - start;
                sink ^= (end & 1u);
            }
            // Keep all writes live so compiler CANNOT eliminate priv[] stores!
            uint chk = 0u;
            for (uint s = 0u; s < num_steps; ++s) {
                chk ^= priv[base_off + s * stride];
            }
            out[num_steps] = chk ^ sink;
        } else if (mode == 1u) {
            // Cold READ of UNWRITTEN priv[]! (Need runtime-gated write so compiler doesn't treat as undef!)
            if (scratch_in[1] == 0xdeadbeefu) {
                for (uint i = 0u; i < 16384u; ++i) priv[i] = i;
            }
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start = agx::endRead(timer, sink & 0x80000000u);
                const uint dep_off = off + (start >> 31);
                const uint val = priv[dep_off];
                const uint end = agx::endRead(timer, val & 0x80000000u);
                out[s] = end - start;
                sink ^= val;
            }
            out[num_steps] = sink;
        } else if (mode == 2u) {
            // Cold WRITE + dependent READBACK (forces the store+allocation to COMPLETE before endRead!)
            // Also time a SECOND read right after to compare Cold Write+Read vs Warm Read!
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start1 = agx::endRead(timer, sink & 0x80000000u);
                const uint dep_off = off + (start1 >> 31);
                priv[dep_off] = s + 1u;
                // Force readback of same word through volatile-like runtime index
                const uint rb = priv[dep_off + (scratch_in[0] & 1u)];
                const uint end1 = agx::endRead(timer, rb & 0x80000000u);
                out[s * 2u] = end1 - start1;

                // Second (warm) read of same word
                const uint start2 = agx::endRead(timer, rb & 0x80000000u);
                const uint rb2 = priv[dep_off + (start2 >> 31)];
                const uint end2 = agx::endRead(timer, rb2 & 0x80000000u);
                out[s * 2u + 1u] = end2 - start2;
                sink ^= rb ^ rb2;
            }
            out[num_steps * 2u] = sink;
        } else if (mode == 3u) {
            // Pass 1: Cold write+readback; Pass 2: Warm write+readback!
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start = agx::endRead(timer, sink & 0x80000000u);
                const uint dep_off = off + (start >> 31);
                priv[dep_off] = s + 1u;
                const uint rb = priv[dep_off + (scratch_in[0] & 1u)];
                const uint end = agx::endRead(timer, rb & 0x80000000u);
                out[s] = end - start;
                sink ^= rb;
            }
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start = agx::endRead(timer, sink & 0x80000000u);
                const uint dep_off = off + (start >> 31);
                priv[dep_off] = s + 10000u;
                const uint rb = priv[dep_off + (scratch_in[0] & 1u)];
                const uint end = agx::endRead(timer, rb & 0x80000000u);
                out[num_steps + s] = end - start;
                sink ^= rb;
            }
            out[num_steps * 2u] = sink;
        } else if (mode == 4u) {
            // Sector VA-msk probe: write priv[0], then read priv[0], priv[1], ..., priv[num_steps-1]
            if (scratch_in[1] == 0xdeadbeefu) {
                for (uint i = 0u; i < 16384u; ++i) priv[i] = i;
            }
            priv[0] = 0x1234u;
            sink ^= priv[0];
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                const uint start = agx::endRead(timer, sink & 0x80000000u);
                const uint dep_off = off + (start >> 31);
                const uint val = priv[dep_off];
                const uint end = agx::endRead(timer, val & 0x80000000u);
                out[s] = end - start;
                sink ^= val;
            }
            out[num_steps] = sink;
        } else if (mode == 5u) {
            // Cold read of UNWRITTEN priv[off], THEN cold write+read of priv[off], THEN warm read!
            if (scratch_in[1] == 0xdeadbeefu) {
                for (uint i = 0u; i < 16384u; ++i) priv[i] = i;
            }
            for (uint s = 0u; s < num_steps; ++s) {
                const uint off = base_off + s * stride;
                // 1) Cold read (unwritten!)
                const uint st0 = agx::endRead(timer, sink & 0x80000000u);
                const uint v0 = priv[off + (st0 >> 31)];
                const uint en0 = agx::endRead(timer, v0 & 0x80000000u);
                out[s * 3u + 0u] = en0 - st0;

                // 2) Cold write + readback
                const uint st1 = agx::endRead(timer, v0 & 0x80000000u);
                const uint dep = off + (st1 >> 31);
                priv[dep] = s + 7u;
                const uint v1 = priv[dep + (scratch_in[0] & 1u)];
                const uint en1 = agx::endRead(timer, v1 & 0x80000000u);
                out[s * 3u + 1u] = en1 - st1;

                // 3) Warm read (now written!)
                const uint st2 = agx::endRead(timer, v1 & 0x80000000u);
                const uint v2 = priv[off + (st2 >> 31)];
                const uint en2 = agx::endRead(timer, v2 & 0x80000000u);
                out[s * 3u + 2u] = en2 - st2;
                sink ^= v0 ^ v1 ^ v2;
            }
            out[num_steps * 3u] = sink;
        }

        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, warps)) {
        agx::runCounter(timer, stop);
    }
}

// =========================================================================
// Kernel 2: Cold Read vs Cold Write vs Warm Read across 32 KB Threadgroup Memory!
// =========================================================================
kernel void probe_tg_paging(
    device uint* out                [[buffer(0)]],
    constant uint* params           [[buffer(1)]], // [0]=num_steps, [1]=stride_words, [2]=warps
    device uint* scratch_in         [[buffer(2)]],
    threadgroup atomic_uint* timer  [[threadgroup(0)]],
    threadgroup atomic_uint* stop   [[threadgroup(1)]],
    threadgroup uint* tg            [[threadgroup(2)]],
    uint index                      [[thread_position_in_grid]]
) {
    if (index == 0u) {
        agx::resetTimer(timer, stop);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (index == 0u) {
        const uint num_steps = params[0];
        const uint stride    = params[1];
        uint sink = scratch_in[0];

        for (uint s = 0u; s < num_steps; ++s) {
            const uint off = s * stride;
            // 1) Cold read of unwritten TG
            const uint st0 = agx::endRead(timer, sink & 0x80000000u);
            const uint v0 = tg[off + (st0 >> 31)];
            const uint en0 = agx::endRead(timer, v0 & 0x80000000u);
            out[s * 3u + 0u] = en0 - st0;

            // 2) Cold write + readback of TG
            const uint st1 = agx::endRead(timer, v0 & 0x80000000u);
            const uint dep = off + (st1 >> 31);
            tg[dep] = s + 11u;
            const uint v1 = tg[dep + (scratch_in[0] & 1u)];
            const uint en1 = agx::endRead(timer, v1 & 0x80000000u);
            out[s * 3u + 1u] = en1 - st1;

            // 3) Warm read of TG
            const uint st2 = agx::endRead(timer, v1 & 0x80000000u);
            const uint v2 = tg[off + (st2 >> 31)];
            const uint en2 = agx::endRead(timer, v2 & 0x80000000u);
            out[s * 3u + 2u] = en2 - st2;
            sink ^= v0 ^ v1 ^ v2;
        }
        out[num_steps * 3u] = sink;
        atomic_store_explicit(stop, 1u, memory_order_relaxed);
    } else if (agx::isCounterThread(index, params[2])) {
        agx::runCounter(timer, stop);
    }
}

// =========================================================================
// Kernel 3: Solve the sw=32 vs sw=33 Stack Mystery!
// Sparse init (ONLY write the n nodes in the cycle!) vs Dense init (write 0..n*sw-1)
// Also checks if priv[] is lane-interleaved or contiguous per lane!
// =========================================================================
kernel void stack_mystery_solver(
    device const uint* node_offs [[buffer(0)]], // list of n offsets to initialize
    device const uint* node_next [[buffer(1)]], // corresponding next offsets
    device uint* out             [[buffer(2)]],
    constant uint* params        [[buffer(3)]], // [0]=n_nodes, [1]=warm, [2]=meas, [3]=dense_init_words, [4]=active_lanes
    uint tid                     [[thread_position_in_threadgroup]]
) {
    thread uint priv[16384];
    const uint n_nodes = params[0];
    const uint warm    = params[1];
    const uint meas    = params[2];
    const uint dense   = params[3];
    const uint lanes   = params[4];
    if (tid >= lanes) return;

    if (dense > 0u) {
        for (uint i = 0u; i < dense; ++i) priv[i] = 0u;
    }
    for (uint i = 0u; i < n_nodes; ++i) {
        priv[node_offs[i]] = node_next[i];
    }
    uint idx = node_offs[0];
    for (uint i = 0u; i < warm; ++i) idx = priv[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = priv[idx]; acc ^= idx; }
    out[tid] = idx ^ acc;
}

// =========================================================================
// Kernel 4: Solve the 40 TGs x 64 KB = 256 KB/core Mystery!
// Each TG records its own checksum AND verifies execution overlap!
// =========================================================================
kernel void multi_tg_fine(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=ring_stride_words, [1]=warm, [2]=meas
    uint tid                 [[thread_position_in_threadgroup]],
    uint gid                 [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint base = gid * params[0];
    uint idx = base;
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[gid] = idx ^ acc;
}
