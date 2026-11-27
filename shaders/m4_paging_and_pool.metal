#include <metal_stdlib>
using namespace metal;

// =========================================================================
// 1. Cold Allocation vs Warm Overwrite of Thread-Private Stack Memory!
//    Measures exact `translate-map` page allocation latency (cannot be hidden by store buffer!).
//    mode 0: READ-ONLY unwritten priv[] (translate-no-map!)
//    mode 1: WRITE-ONLY 1 pass (cold translate-map + write!)
//    mode 2: WRITE-ONLY 2 passes (Pass 1 cold + Pass 2 warm!) -> diff gives pure warm write!
//    mode 3: WRITE 1 pass + READ 1 pass (forces store drain!)
//    mode 4: WRITE 2 passes + READ 1 pass
// =========================================================================
kernel void stack_alloc_cost(
    device uint* out         [[buffer(0)]],
    constant uint* params    [[buffer(1)]], // [0]=mode, [1]=num_steps, [2]=stride_words, [3]=gate_zero
    uint tid                 [[thread_position_in_grid]]
) {
    // 16384 uints = 64 KB per thread!
    thread uint priv[16384];
    const uint mode   = params[0];
    const uint steps  = params[1];
    const uint stride = params[2];
    const uint gate   = params[3]; // always 0 at runtime, stops compiler DCE/undef!

    if (gate == 0xdeadbeefu) {
        for (uint i = 0u; i < 16384u; ++i) priv[i] = i;
    }

    uint acc = 0u;
    if (mode == 0u) {
        // Pure cold READ of unwritten stack (tests translate-no-map!)
        for (uint s = 0u; s < steps; ++s) {
            acc ^= priv[s * stride];
        }
    } else if (mode == 1u) {
        // 1 pass cold WRITE
        for (uint s = 0u; s < steps; ++s) {
            priv[s * stride] = tid ^ s;
        }
        // Single readback at end to keep loop live (or read 1 element)
        acc = priv[(steps - 1u) * stride];
    } else if (mode == 2u) {
        // 2 passes WRITE (Pass 1 cold, Pass 2 warm)
        for (uint s = 0u; s < steps; ++s) {
            priv[s * stride] = tid ^ s;
        }
        for (uint s = 0u; s < steps; ++s) {
            priv[s * stride] = tid ^ s ^ 0x5555u;
        }
        acc = priv[(steps - 1u) * stride];
    } else if (mode == 3u) {
        // 1 pass WRITE + 1 pass READ
        for (uint s = 0u; s < steps; ++s) {
            priv[s * stride] = tid ^ s;
        }
        for (uint s = 0u; s < steps; ++s) {
            acc ^= priv[s * stride];
        }
    } else if (mode == 4u) {
        // 2 passes (WRITE + READ)
        for (uint p = 0u; p < 2u; ++p) {
            for (uint s = 0u; s < steps; ++s) {
                priv[s * stride] = tid ^ s ^ p;
            }
            for (uint s = 0u; s < steps; ++s) {
                acc ^= priv[s * stride];
            }
        }
    }
    out[tid] = acc;
}

// =========================================================================
// 2. Patent [0029] KILLER TEST: Does READ-ONLY of UNWRITTEN stack (`translate-no-map`)
//    consume ANY of the 192 KB Unified L1 Cache?!
//    Compare: op=0 (nothing), op=1 (READ unwritten priv[0..W-1]), op=2 (WRITE priv[0..W-1])!
// =========================================================================
kernel void stack_rd_vs_wr_l1(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=base, [1]=warm, [2]=meas, [3]=stack_words, [4]=op (0=none,1=read_unwritten,2=write), [5]=gate_zero
    uint tid                 [[thread_position_in_threadgroup]]
) {
    thread uint priv[256];
    const uint stack_words = params[3];
    const uint op          = params[4];
    const uint gate        = params[5];
    const uint warp        = tid >> 5;

    if (gate == 0xdeadbeefu) {
        for (uint i = 0u; i < 256u; ++i) priv[i] = i;
    }

    uint acc_s = 0u;
    if (warp >= 1u && stack_words > 0u) {
        if (op == 1u) {
            // READ unwritten private memory -> translate-no-map!
            for (uint i = 0u; i < stack_words; ++i) {
                acc_s ^= priv[i];
            }
        } else if (op == 2u) {
            // WRITE private memory -> translate-map!
            uint seed = tid * 2654435761u + 3u;
            for (uint i = 0u; i < stack_words; ++i) {
                seed = seed * 1664525u + 1013904223u;
                priv[i] = seed;
            }
            for (uint i = 0u; i < stack_words; ++i) {
                acc_s ^= priv[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chase_res = 0u;
    if (tid == 0u) {
        uint idx = params[0];
        const uint warm = params[1];
        const uint meas = params[2];
        for (uint i = 0u; i < warm; ++i) idx = array[idx];
        uint acc = 0u;
        for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
        chase_res = idx ^ acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) out[0] = chase_res;
    else if (acc_s == 0x12345678u) out[tid] = acc_s;
}

// =========================================================================
// 3. Same-Core Multi-Warp Disjoint Chase (100% GUARANTEED ONE SINGLE GPU CORE!)
//    Resolves whether 1 core really has 192 KB or 288 KB when 1, 2, 3, 4 warps chase!
// =========================================================================
kernel void single_core_multiwarp_chase(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=ring_stride_words, [1]=warm, [2]=meas, [3]=num_active_warps
    uint tid                 [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    if (lane != 0u || warp >= params[3]) return;

    const uint base = warp * params[0];
    uint idx = base;
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[warp] = idx ^ acc;
}

// =========================================================================
// 4. Decoupled `dense` vs `n=16` Stack Mystery Solver!
//    Fixed n=16 chased nodes at stride `sw` (32 vs 33), varying `dense` independently!
// =========================================================================
kernel void stack_dense_decoupled(
    device const uint* node_offs [[buffer(0)]],
    device const uint* node_next [[buffer(1)]],
    device uint* out             [[buffer(2)]],
    constant uint* params        [[buffer(3)]], // [0]=n_nodes, [1]=warm, [2]=meas, [3]=dense_words
    uint tid                     [[thread_position_in_threadgroup]]
) {
    thread uint priv[16384];
    if (tid != 0u) return;
    const uint n_nodes = params[0];
    const uint warm    = params[1];
    const uint meas    = params[2];
    const uint dense   = params[3];

    for (uint i = 0u; i < dense; ++i) priv[i] = i;
    for (uint i = 0u; i < n_nodes; ++i) priv[node_offs[i]] = node_next[i];

    uint idx = node_offs[0];
    for (uint i = 0u; i < warm; ++i) idx = priv[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = priv[idx]; acc ^= idx; }
    out[0] = idx ^ acc;
}

// =========================================================================
// 5. Fine-grained TG Allocation Granularity Probe (0..32 KB in 1 KB steps!)
// =========================================================================
kernel void tg_granularity_probe(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=base, [1]=warm, [2]=meas, [3]=tg_touch_bytes
    threadgroup uint* tg     [[threadgroup(0)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    const uint touch_words = params[3] >> 2;
    for (uint i = 0u; i < touch_words; i += 32u) { // 1 word per 128 B line
        tg[i] = i + 1u;
    }
    uint idx = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    for (uint i = 0u; i < touch_words; i += 32u) acc ^= tg[i];
    out[0] = idx ^ acc;
}
