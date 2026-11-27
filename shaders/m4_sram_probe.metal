#include <metal_stdlib>
using namespace metal;

// =========================================================================
// Kernel 1: Address-space latency comparison (device RW, constant, TG, thread stack)
// =========================================================================
kernel void lat_device_rw(
    device uint* array       [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=base, [1]=warm, [2]=meas
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint idx = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[0] = idx ^ acc;
}

kernel void lat_constant(
    constant uint* array     [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint idx = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[0] = idx ^ acc;
}

kernel void lat_threadgroup(
    device const uint* init_arr [[buffer(0)]],
    device uint* out            [[buffer(1)]],
    constant uint* params       [[buffer(2)]], // [0]=nodes, [1]=warm, [2]=meas, [3]=tg_words
    threadgroup uint* tg        [[threadgroup(0)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint tg_words = params[3];
    for (uint i = 0u; i < tg_words; ++i) tg[i] = init_arr[i];
    uint idx = 0u;
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = tg[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = tg[idx]; acc ^= idx; }
    out[0] = idx ^ acc;
}

// =========================================================================
// Kernel 2: Multi-threadgroup concurrent pointer-chase (per-core vs per-cluster vs GPU-wide)
// Each threadgroup `gid` chases its OWN disjoint ring at `gid * ring_stride_words`!
// =========================================================================
kernel void chase_multi_tg(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=ring_stride_words, [1]=warm, [2]=meas, [3]=tg_touch_words
    threadgroup uint* tg     [[threadgroup(0)]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint gid                 [[threadgroup_position_in_grid]]
) {
    const uint tg_touch = params[3];
    if (tid == 0u && tg_touch > 0u) {
        for (uint i = 0u; i < tg_touch; i += 16u) {
            tg[i] = gid + i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid != 0u) return;
    const uint base = gid * params[0];
    uint idx = base;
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
    // Keep TG live until AFTER pointer chase!
    if (tg_touch > 0u) {
        for (uint i = 0u; i < tg_touch; i += 16u) {
            acc ^= tg[i];
        }
    }
    out[gid] = idx ^ acc;
}

// =========================================================================
// Kernel 3: Device chase WITH heavy live register pressure across all active warps!
// Template parameter NREGS controls how many 32-bit values stay live in registers
// across the entire pointer chase!
// mode: 0 = baseline (no heavy regs active),
//       1 = heavy regs LIVE during chase,
//       2 = heavy regs in UNTAKEN branch (dead at runtime, still in binary!),
//       3 = heavy regs used BEFORE chase, then dead during chase!
// =========================================================================
template <int NREGS>
void heavy_reg_chase_impl(
    device const uint* array,
    device uint* out,
    constant uint* params, // [0]=base, [1]=warm, [2]=meas, [3]=mode, [4]=active_warps
    uint tid,
    uint gid
) {
    const uint mode = params[3];
    const uint warp = tid >> 5;
    const uint active_warps = params[4];

    // Hold NREGS independent 32-bit registers!
    // Unrolled array with constant indices -> compiler keeps them in VGPRs (up to RF limit)!
    uint r[NREGS];
    if (mode == 1u || mode == 3u || (mode == 2u && params[0] == 0xdeadbeefu)) {
        if (warp < active_warps) {
            uint seed = tid * 2654435761u + gid * 40503u + params[1];
            #pragma clang loop unroll(full)
            for (int k = 0; k < NREGS; ++k) {
                seed = seed * 1664525u + 1013904223u + uint(k);
                r[k] = seed;
            }
        }
    }

    uint pre_fold = 0u;
    if (mode == 3u && warp < active_warps) {
        // Consume r[] BEFORE the barrier/chase so regs are DEAD during chase!
        #pragma clang loop unroll(full)
        for (int k = 0; k < NREGS; ++k) {
            pre_fold ^= r[k];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 executes the pointer chase while all other warps wait at the second barrier
    // (holding their live r[0..NREGS-1] in hardware registers if mode == 1!).
    uint chase_res = 0u;
    if (tid == 0u) {
        uint idx = params[0] + gid * 65536u; // disjoint per TG if multiple TGs
        const uint warm = params[1];
        const uint meas = params[2];
        for (uint i = 0u; i < warm; ++i) idx = array[idx];
        uint acc = 0u;
        for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
        chase_res = idx ^ acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint post_fold = pre_fold;
    if ((mode == 1u || (mode == 2u && params[0] == 0xdeadbeefu)) && warp < active_warps) {
        #pragma clang loop unroll(full)
        for (int k = 0; k < NREGS; ++k) {
            post_fold ^= r[k];
        }
    }

    if (tid == 0u) {
        out[gid * 2u] = chase_res ^ post_fold;
    } else if ((tid & 31u) == 0u && warp < active_warps) {
        // Prevent dead-code elimination of non-zero warps' registers!
        if (post_fold == 0x12345678u) out[gid * 2u + 1u] = post_fold;
    }
}

kernel void chase_regs_32(
    device const uint* array [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint* params [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]) {
    heavy_reg_chase_impl<32>(array, out, params, tid, gid);
}

kernel void chase_regs_64(
    device const uint* array [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint* params [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]) {
    heavy_reg_chase_impl<64>(array, out, params, tid, gid);
}

kernel void chase_regs_96(
    device const uint* array [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint* params [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]) {
    heavy_reg_chase_impl<96>(array, out, params, tid, gid);
}

kernel void chase_regs_120(
    device const uint* array [[buffer(0)]], device uint* out [[buffer(1)]],
    constant uint* params [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]) {
    heavy_reg_chase_impl<120>(array, out, params, tid, gid);
}

// =========================================================================
// Kernel 4: Thread-private (stack) memory latency & size sweep!
// Dynamically indexed `thread uint stack_arr[MAX_WORDS]` forces AGX stack/private space!
// =========================================================================
kernel void lat_thread_stack(
    device const uint* init_arr [[buffer(0)]],
    device uint* out            [[buffer(1)]],
    constant uint* params       [[buffer(2)]], // [0]=init_words, [1]=warm, [2]=meas, [3]=active_lanes
    uint tid                    [[thread_position_in_threadgroup]],
    uint gid                    [[threadgroup_position_in_grid]]
) {
    // 16384 uints = 64 KB per thread of thread-private address space!
    thread uint priv[16384];
    const uint init_words = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    const uint active_lanes = params[3];

    if (tid >= active_lanes) return;

    for (uint i = 0u; i < init_words; ++i) {
        priv[i] = init_arr[i];
    }
    uint idx = 0u;
    for (uint i = 0u; i < warm; ++i) {
        idx = priv[idx];
    }
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) {
        idx = priv[idx];
        acc ^= idx;
    }
    out[gid * 32u + tid] = idx ^ acc;
}
