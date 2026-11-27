#include <metal_stdlib>
using namespace metal;

// =========================================================================
// 1. Pair-Conflict Matrix inside ONE Single Threadgroup (1 Guaranteed GPU Core!)
//    Only warp 0 and warp K are active. Each chases its own disjoint `ws_kb` ring!
//    Reveals the EXACT internal cache slice / sub-core topology of 1 M4 GPU core!
// =========================================================================
kernel void core_warp_pair_chase(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=ring_stride_words, [1]=warm, [2]=meas, [3]=partner_warp (0=solo)
    uint tid                 [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint partner = params[3];
    if (lane != 0u) return;
    if (warp != 0u && warp != partner) return;

    const uint ring_idx = (warp == 0u) ? 0u : 1u;
    uint idx = ring_idx * params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[ring_idx] = idx ^ acc;
}

// =========================================================================
// 2. Multi-Warp Subset Chase on 1 Core: active warps selected by 32-bit `warp_mask`!
// =========================================================================
kernel void core_warpmask_chase(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=ring_stride_words, [1]=warm, [2]=meas, [3]=warp_mask
    uint tid                 [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint mask = params[3];
    if (lane != 0u || ((mask & (1u << warp)) == 0u)) return;

    // Give each active warp its own disjoint ring at `warp * ring_stride_words`
    uint idx = warp * params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[warp] = idx ^ acc;
}

// =========================================================================
// 3. Occupancy Probe: Pure LCG spin (zero memory traffic!) with varying:
//    - VGPRs (16, 32, 48, 64, 80, 96, 112, 160)
//    - TG memory (0, 8, 16, 24, 32 KB — declared vs touched!)
//    - Stack memory (0, 4 KB, 16 KB, 64 KB — declared vs touched!)
//    Launch G = 10, 20, 30, 40, ..., 160 TGs -> wall time steps cleanly in waves!
// =========================================================================
#define SDECL8(B)   uint r##B##0=0, r##B##1=0, r##B##2=0, r##B##3=0, r##B##4=0, r##B##5=0, r##B##6=0, r##B##7=0
#define SSTEP(x)    s = s * 1664525u + 1013904223u; x = s
#define SINIT8(B)   SSTEP(r##B##0); SSTEP(r##B##1); SSTEP(r##B##2); SSTEP(r##B##3); SSTEP(r##B##4); SSTEP(r##B##5); SSTEP(r##B##6); SSTEP(r##B##7)
#define SFOLD8(B,v) v ^= r##B##0 ^ r##B##1 ^ r##B##2 ^ r##B##3 ^ r##B##4 ^ r##B##5 ^ r##B##6 ^ r##B##7
#define SDECL16(A,B)   SDECL8(A); SDECL8(B)
#define SINIT16(A,B)   SINIT8(A); SINIT8(B)
#define SFOLD16(A,B,v) SFOLD8(A,v); SFOLD8(B,v)

#define DEFINE_OCC_VGPR(NAME, DECL_B, INIT_B, FOLD_B) \
kernel void NAME( \
    device uint* out         [[buffer(0)]], \
    constant uint* params    [[buffer(1)]], /* [0]=iters, [1]=tg_touch_words, [2]=branch_mode (0=take,1=skip) */ \
    threadgroup uint* tg     [[threadgroup(0)]], \
    uint tid                 [[thread_position_in_threadgroup]], \
    uint gid                 [[threadgroup_position_in_grid]] \
) { \
    const uint iters = params[0]; \
    const uint tg_touch = params[1]; \
    const uint bmode = params[2]; \
    if (tid == 0u && tg_touch > 0u) { \
        for (uint i = 0u; i < tg_touch; i += 32u) tg[i] = gid + i; \
    } \
    DECL_B; \
    uint s = tid * 2654435761u + gid * 40503u + 1u; \
    if (bmode == 0u) { INIT_B; } \
    for (uint i = 0u; i < iters; ++i) { s = s * 1664525u + 1013904223u; } \
    uint f = s; \
    if (bmode == 0u) { FOLD_B; } \
    if (tid == 0u && tg_touch > 0u) f ^= tg[0] ^ tg[tg_touch - 1u]; \
    if (tid == 0u) out[gid] = f; \
    else if (f == 0xdeadbeefu) out[gid + 4096u] = f; \
}

DEFINE_OCC_VGPR(occ_vgpr16,  SDECL16(a,b), SINIT16(a,b), SFOLD16(a,b,f))
DEFINE_OCC_VGPR(occ_vgpr32,  SDECL16(a,b); SDECL16(c,d), SINIT16(a,b); SINIT16(c,d), SFOLD16(a,b,f); SFOLD16(c,d,f))
DEFINE_OCC_VGPR(occ_vgpr64,  SDECL16(a,b); SDECL16(c,d); SDECL16(e,f); SDECL16(g,h), SINIT16(a,b); SINIT16(c,d); SINIT16(e,f); SINIT16(g,h), SFOLD16(a,b,f); SFOLD16(c,d,f); SFOLD16(e,f,f); SFOLD16(g,h,f))
DEFINE_OCC_VGPR(occ_vgpr96,  SDECL16(a,b); SDECL16(c,d); SDECL16(e,f); SDECL16(g,h); SDECL16(i,j); SDECL16(k,l), SINIT16(a,b); SINIT16(c,d); SINIT16(e,f); SINIT16(g,h); SINIT16(i,j); SINIT16(k,l), SFOLD16(a,b,f); SFOLD16(c,d,f); SFOLD16(e,f,f); SFOLD16(g,h,f); SFOLD16(i,j,f); SFOLD16(k,l,f))
DEFINE_OCC_VGPR(occ_vgpr128, SDECL16(a,b); SDECL16(c,d); SDECL16(e,f); SDECL16(g,h); SDECL16(i,j); SDECL16(k,l); SDECL16(m,n); SDECL16(o,p), SINIT16(a,b); SINIT16(c,d); SINIT16(e,f); SINIT16(g,h); SINIT16(i,j); SINIT16(k,l); SINIT16(m,n); SINIT16(o,p), SFOLD16(a,b,f); SFOLD16(c,d,f); SFOLD16(e,f,f); SFOLD16(g,h,f); SFOLD16(i,j,f); SFOLD16(k,l,f); SFOLD16(m,n,f); SFOLD16(o,p,f))

// Stack-heavy occupancy kernel: declares 16 KB/thread stack, optionally touches it!
kernel void occ_stack_16kb(
    device uint* out         [[buffer(0)]],
    constant uint* params    [[buffer(1)]], // [0]=iters, [1]=touch_words (0..4096), [2]=branch_pct (0..100 TGs touching stack!)
    uint tid                 [[thread_position_in_threadgroup]],
    uint gid                 [[threadgroup_position_in_grid]]
) {
    thread uint priv[4096]; // 16 KB per thread!
    const uint iters = params[0];
    const uint touch_w = params[1];
    const uint pct = params[2];
    const bool do_touch = (touch_w > 0u) && (((gid * 100u) % 100u) < pct || (gid % 10u) * 10u < pct);
    uint s = tid * 2654435761u + gid * 40503u + 1u;
    if (do_touch) {
        for (uint i = 0u; i < touch_w; i += 8u) {
            s = s * 1664525u + 1013904223u;
            priv[i] = s;
        }
    }
    for (uint i = 0u; i < iters; ++i) {
        s = s * 1664525u + 1013904223u;
    }
    if (do_touch) {
        for (uint i = 0u; i < touch_w; i += 8u) s ^= priv[i];
    }
    if (tid == 0u) out[gid] = s;
    else if (s == 0xdeadbeefu) out[gid + 4096u] = s;
}
