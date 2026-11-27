#include <metal_stdlib>
using namespace metal;

// =========================================================================
// Helper macros to generate N genuinely live SCALAR registers (ZERO alloca!)
// =========================================================================
#define DECL8(B)   uint r##B##0=0, r##B##1=0, r##B##2=0, r##B##3=0, r##B##4=0, r##B##5=0, r##B##6=0, r##B##7=0
#define STEP(x)    seed = seed * 1664525u + 1013904223u; x = seed
#define INIT8(B)   STEP(r##B##0); STEP(r##B##1); STEP(r##B##2); STEP(r##B##3); STEP(r##B##4); STEP(r##B##5); STEP(r##B##6); STEP(r##B##7)
#define FOLD8(B,v) v ^= r##B##0 ^ r##B##1 ^ r##B##2 ^ r##B##3 ^ r##B##4 ^ r##B##5 ^ r##B##6 ^ r##B##7

#define DECL16(A,B)     DECL8(A); DECL8(B)
#define INIT16(A,B)     INIT8(A); INIT8(B)
#define FOLD16(A,B,v)   FOLD8(A,v); FOLD8(B,v)

#define DEFINE_PURE_VGPR_KERNEL(NAME, DECL_BODY, INIT_BODY, FOLD_BODY) \
kernel void NAME( \
    device const uint* array [[buffer(0)]], \
    device uint* out         [[buffer(1)]], \
    constant uint* params    [[buffer(2)]], /* [0]=base, [1]=warm, [2]=meas, [3]=mode, [4]=active_warps */ \
    device atomic_uint* sync [[buffer(3)]], \
    uint tid                 [[thread_position_in_threadgroup]], \
    uint gid                 [[threadgroup_position_in_grid]] \
) { \
    const uint mode = params[3]; \
    const uint active_warps = params[4]; \
    const uint warp = tid >> 5; \
    DECL_BODY; \
    if (mode == 1u || mode == 2u || mode == 3u) { \
        if (warp >= 1u && warp <= active_warps) { \
            uint seed = tid * 2654435761u + gid * 40503u + params[1] + 7u; \
            INIT_BODY; \
        } \
    } \
    uint fold = 0u; \
    if ((mode == 2u || mode == 3u) && warp >= 1u && warp <= active_warps) { \
        FOLD_BODY; \
        if (fold == 0x12345678u) out[1024u + tid] = fold; \
    } \
    if (mode == 3u) { \
        /* Mode 3: worker warps 1..active_warps signal completion and EXIT BEFORE chase! */ \
        if (warp >= 1u && warp <= active_warps) { \
            if ((tid & 31u) == 0u) { \
                atomic_fetch_add_explicit(&sync[gid], 1u, memory_order_relaxed); \
            } \
            return; \
        } \
        if (tid == 0u) { \
            while (atomic_load_explicit(&sync[gid], memory_order_relaxed) < active_warps) {} \
            /* Small spin to ensure hardware actually finishes retiring exited warps */ \
            uint sp = 1u; \
            for (uint w = 0u; w < 2000u; ++w) sp = sp * 1664525u + 1013904223u; \
            uint idx = params[0] + (sp >> 31); \
            const uint warm = params[1]; \
            const uint meas = params[2]; \
            for (uint i = 0u; i < warm; ++i) idx = array[idx]; \
            uint acc = 0u; \
            for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; } \
            out[gid] = idx ^ acc ^ (sp & 1u); \
        } \
        return; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint chase_res = 0u; \
    if (tid == 0u) { \
        uint idx = params[0]; \
        const uint warm = params[1]; \
        const uint meas = params[2]; \
        for (uint i = 0u; i < warm; ++i) idx = array[idx]; \
        uint acc = 0u; \
        for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; } \
        chase_res = idx ^ acc; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (mode == 1u && warp >= 1u && warp <= active_warps) { \
        FOLD_BODY; \
        if (fold == 0x12345678u) out[1024u + tid] = fold; \
    } \
    if (tid == 0u) out[gid] = chase_res ^ fold; \
}

// 16 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_16,
    DECL16(a,b), INIT16(a,b), FOLD16(a,b,fold))

// 32 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_32,
    DECL16(a,b); DECL16(c,d),
    INIT16(a,b); INIT16(c,d),
    FOLD16(a,b,fold); FOLD16(c,d,fold))

// 48 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_48,
    DECL16(a,b); DECL16(c,d); DECL16(e,f),
    INIT16(a,b); INIT16(c,d); INIT16(e,f),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold))

// 64 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_64,
    DECL16(a,b); DECL16(c,d); DECL16(e,f); DECL16(g,h),
    INIT16(a,b); INIT16(c,d); INIT16(e,f); INIT16(g,h),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold); FOLD16(g,h,fold))

// 80 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_80,
    DECL16(a,b); DECL16(c,d); DECL16(e,f); DECL16(g,h); DECL16(i,j),
    INIT16(a,b); INIT16(c,d); INIT16(e,f); INIT16(g,h); INIT16(i,j),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold); FOLD16(g,h,fold); FOLD16(i,j,fold))

// 96 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_96,
    DECL16(a,b); DECL16(c,d); DECL16(e,f); DECL16(g,h); DECL16(i,j); DECL16(k,l),
    INIT16(a,b); INIT16(c,d); INIT16(e,f); INIT16(g,h); INIT16(i,j); INIT16(k,l),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold); FOLD16(g,h,fold); FOLD16(i,j,fold); FOLD16(k,l,fold))

// 112 pure VGPRs
DEFINE_PURE_VGPR_KERNEL(vgpr_112,
    DECL16(a,b); DECL16(c,d); DECL16(e,f); DECL16(g,h); DECL16(i,j); DECL16(k,l); DECL16(m,n),
    INIT16(a,b); INIT16(c,d); INIT16(e,f); INIT16(g,h); INIT16(i,j); INIT16(k,l); INIT16(m,n),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold); FOLD16(g,h,fold); FOLD16(i,j,fold); FOLD16(k,l,fold); FOLD16(m,n,fold))

// 160 scalar variables -> GUARANTEED to exceed architectural 128x32-bit VGPR limit and SPILL!
DEFINE_PURE_VGPR_KERNEL(vgpr_160_spill,
    DECL16(a,b); DECL16(c,d); DECL16(e,f); DECL16(g,h); DECL16(i,j); DECL16(k,l); DECL16(m,n); DECL16(o,p); DECL16(q,r); DECL16(s,t),
    INIT16(a,b); INIT16(c,d); INIT16(e,f); INIT16(g,h); INIT16(i,j); INIT16(k,l); INIT16(m,n); INIT16(o,p); INIT16(q,r); INIT16(s,t),
    FOLD16(a,b,fold); FOLD16(c,d,fold); FOLD16(e,f,fold); FOLD16(g,h,fold); FOLD16(i,j,fold); FOLD16(k,l,fold); FOLD16(m,n,fold); FOLD16(o,p,fold); FOLD16(q,r,fold); FOLD16(s,t,fold))

// =========================================================================
// Test 2: Thread-Private Stack Stride & Set-Associativity / PTC Probe!
// init_arr holds the exact indices to copy into priv[0..init_words-1].
// =========================================================================
kernel void stack_stride_chase(
    device const uint* init_arr [[buffer(0)]],
    device uint* out            [[buffer(1)]],
    constant uint* params       [[buffer(2)]], // [0]=init_words, [1]=warm, [2]=meas, [3]=active_lanes
    uint tid                    [[thread_position_in_threadgroup]]
) {
    thread uint priv[16384]; // 64 KB per thread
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
    out[tid] = idx ^ acc;
}

// =========================================================================
// Test 3: Device L1 Set-Associativity Probe (Power-of-2 stride sweep!)
// Tests strides 2KB, 4KB, 8KB, 16KB, 32KB, 64KB across N = 4..48 nodes
// =========================================================================
kernel void dev_stride_chase(
    device const uint* array [[buffer(0)]],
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

// =========================================================================
// Test 4: Explicit Stack Touch (Warps 1..W write K words of `thread uint priv[]`,
//         then Thread 0 chases device memory!)
// Tests whether stack memory is PINNED in L1 (like VGPR/TG) or EVICTABLE!
// =========================================================================
kernel void stack_vs_l1(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=base, [1]=warm, [2]=meas, [3]=stack_words, [4]=active_warps, [5]=keep_live_after
    uint tid                 [[thread_position_in_threadgroup]]
) {
    thread uint priv[256]; // 1 KB per thread -> 1 MB across 1024 threads!
    const uint stack_words = params[3];
    const uint active_warps = params[4];
    const uint keep_live = params[5];
    const uint warp = tid >> 5;

    uint pre = 0u;
    if (warp >= 1u && warp <= active_warps && stack_words > 0u) {
        uint seed = tid * 2654435761u + 17u;
        for (uint i = 0u; i < stack_words; ++i) {
            seed = seed * 1664525u + 1013904223u;
            priv[i] = seed;
        }
        if (keep_live == 0u) {
            for (uint i = 0u; i < stack_words; ++i) pre ^= priv[i];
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

    uint post = pre;
    if (warp >= 1u && warp <= active_warps && stack_words > 0u && keep_live == 1u) {
        for (uint i = 0u; i < stack_words; ++i) post ^= priv[i];
    }
    if (tid == 0u) out[0] = chase_res ^ post;
    else if (post == 0x12345678u) out[tid] = post;
}
