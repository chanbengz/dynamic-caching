#include <metal_stdlib>
using namespace metal;

// 1. 10-Core Aggregate 3.84 MiB L1 Test:
//    Each of 10 TGs chases its own disjoint 384 KB ring (192 KB in Slice 0 + 192 KB in Slice 1)!
kernel void chase_10core_384kb(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=start_off_table_unused, [1]=warm, [2]=meas
    device const uint* starts [[buffer(3)]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint gid                 [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    uint idx = starts[gid];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    out[gid] = idx ^ acc;
}

// 2. Exact Peak Resident Threadgroup Concurrency Counter!
//    On entry: active_now++; peak = max(peak, active_now);
//    Then spins long enough for ALL simultaneously dispatchable TGs to enter,
//    then active_now-- on exit! Zero deadlock risk, exact integer concurrency!
#define ODECL8(B)   uint r##B##0=0, r##B##1=0, r##B##2=0, r##B##3=0, r##B##4=0, r##B##5=0, r##B##6=0, r##B##7=0
#define OSTEP(x)    s = s * 1664525u + 1013904223u; x = s
#define OINIT8(B)   OSTEP(r##B##0); OSTEP(r##B##1); OSTEP(r##B##2); OSTEP(r##B##3); OSTEP(r##B##4); OSTEP(r##B##5); OSTEP(r##B##6); OSTEP(r##B##7)
#define OFOLD8(B,v) v ^= r##B##0 ^ r##B##1 ^ r##B##2 ^ r##B##3 ^ r##B##4 ^ r##B##5 ^ r##B##6 ^ r##B##7
#define ODECL16(A,B)   ODECL8(A); ODECL8(B)
#define OINIT16(A,B)   OINIT8(A); OINIT8(B)
#define OFOLD16(A,B,v) OFOLD8(A,v); OFOLD8(B,v)

#define DEFINE_PEAK_VGPR(NAME, DECL_B, INIT_B, FOLD_B) \
kernel void NAME( \
    device atomic_uint* counters [[buffer(0)]], /* [0]=active_now, [1]=peak */ \
    device uint* out             [[buffer(1)]], \
    constant uint* params        [[buffer(2)]], /* [0]=spin_iters, [1]=tg_touch_w, [2]=bmode (0=take,1=skip) */ \
    threadgroup uint* tg         [[threadgroup(0)]], \
    uint tid                     [[thread_position_in_threadgroup]], \
    uint gid                     [[threadgroup_position_in_grid]] \
) { \
    if (tid == 0u) { \
        uint cur = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed) + 1u; \
        atomic_fetch_max_explicit(&counters[1], cur, memory_order_relaxed); \
    } \
    const uint tg_touch = params[1]; \
    if (tid == 0u && tg_touch > 0u) { \
        for (uint i = 0u; i < tg_touch; i += 32u) tg[i] = gid + i; \
    } \
    DECL_B; \
    uint s = tid * 2654435761u + gid * 40503u + 1u; \
    if (params[2] == 0u) { INIT_B; } \
    /* Only thread 0 spins heavily so ALU doesn't slow down entry of other TGs! */ \
    if (tid == 0u) { \
        const uint iters = params[0]; \
        for (uint i = 0u; i < iters; ++i) s = s * 1664525u + 1013904223u; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint f = s; \
    if (params[2] == 0u) { FOLD_B; } \
    if (tid == 0u && tg_touch > 0u) f ^= tg[0] ^ tg[tg_touch - 32u]; \
    if (tid == 0u) { \
        atomic_fetch_sub_explicit(&counters[0], 1u, memory_order_relaxed); \
        out[gid] = f; \
    } else if (f == 0xdeadbeefu) { \
        out[gid + 4096u] = f; \
    } \
}

DEFINE_PEAK_VGPR(peak_v16,  ODECL16(a,b), OINIT16(a,b), OFOLD16(a,b,f))
DEFINE_PEAK_VGPR(peak_v32,  ODECL16(a,b); ODECL16(c,d), OINIT16(a,b); OINIT16(c,d), OFOLD16(a,b,f); OFOLD16(c,d,f))
DEFINE_PEAK_VGPR(peak_v48,  ODECL16(a,b); ODECL16(c,d); ODECL16(e,f), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f))
DEFINE_PEAK_VGPR(peak_v64,  ODECL16(a,b); ODECL16(c,d); ODECL16(e,f); ODECL16(g,h), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f); OINIT16(g,h), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f); OFOLD16(g,h,f))
DEFINE_PEAK_VGPR(peak_v80,  ODECL16(a,b); ODECL16(c,d); ODECL16(e,f); ODECL16(g,h); ODECL16(i,j), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f); OINIT16(g,h); OINIT16(i,j), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f); OFOLD16(g,h,f); OFOLD16(i,j,f))
DEFINE_PEAK_VGPR(peak_v96,  ODECL16(a,b); ODECL16(c,d); ODECL16(e,f); ODECL16(g,h); ODECL16(i,j); ODECL16(k,l), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f); OINIT16(g,h); OINIT16(i,j); OINIT16(k,l), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f); OFOLD16(g,h,f); OFOLD16(i,j,f); OFOLD16(k,l,f))
DEFINE_PEAK_VGPR(peak_v112, ODECL16(a,b); ODECL16(c,d); ODECL16(e,f); ODECL16(g,h); ODECL16(i,j); ODECL16(k,l); ODECL16(m,n), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f); OINIT16(g,h); OINIT16(i,j); OINIT16(k,l); OINIT16(m,n), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f); OFOLD16(g,h,f); OFOLD16(i,j,f); OFOLD16(k,l,f); OFOLD16(m,n,f))
DEFINE_PEAK_VGPR(peak_v160, ODECL16(a,b); ODECL16(c,d); ODECL16(e,f); ODECL16(g,h); ODECL16(i,j); ODECL16(k,l); ODECL16(m,n); ODECL16(o,p); ODECL16(q,r); ODECL16(s,t), OINIT16(a,b); OINIT16(c,d); OINIT16(e,f); OINIT16(g,h); OINIT16(i,j); OINIT16(k,l); OINIT16(m,n); OINIT16(o,p); OINIT16(q,r); OINIT16(s,t), OFOLD16(a,b,f); OFOLD16(c,d,f); OFOLD16(e,f,f); OFOLD16(g,h,f); OFOLD16(i,j,f); OFOLD16(k,l,f); OFOLD16(m,n,f); OFOLD16(o,p,f); OFOLD16(q,r,f); OFOLD16(s,t,f))

// Exact peak concurrency for 64 KB/thread stack kernel (untouched vs touched!)
kernel void peak_stack64kb(
    device atomic_uint* counters [[buffer(0)]],
    device uint* out             [[buffer(1)]],
    constant uint* params        [[buffer(2)]], // [0]=spin_iters, [1]=touch_words (0..16384), [2]=unused
    uint tid                     [[thread_position_in_threadgroup]],
    uint gid                     [[threadgroup_position_in_grid]]
) {
    thread uint priv[16384]; // 64 KB/thread!
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&counters[1], cur, memory_order_relaxed);
    }
    const uint tw = params[1];
    uint s = tid * 2654435761u + gid * 40503u + 1u;
    if (tw > 0u) {
        for (uint i = 0u; i < tw; i += 32u) { s = s * 1664525u + 1013904223u; priv[i] = s; }
    }
    if (tid == 0u) {
        const uint iters = params[0];
        for (uint i = 0u; i < iters; ++i) s = s * 1664525u + 1013904223u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tw > 0u) {
        for (uint i = 0u; i < tw; i += 32u) s ^= priv[i];
    }
    if (tid == 0u) {
        atomic_fetch_sub_explicit(&counters[0], 1u, memory_order_relaxed);
        out[gid] = s;
    } else if (s == 0xdeadbeefu) {
        out[gid + 4096u] = s;
    }
}
