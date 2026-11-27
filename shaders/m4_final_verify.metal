#include <metal_stdlib>
using namespace metal;

#define FDECL8(B)   uint r##B##0=0, r##B##1=0, r##B##2=0, r##B##3=0, r##B##4=0, r##B##5=0, r##B##6=0, r##B##7=0
#define FSTEP(x)    sd = sd * 1664525u + 1013904223u; x = sd
#define FINIT8(B)   FSTEP(r##B##0); FSTEP(r##B##1); FSTEP(r##B##2); FSTEP(r##B##3); FSTEP(r##B##4); FSTEP(r##B##5); FSTEP(r##B##6); FSTEP(r##B##7)
#define FFOLD8(B,v) v ^= r##B##0 ^ r##B##1 ^ r##B##2 ^ r##B##3 ^ r##B##4 ^ r##B##5 ^ r##B##6 ^ r##B##7

// Clean low-VGPR kernel with 32 KB TG memory -> tests combined 0MB + 1MB chunks with TG!
kernel void dual_slice_tg_test(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=start, [1]=warm, [2]=meas, [3]=tg_touch_words
    threadgroup uint* tg     [[threadgroup(0)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    const uint tg_touch = params[3];
    for (uint i = 0u; i < tg_touch; i += 32u) tg[i] = i + 1u;
    uint idx = params[0];
    const uint warm = params[1];
    const uint meas = params[2];
    for (uint i = 0u; i < warm; ++i) idx = array[idx];
    uint acc = 0u;
    for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
    for (uint i = 0u; i < tg_touch; i += 32u) acc ^= tg[i];
    out[0] = idx ^ acc;
}

// Dual-slice test with 31 active warps of vgpr_64 (256 KB VGPRs total!)
kernel void dual_slice_vgpr64_test(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=start, [1]=warm, [2]=meas
    uint tid                 [[thread_position_in_threadgroup]]
) {
    const uint warp = tid >> 5;
    FDECL8(a); FDECL8(b); FDECL8(c); FDECL8(d);
    FDECL8(e); FDECL8(f); FDECL8(g); FDECL8(h);
    if (warp >= 1u) {
        uint sd = tid * 2654435761u + 13u;
        FINIT8(a); FINIT8(b); FINIT8(c); FINIT8(d);
        FINIT8(e); FINIT8(f); FINIT8(g); FINIT8(h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint res = 0u;
    if (tid == 0u) {
        uint idx = params[0];
        const uint warm = params[1];
        const uint meas = params[2];
        for (uint i = 0u; i < warm; ++i) idx = array[idx];
        uint acc = 0u;
        for (uint i = 0u; i < meas; ++i) { idx = array[idx]; acc ^= idx; }
        res = idx ^ acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint fl = 0u;
    if (warp >= 1u) {
        FFOLD8(a,fl); FFOLD8(b,fl); FFOLD8(c,fl); FFOLD8(d,fl);
        FFOLD8(e,fl); FFOLD8(f,fl); FFOLD8(g,fl); FFOLD8(h,fl);
        if (fl == 0x12345678u) out[tid] = fl;
    }
    if (tid == 0u) out[0] = res;
}

// Heavy spill trigger: 256 live registers per thread across 10,240 threads!
// Forces real compiler register spills + large private stack to trigger IOReport Spill Buffer!
kernel void trigger_massive_spill(
    device uint* out      [[buffer(0)]],
    constant uint* params [[buffer(1)]], // [0]=stack_words (up to 16384), [1]=iters
    uint tid              [[thread_position_in_grid]]
) {
    thread uint priv[16384];
    const uint sw = params[0];
    const uint iters = params[1];
    uint s = tid * 2654435761u + 1u;
    for (uint k = 0u; k < iters; ++k) {
        for (uint i = 0u; i < sw; i += 32u) {
            s = s * 1664525u + 1013904223u;
            priv[i] = s;
        }
        for (uint i = 0u; i < sw; i += 32u) {
            s ^= priv[i];
        }
    }
    out[tid] = s;
}
