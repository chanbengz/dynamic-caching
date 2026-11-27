#include <metal_stdlib>
using namespace metal;

// 1-thread pointer-chase over arbitrary list of node word-indices!
// Allows placing 2, 3, or 4 192 KB chunks at arbitrary offsets (e.g. 0 MB, 0.5 MB, 1 MB, 2 MB, 3 MB, 4 MB)
// inside ONE single thread's pointer-chase ring!
kernel void chase_1thr_arb(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=start_word, [1]=warm, [2]=meas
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

// Same as above, but with 32 KB touched TG memory OR 31 active warps of vgpr_64!
// Tests whether TG memory / VGPRs shrink ONLY slice 0, OR ALL slices!
#define MDECL8(B)   uint r##B##0=0, r##B##1=0, r##B##2=0, r##B##3=0, r##B##4=0, r##B##5=0, r##B##6=0, r##B##7=0
#define MSTEP(x)    sd = sd * 1664525u + 1013904223u; x = sd
#define MINIT8(B)   MSTEP(r##B##0); MSTEP(r##B##1); MSTEP(r##B##2); MSTEP(r##B##3); MSTEP(r##B##4); MSTEP(r##B##5); MSTEP(r##B##6); MSTEP(r##B##7)
#define MFOLD8(B,v) v ^= r##B##0 ^ r##B##1 ^ r##B##2 ^ r##B##3 ^ r##B##4 ^ r##B##5 ^ r##B##6 ^ r##B##7

kernel void chase_slice_with_tg_and_vgpr64(
    device const uint* array [[buffer(0)]],
    device uint* out         [[buffer(1)]],
    constant uint* params    [[buffer(2)]], // [0]=start_word, [1]=warm, [2]=meas, [3]=tg_touch_words, [4]=active_warps
    threadgroup uint* tg     [[threadgroup(0)]],
    uint tid                 [[thread_position_in_threadgroup]]
) {
    const uint warp = tid >> 5;
    const uint tg_touch = params[3];
    const uint aw = params[4];

    MDECL8(a); MDECL8(b); MDECL8(c); MDECL8(d);
    MDECL8(e); MDECL8(f); MDECL8(g); MDECL8(h);
    if (warp >= 1u && warp <= aw) {
        uint sd = tid * 2654435761u + 13u;
        MINIT8(a); MINIT8(b); MINIT8(c); MINIT8(d);
        MINIT8(e); MINIT8(f); MINIT8(g); MINIT8(h);
    }
    if (tid == 0u && tg_touch > 0u) {
        for (uint i = 0u; i < tg_touch; i += 32u) tg[i] = i + 1u;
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
    if (warp >= 1u && warp <= aw) {
        MFOLD8(a,fl); MFOLD8(b,fl); MFOLD8(c,fl); MFOLD8(d,fl);
        MFOLD8(e,fl); MFOLD8(f,fl); MFOLD8(g,fl); MFOLD8(h,fl);
        if (fl == 0x12345678u) out[tid] = fl;
    }
    if (tid == 0u) {
        if (tg_touch > 0u) res ^= tg[0] ^ tg[tg_touch - 32u];
        out[0] = res;
    }
}
