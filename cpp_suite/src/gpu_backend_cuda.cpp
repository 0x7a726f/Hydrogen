#include "gpu_compute.h"
#include "gpu_cuda_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace astro {

namespace {

using namespace cuda_abi;

constexpr unsigned int kBlockDim = 256u;

static int ilog2_pow2(int n) {
    int l = 0;
    while ((1 << l) < n) ++l;
    return l;
}

// Embedded PTX kernel body (header prepended dynamically based on device Compute Capability).
// Uses .address_size 64 with explicit 64-bit pointer arithmetic, uniform bar.sync 0 barriers,
// .rn IEEE-754 Neumaier compensated reduction, and hardware brev.b32 bit-reversal.
static const char* kCudaPtxBody = R"PTX(
.visible .entry k_unpack_window_cs16(
    .param .u64 p_raw,
    .param .u64 p_win,
    .param .u64 p_re,
    .param .u64 p_im,
    .param .u32 p_total,
    .param .u32 p_log2_n,
    .param .u32 p_mask,
    .param .u32 p_hop
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;      // gid
    ld.param.u32 %r4, [p_total];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra L_UNPACK_END;

    ld.param.u64 %rd0, [p_raw];
    ld.param.u64 %rd1, [p_win];
    ld.param.u64 %rd2, [p_re];
    ld.param.u64 %rd3, [p_im];
    ld.param.u32 %r5, [p_log2_n];
    ld.param.u32 %r6, [p_mask];
    ld.param.u32 %r7, [p_hop];

    shr.u32 %r8, %r3, %r5;              // b = gid >> log2_n
    and.b32 %r9, %r3, %r6;              // n = gid & (nfft - 1)
    mad.lo.u32 %r10, %r8, %r7, %r9;     // src = b * hop + n

    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.u32 %r11, [%rd5];         // packed [I_i16 (lo16), Q_i16 (hi16)]

    shl.b32 %r0, %r11, 16;
    mov.b32 %rs0, %r0;
    shr.s32 %rs0, %rs0, 16;             // sign-extended I
    mov.b32 %rs1, %r11;
    shr.s32 %rs1, %rs1, 16;             // sign-extended Q
    cvt.rn.f32.s32 %f0, %rs0;
    cvt.rn.f32.s32 %f1, %rs1;

    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];          // w = win[n]

    mul.f32 %f0, %f0, %f2;
    mul.f32 %f1, %f1, %f2;

    mul.wide.u32 %rd8, %r3, 4;
    add.u64 %rd9, %rd2, %rd8;
    add.u64 %rd10, %rd3, %rd8;
    st.global.f32 [%rd9], %f0;
    st.global.f32 [%rd10], %f1;

L_UNPACK_END:
    ret;
}

.visible .entry k_dif_r4(
    .param .u64 p_re,
    .param .u64 p_im,
    .param .u64 p_tw,
    .param .u32 p_quarter,
    .param .u32 p_total_butts
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<36>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;      // gid
    ld.param.u32 %r4, [p_total_butts];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra L_R4_END;

    ld.param.u64 %rd0, [p_re];
    ld.param.u64 %rd1, [p_im];
    ld.param.u64 %rd2, [p_tw];
    ld.param.u32 %r5, [p_quarter];

    sub.u32 %r6, %r5, 1;                // quarter - 1
    and.b32 %r7, %r3, %r6;              // j = gid & (quarter - 1)
    sub.u32 %r8, %r3, %r7;              // gid - j
    shl.b32 %r8, %r8, 2;                // (gid - j) << 2
    add.u32 %r9, %r8, %r7;              // i0
    add.u32 %r10, %r9, %r5;             // i1
    add.u32 %r11, %r10, %r5;            // i2
    add.u32 %r12, %r11, %r5;            // i3

    mul.wide.u32 %rd3, %r9, 4;
    mul.wide.u32 %rd4, %r10, 4;
    mul.wide.u32 %rd5, %r11, 4;
    mul.wide.u32 %rd6, %r12, 4;

    add.u64 %rd7, %rd0, %rd3;           // &re[i0]
    add.u64 %rd8, %rd1, %rd3;           // &im[i0]
    add.u64 %rd9, %rd0, %rd4;           // &re[i1]
    add.u64 %rd10, %rd1, %rd4;          // &im[i1]
    add.u64 %rd11, %rd0, %rd5;          // &re[i2]
    add.u64 %rd12, %rd1, %rd5;          // &im[i2]
    add.u64 %rd13, %rd0, %rd6;          // &re[i3]
    add.u64 %rd14, %rd1, %rd6;          // &im[i3]

    ld.global.f32 %f0, [%rd7];          // ar
    ld.global.f32 %f1, [%rd8];          // ai
    ld.global.f32 %f2, [%rd9];          // br
    ld.global.f32 %f3, [%rd10];         // bi
    ld.global.f32 %f4, [%rd11];         // cr
    ld.global.f32 %f5, [%rd12];         // ci
    ld.global.f32 %f6, [%rd13];         // dr
    ld.global.f32 %f7, [%rd14];         // di

    add.f32 %f8, %f0, %f4;              // s0r = ar + cr
    add.f32 %f9, %f1, %f5;              // s0i = ai + ci
    sub.f32 %f10, %f0, %f4;             // d0r = ar - cr
    sub.f32 %f11, %f1, %f5;             // d0i = ai - ci
    add.f32 %f12, %f2, %f6;             // s1r = br + dr
    add.f32 %f13, %f3, %f7;             // s1i = bi + di
    sub.f32 %f14, %f2, %f6;             // d1r = br - dr
    sub.f32 %f15, %f3, %f7;             // d1i = bi - di

    add.f32 %f16, %f8, %f12;            // y0r = s0r + s1r
    add.f32 %f17, %f9, %f13;            // y0i = s0i + s1i
    sub.f32 %f18, %f8, %f12;            // u1r = s0r - s1r
    sub.f32 %f19, %f9, %f13;            // u1i = s0i - s1i
    add.f32 %f20, %f10, %f15;           // u2r = d0r + d1i
    sub.f32 %f21, %f11, %f14;           // u2i = d0i - d1r
    sub.f32 %f22, %f10, %f15;           // u3r = d0r - d1i
    add.f32 %f23, %f11, %f14;           // u3i = d0i + d1r

    shl.b32 %r13, %r5, 1;               // quarter << 1
    add.u32 %r13, %r13, %r7;            // tw1_idx = 2*quarter + j
    add.u32 %r14, %r5, %r7;             // tw2_idx = quarter + j
    mul.wide.u32 %rd15, %r13, 8;
    mul.wide.u32 %rd16, %r14, 8;
    add.u64 %rd17, %rd2, %rd15;
    add.u64 %rd18, %rd2, %rd16;
    ld.global.v2.f32 {%f24, %f25}, [%rd17]; // w1r, w1i
    ld.global.v2.f32 {%f26, %f27}, [%rd18]; // w2r, w2i

    // w3 = w1 * w2
    mul.f32 %f30, %f25, %f27;
    neg.f32 %f30, %f30;
    fma.rn.f32 %f28, %f24, %f26, %f30;  // w3r
    mul.f32 %f31, %f25, %f26;
    fma.rn.f32 %f29, %f24, %f27, %f31;  // w3i

    // Slot 0: y0
    st.global.f32 [%rd7], %f16;
    st.global.f32 [%rd8], %f17;

    // Slot 1: u1 * w2
    mul.f32 %f30, %f19, %f27;
    neg.f32 %f30, %f30;
    fma.rn.f32 %f32, %f18, %f26, %f30;
    mul.f32 %f31, %f19, %f26;
    fma.rn.f32 %f33, %f18, %f27, %f31;
    st.global.f32 [%rd9], %f32;
    st.global.f32 [%rd10], %f33;

    // Slot 2: u2 * w1
    mul.f32 %f30, %f21, %f25;
    neg.f32 %f30, %f30;
    fma.rn.f32 %f32, %f20, %f24, %f30;
    mul.f32 %f31, %f21, %f24;
    fma.rn.f32 %f33, %f20, %f25, %f31;
    st.global.f32 [%rd11], %f32;
    st.global.f32 [%rd12], %f33;

    // Slot 3: u3 * w3
    mul.f32 %f30, %f23, %f29;
    neg.f32 %f30, %f30;
    fma.rn.f32 %f32, %f22, %f28, %f30;
    mul.f32 %f31, %f23, %f28;
    fma.rn.f32 %f33, %f22, %f29, %f31;
    st.global.f32 [%rd13], %f32;
    st.global.f32 [%rd14], %f33;

L_R4_END:
    ret;
}

.visible .entry k_dif_r2(
    .param .u64 p_re,
    .param .u64 p_im,
    .param .u64 p_tw,
    .param .u32 p_half,
    .param .u32 p_total_butts
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;      // gid
    ld.param.u32 %r4, [p_total_butts];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra L_R2_END;

    ld.param.u64 %rd0, [p_re];
    ld.param.u64 %rd1, [p_im];
    ld.param.u64 %rd2, [p_tw];
    ld.param.u32 %r5, [p_half];

    sub.u32 %r6, %r5, 1;
    and.b32 %r7, %r3, %r6;              // j = gid & (half - 1)
    shl.b32 %r8, %r3, 1;
    sub.u32 %r8, %r8, %r7;              // i0 = (gid << 1) - j
    add.u32 %r9, %r8, %r5;              // i1 = i0 + half

    mul.wide.u32 %rd3, %r8, 4;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd0, %rd3;           // &re[i0]
    add.u64 %rd6, %rd1, %rd3;           // &im[i0]
    add.u64 %rd7, %rd0, %rd4;           // &re[i1]
    add.u64 %rd8, %rd1, %rd4;           // &im[i1]

    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];

    add.f32 %f4, %f0, %f2;              // sr
    add.f32 %f5, %f1, %f3;              // si
    sub.f32 %f6, %f0, %f2;              // dr
    sub.f32 %f7, %f1, %f3;              // di

    add.u32 %r10, %r5, %r7;             // tw_idx = half + j
    mul.wide.u32 %rd9, %r10, 8;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.v2.f32 {%f8, %f9}, [%rd10]; // wr, wi

    mul.f32 %f10, %f7, %f9;
    neg.f32 %f10, %f10;
    fma.rn.f32 %f11, %f6, %f8, %f10;    // dr*wr - di*wi
    mul.f32 %f12, %f7, %f8;
    fma.rn.f32 %f13, %f6, %f9, %f12;    // dr*wi + di*wr

    st.global.f32 [%rd5], %f4;
    st.global.f32 [%rd6], %f5;
    st.global.f32 [%rd7], %f11;
    st.global.f32 [%rd8], %f13;

L_R2_END:
    ret;
}

.visible .entry k_dif_inner512_power(
    .param .u64 p_re,
    .param .u64 p_im,
    .param .u64 p_tw,
    .param .u32 p_inner_n,
    .param .u32 p_total_tiles
)
{
    .shared .align 4 .b8 s_re[2048];
    .shared .align 4 .b8 s_im[2048];
    .reg .pred %p<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    mov.u32 %r0, %ctaid.x;              // tile_idx (uniform across CTA)
    ld.param.u32 %r1, [p_total_tiles];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra L_INNER_END;

    ld.param.u64 %rd0, [p_re];
    ld.param.u64 %rd1, [p_im];
    ld.param.u64 %rd2, [p_tw];
    ld.param.u32 %r2, [p_inner_n];
    mov.u32 %r3, %tid.x;                // lid (0..255)
    shr.u32 %r4, %r2, 1;                // half_inner
    mul.lo.u32 %r5, %r0, %r2;           // base = tile_idx * inner_n

    mov.u64 %rd3, s_re;
    mov.u64 %rd4, s_im;

    setp.lt.u32 %p1, %r3, %r4;          // lid < half_inner
    @!%p1 bra L_INNER_LOAD_DONE;

    add.u32 %r6, %r5, %r3;              // base + lid
    add.u32 %r7, %r6, %r4;              // base + lid + half_inner
    mul.wide.u32 %rd5, %r6, 4;
    mul.wide.u32 %rd6, %r7, 4;
    add.u64 %rd7, %rd0, %rd5;
    add.u64 %rd8, %rd1, %rd5;
    ld.global.f32 %f0, [%rd7];
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];

    mul.wide.u32 %rd9, %r3, 4;
    add.u32 %r8, %r3, %r4;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd11, %rd3, %rd9;
    add.u64 %rd12, %rd4, %rd9;
    st.shared.f32 [%rd11], %f0;
    st.shared.f32 [%rd12], %f1;
    add.u64 %rd11, %rd3, %rd10;
    add.u64 %rd12, %rd4, %rd10;
    st.shared.f32 [%rd11], %f2;
    st.shared.f32 [%rd12], %f3;

L_INNER_LOAD_DONE:
    bar.sync 0;                         // UNIFORM barrier

    mov.u32 %r9, %r4;                   // h = half_inner (uniform)
L_INNER_LOOP:
    setp.eq.u32 %p2, %r9, 0;
    @%p2 bra L_INNER_DONE;              // UNIFORM exit

    @!%p1 bra L_INNER_BAR;
    sub.u32 %r10, %r9, 1;
    and.b32 %r11, %r3, %r10;            // j = lid & (h - 1)
    shl.b32 %r12, %r3, 1;
    sub.u32 %r12, %r12, %r11;           // i0 = (lid << 1) - j
    add.u32 %r13, %r12, %r9;            // i1 = i0 + h

    mul.wide.u32 %rd5, %r12, 4;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd7, %rd3, %rd5;
    add.u64 %rd8, %rd4, %rd5;
    add.u64 %rd9, %rd3, %rd6;
    add.u64 %rd10, %rd4, %rd6;

    ld.shared.f32 %f0, [%rd7];
    ld.shared.f32 %f1, [%rd8];
    ld.shared.f32 %f2, [%rd9];
    ld.shared.f32 %f3, [%rd10];

    add.f32 %f4, %f0, %f2;
    add.f32 %f5, %f1, %f3;
    sub.f32 %f6, %f0, %f2;
    sub.f32 %f7, %f1, %f3;

    add.u32 %r14, %r9, %r11;            // tw_idx = h + j
    mul.wide.u32 %rd11, %r14, 8;
    add.u64 %rd12, %rd2, %rd11;
    ld.global.v2.f32 {%f8, %f9}, [%rd12];

    mul.f32 %f10, %f7, %f9;
    neg.f32 %f10, %f10;
    fma.rn.f32 %f11, %f6, %f8, %f10;
    mul.f32 %f12, %f7, %f8;
    fma.rn.f32 %f13, %f6, %f9, %f12;

    st.shared.f32 [%rd7], %f4;
    st.shared.f32 [%rd8], %f5;
    st.shared.f32 [%rd9], %f11;
    st.shared.f32 [%rd10], %f13;

L_INNER_BAR:
    bar.sync 0;                         // UNIFORM barrier
    shr.u32 %r9, %r9, 1;
    bra L_INNER_LOOP;

L_INNER_DONE:
    @!%p1 bra L_INNER_END;
    mul.wide.u32 %rd5, %r3, 4;
    add.u32 %r8, %r3, %r4;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd3, %rd5;
    add.u64 %rd8, %rd4, %rd5;
    add.u64 %rd9, %rd3, %rd6;
    add.u64 %rd10, %rd4, %rd6;

    ld.shared.f32 %f0, [%rd7];
    ld.shared.f32 %f1, [%rd8];
    ld.shared.f32 %f2, [%rd9];
    ld.shared.f32 %f3, [%rd10];

    mul.f32 %f4, %f1, %f1;
    fma.rn.f32 %f4, %f0, %f0, %f4;
    mul.f32 %f5, %f3, %f3;
    fma.rn.f32 %f5, %f2, %f2, %f5;

    add.u32 %r6, %r5, %r3;
    add.u32 %r7, %r6, %r4;
    mul.wide.u32 %rd11, %r6, 4;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd0, %rd11;
    add.u64 %rd14, %rd0, %rd12;
    st.global.f32 [%rd13], %f4;
    st.global.f32 [%rd14], %f5;

L_INNER_END:
    ret;
}

.visible .entry k_reduce_power_segments(
    .param .u64 p_pwr,
    .param .u64 p_out_tot,
    .param .u64 p_out_wf,
    .param .u32 p_nfft,
    .param .u32 p_log2_n,
    .param .u32 p_num_blocks,
    .param .u32 p_bpr,
    .param .u32 p_sub_init,
    .param .u32 p_sub_segs
)
{
    .reg .pred %p<7>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<18>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;      // k
    ld.param.u32 %r4, [p_nfft];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra L_RED_END;

    ld.param.u64 %rd0, [p_pwr];
    ld.param.u64 %rd1, [p_out_tot];
    ld.param.u64 %rd2, [p_out_wf];
    ld.param.u32 %r5, [p_log2_n];
    ld.param.u32 %r6, [p_num_blocks];
    ld.param.u32 %r7, [p_bpr];
    ld.param.u32 %r8, [p_sub_init];
    ld.param.u32 %r9, [p_sub_segs];

    // Bit-reversal unscrambling: br = brev(k) >> (32 - log2_n)
    brev.b32 %r10, %r3;
    mov.u32 %r11, 32;
    sub.u32 %r11, %r11, %r5;
    shr.u32 %r12, %r10, %r11;           // br

    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd0, %rd3;           // pwr_ptr = p_pwr + br*4
    mul.wide.u32 %rd5, %r4, 4;          // stride = nfft*4

    mov.f32 %f0, 0f00000000;            // tot_s
    mov.f32 %f1, 0f00000000;            // tot_c
    mov.f32 %f2, 0f00000000;            // seg_s
    mov.f32 %f3, 0f00000000;            // seg_c

    setp.gt.u32 %p1, %r7, 0;            // has_wf = (bpr > 0)
    mov.u32 %r13, 0;                    // cur_seg = 0
    sub.u32 %r14, %r7, %r8;             // seg_rem = bpr - sub_init
    mov.u32 %r15, 0;                    // b = 0

L_RED_LOOP:
    setp.ge.u32 %p2, %r15, %r6;
    @%p2 bra L_RED_LOOP_DONE;

    ld.global.f32 %f4, [%rd4];          // val
    add.u64 %rd4, %rd4, %rd5;

    // Neumaier update: (tot_s, tot_c) += val
    add.rn.f32 %f5, %f0, %f4;           // t = tot_s + val
    abs.f32 %f6, %f0;
    abs.f32 %f7, %f4;
    setp.ge.f32 %p3, %f6, %f7;
    sub.rn.f32 %f8, %f0, %f5;
    add.rn.f32 %f9, %f8, %f4;           // (tot_s - t) + val
    sub.rn.f32 %f10, %f4, %f5;
    add.rn.f32 %f11, %f10, %f0;         // (val - t) + tot_s
    selp.f32 %f12, %f9, %f11, %p3;
    add.rn.f32 %f1, %f1, %f12;
    mov.f32 %f0, %f5;

    @!%p1 bra L_RED_NEXT;

    // Neumaier update: (seg_s, seg_c) += val
    add.rn.f32 %f5, %f2, %f4;
    abs.f32 %f6, %f2;
    setp.ge.f32 %p4, %f6, %f7;
    sub.rn.f32 %f8, %f2, %f5;
    add.rn.f32 %f9, %f8, %f4;
    sub.rn.f32 %f10, %f4, %f5;
    add.rn.f32 %f11, %f10, %f2;
    selp.f32 %f12, %f9, %f11, %p4;
    add.rn.f32 %f3, %f3, %f12;
    mov.f32 %f2, %f5;

    sub.u32 %r14, %r14, 1;
    setp.ne.u32 %p5, %r14, 0;
    @%p5 bra L_RED_NEXT;

    // Flush completed waterfall segment
    mad.lo.u32 %r16, %r13, %r4, %r3;    // cur_seg * nfft + k
    mul.wide.u32 %rd6, %r16, 8;
    add.u64 %rd7, %rd2, %rd6;
    st.global.v2.f32 [%rd7], {%f2, %f3};

    add.u32 %r13, %r13, 1;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r14, %r7;

L_RED_NEXT:
    add.u32 %r15, %r15, 1;
    bra L_RED_LOOP;

L_RED_LOOP_DONE:
    mul.wide.u32 %rd8, %r3, 8;
    add.u64 %rd9, %rd1, %rd8;
    st.global.v2.f32 [%rd9], {%f0, %f1};

    @!%p1 bra L_RED_END;
    setp.ge.u32 %p6, %r13, %r9;
    @%p6 bra L_RED_END;

    mad.lo.u32 %r16, %r13, %r4, %r3;
    mul.wide.u32 %rd6, %r16, 8;
    add.u64 %rd7, %rd2, %rd6;
    st.global.v2.f32 [%rd7], {%f2, %f3};

L_RED_END:
    ret;
}

.visible .entry k_wf_downsample_db(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_src_rows,
    .param .u32 p_src_cols,
    .param .u32 p_out_w,
    .param .u32 p_out_h,
    .param .f32 p_db_offset
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;      // c

    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ntid.y;
    mov.u32 %r6, %tid.y;
    mad.lo.u32 %r7, %r4, %r5, %r6;      // r

    ld.param.u32 %r8, [p_out_w];
    ld.param.u32 %r9, [p_out_h];
    setp.ge.u32 %p0, %r3, %r8;
    setp.ge.u32 %p1, %r7, %r9;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_WF_END;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r10, [p_src_rows];
    ld.param.u32 %r11, [p_src_cols];
    ld.param.f32 %f0, [p_db_offset];

    // r0 = (r * src_rows) / out_h, r1 = min(src_rows, max(r0+1, ((r+1)*src_rows)/out_h))
    cvt.u64.u32 %rd2, %r9;              // out_h
    mul.wide.u32 %rd3, %r7, %r10;
    div.u64 %rd3, %rd3, %rd2;
    cvt.u32.u64 %r12, %rd3;             // r0

    add.u32 %r13, %r7, 1;
    mul.wide.u32 %rd4, %r13, %r10;
    div.u64 %rd4, %rd4, %rd2;
    cvt.u32.u64 %r14, %rd4;             // r1_raw
    add.u32 %r15, %r12, 1;
    max.u32 %r14, %r14, %r15;
    min.u32 %r14, %r14, %r10;           // r1

    // c0 = (c * src_cols) / out_w, c1 = min(src_cols, max(c0+1, ((c+1)*src_cols)/out_w))
    cvt.u64.u32 %rd5, %r8;              // out_w
    mul.wide.u32 %rd6, %r3, %r11;
    div.u64 %rd6, %rd6, %rd5;
    cvt.u32.u64 %r16, %rd6;             // c0

    add.u32 %r17, %r3, 1;
    mul.wide.u32 %rd7, %r17, %r11;
    div.u64 %rd7, %rd7, %rd5;
    cvt.u32.u64 %r18, %rd7;             // c1_raw
    add.u32 %r19, %r16, 1;
    max.u32 %r18, %r18, %r19;
    min.u32 %r18, %r18, %r11;           // c1

    mov.f32 %f1, 0f00000000;            // peak = 0.0f
    mov.u32 %r20, %r12;                 // sr = r0

L_WF_ROW:
    setp.ge.u32 %p2, %r20, %r14;
    @%p2 bra L_WF_DONE_POOL;

    mul.wide.u32 %rd8, %r20, %r11;      // sr * src_cols
    mov.u32 %r21, %r16;                 // sc = c0

L_WF_COL:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_WF_NEXT_ROW;

    cvt.u64.u32 %rd9, %r21;
    add.u64 %rd10, %rd8, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd0, %rd10;
    ld.global.f32 %f2, [%rd11];
    setp.gt.f32 %p4, %f2, %f1;
    selp.f32 %f1, %f2, %f1, %p4;

    add.u32 %r21, %r21, 1;
    bra L_WF_COL;

L_WF_NEXT_ROW:
    add.u32 %r20, %r20, 1;
    bra L_WF_ROW;

L_WF_DONE_POOL:
    mov.f32 %f3, 0fc2f00000;            // -120.0f
    setp.gt.f32 %p5, %f1, 0f00000000;
    @!%p5 bra L_WF_STORE;

    lg2.approx.f32 %f4, %f1;
    fma.rn.f32 %f5, %f4, 0f4040a8c1, %f0; // 10*log10(2)*log2(peak) + db_offset
    max.f32 %f3, %f5, 0fc2f00000;

L_WF_STORE:
    mul.wide.u32 %rd12, %r7, %r8;       // r * out_w
    cvt.u64.u32 %rd13, %r3;
    add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd12;
    st.global.f32 [%rd13], %f3;

L_WF_END:
    ret;
}
)PTX";

class CudaComputeBackend final : public IGpuComputeBackend {
public:
    CudaComputeBackend() = default;
    ~CudaComputeBackend() override { cleanup(); }

    bool init(std::string& probe_log) {
#ifdef _WIN32
        lib_ = LoadLibraryW(L"nvcuda.dll");
        if (!lib_) {
            probe_log += "CUDA: nvcuda.dll not found (no NVIDIA driver installed).\n";
            return false;
        }
        auto load_sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(lib_, name));
        };
#else
        lib_ = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) {
            lib_ = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!lib_) {
            probe_log += "CUDA: libcuda.so.1 not found (no NVIDIA driver installed).\n";
            return false;
        }
        auto load_sym = [&](const char* name) -> void* {
            return dlsym(lib_, name);
        };
#endif

        cu_.cuInit = reinterpret_cast<PFN_cuInit>(load_sym("cuInit"));
        cu_.cuDriverGetVersion = reinterpret_cast<PFN_cuDriverGetVersion>(load_sym("cuDriverGetVersion"));
        cu_.cuDeviceGetCount = reinterpret_cast<PFN_cuDeviceGetCount>(load_sym("cuDeviceGetCount"));
        cu_.cuDeviceGet = reinterpret_cast<PFN_cuDeviceGet>(load_sym("cuDeviceGet"));
        cu_.cuDeviceGetName = reinterpret_cast<PFN_cuDeviceGetName>(load_sym("cuDeviceGetName"));
        cu_.cuDeviceGetAttribute = reinterpret_cast<PFN_cuDeviceGetAttribute>(load_sym("cuDeviceGetAttribute"));
        cu_.cuDeviceTotalMem_v2 = reinterpret_cast<PFN_cuDeviceTotalMem_v2>(load_sym("cuDeviceTotalMem_v2"));
        cu_.cuCtxCreate_v2 = reinterpret_cast<PFN_cuCtxCreate_v2>(load_sym("cuCtxCreate_v2"));
        cu_.cuCtxDestroy_v2 = reinterpret_cast<PFN_cuCtxDestroy_v2>(load_sym("cuCtxDestroy_v2"));
        cu_.cuCtxPushCurrent_v2 = reinterpret_cast<PFN_cuCtxPushCurrent_v2>(load_sym("cuCtxPushCurrent_v2"));
        cu_.cuCtxPopCurrent_v2 = reinterpret_cast<PFN_cuCtxPopCurrent_v2>(load_sym("cuCtxPopCurrent_v2"));
        cu_.cuModuleLoadDataEx = reinterpret_cast<PFN_cuModuleLoadDataEx>(load_sym("cuModuleLoadDataEx"));
        cu_.cuModuleUnload = reinterpret_cast<PFN_cuModuleUnload>(load_sym("cuModuleUnload"));
        cu_.cuModuleGetFunction = reinterpret_cast<PFN_cuModuleGetFunction>(load_sym("cuModuleGetFunction"));
        cu_.cuMemAlloc_v2 = reinterpret_cast<PFN_cuMemAlloc_v2>(load_sym("cuMemAlloc_v2"));
        cu_.cuMemFree_v2 = reinterpret_cast<PFN_cuMemFree_v2>(load_sym("cuMemFree_v2"));
        cu_.cuMemcpyHtoD_v2 = reinterpret_cast<PFN_cuMemcpyHtoD_v2>(load_sym("cuMemcpyHtoD_v2"));
        cu_.cuMemcpyDtoH_v2 = reinterpret_cast<PFN_cuMemcpyDtoH_v2>(load_sym("cuMemcpyDtoH_v2"));
        cu_.cuLaunchKernel = reinterpret_cast<PFN_cuLaunchKernel>(load_sym("cuLaunchKernel"));
        cu_.cuCtxSynchronize = reinterpret_cast<PFN_cuCtxSynchronize>(load_sym("cuCtxSynchronize"));

        if (!cu_.all_required_loaded()) {
            probe_log += "CUDA: missing required _v2 Driver API symbols.\n";
            cleanup();
            return false;
        }

        CUresult r = cu_.cuInit(0);
        if (r != CUDA_SUCCESS) {
            probe_log += "CUDA: cuInit failed (code=" + std::to_string(r) + ").\n";
            cleanup();
            return false;
        }

        int count = 0;
        r = cu_.cuDeviceGetCount(&count);
        if (r != CUDA_SUCCESS || count <= 0) {
            probe_log += "CUDA: no CUDA devices found (count=" + std::to_string(count) + ").\n";
            cleanup();
            return false;
        }

        int best_ord = -1;
        int best_cc = -1;
        int best_cc_major = 0;
        int best_cc_minor = 0;
        size_t best_vram = 0;
        int best_sm = 0;
        std::string best_name;

        for (int i = 0; i < count; ++i) {
            CUdevice dev = 0;
            if (cu_.cuDeviceGet(&dev, i) != CUDA_SUCCESS) continue;

            int cc_maj = 0, cc_min = 0, sm_cnt = 0;
            if (cu_.cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
                cu_.cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
                continue;
            }
            cu_.cuDeviceGetAttribute(&sm_cnt, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);

            char name_buf[256] = {};
            cu_.cuDeviceGetName(name_buf, sizeof(name_buf) - 1, dev);
            size_t vram = 0;
            cu_.cuDeviceTotalMem_v2(&vram, dev);

            if (cc_maj < 5) {
                probe_log += "CUDA: skipping '" + std::string(name_buf) + "' (CC " +
                             std::to_string(cc_maj) + "." + std::to_string(cc_min) + " < 5.0).\n";
                continue;
            }

            const int cc_score = cc_maj * 100 + cc_min;
            if (cc_score > best_cc ||
                (cc_score == best_cc && vram > best_vram) ||
                (cc_score == best_cc && vram == best_vram && sm_cnt > best_sm)) {
                best_ord = i;
                best_cc = cc_score;
                best_cc_major = cc_maj;
                best_cc_minor = cc_min;
                best_vram = vram;
                best_sm = sm_cnt;
                best_name = name_buf[0] ? std::string(name_buf) : "NVIDIA CUDA GPU";
            }
        }

        if (best_ord < 0) {
            probe_log += "CUDA: no NVIDIA GPU with Compute Capability >= 5.0 found.\n";
            cleanup();
            return false;
        }

        CUdevice chosen_dev = 0;
        if (cu_.cuDeviceGet(&chosen_dev, best_ord) != CUDA_SUCCESS) {
            cleanup();
            return false;
        }

        r = cu_.cuCtxCreate_v2(&ctx_, 0, chosen_dev);
        if (r != CUDA_SUCCESS || !ctx_) {
            probe_log += "CUDA: cuCtxCreate_v2 failed (code=" + std::to_string(r) + ").\n";
            cleanup();
            return false;
        }

        int drv_ver = 0;
        if (cu_.cuDriverGetVersion && cu_.cuDriverGetVersion(&drv_ver) != CUDA_SUCCESS) {
            drv_ver = 0;
        }

        // Dynamic PTX header tailored to both the GPU's Compute Capability and CUDA driver PTX ISA level
        std::string ptx_header;
        if (best_cc_major > 7 || (best_cc_major == 7 && best_cc_minor >= 5)) {
            if (drv_ver == 0 || drv_ver >= 10020) {
                ptx_header = ".version 6.5\n.target sm_75\n.address_size 64\n\n";
            } else if (drv_ver >= 10000) {
                ptx_header = ".version 6.3\n.target sm_75\n.address_size 64\n\n";
            } else {
                ptx_header = ".version 6.0\n.target sm_60\n.address_size 64\n\n";
            }
        } else if (best_cc_major >= 6) {
            ptx_header = ".version 6.0\n.target sm_60\n.address_size 64\n\n";
        } else if (best_cc_minor >= 2) {
            ptx_header = ".version 6.0\n.target sm_52\n.address_size 64\n\n";
        } else {
            ptx_header = ".version 6.0\n.target sm_50\n.address_size 64\n\n";
        }
        std::string full_ptx = ptx_header + kCudaPtxBody;

        char err_log[4096] = {};
        int jit_opts[3] = {
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL
        };
        void* jit_vals[3] = {
            err_log,
            reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_log))),
            reinterpret_cast<void*>(static_cast<uintptr_t>(4))
        };

        r = cu_.cuModuleLoadDataEx(&mod_, full_ptx.c_str(), 3, jit_opts, jit_vals);
        // Pop creation context immediately so caller thread is unaffected
        CUcontext popped = nullptr;
        cu_.cuCtxPopCurrent_v2(&popped);

        if (r != CUDA_SUCCESS || !mod_) {
            err_log[sizeof(err_log) - 1] = '\0';
            probe_log += "CUDA: PTX JIT cuModuleLoadDataEx failed (code=" + std::to_string(r) + "): " +
                         std::string(err_log) + "\n";
            cleanup();
            return false;
        }

        bool fns_ok = false;
        {
            CtxGuard guard(cu_, ctx_);
            if (guard.ok()) {
                fns_ok =
                    (cu_.cuModuleGetFunction(&fn_unpack_, mod_, "k_unpack_window_cs16") == CUDA_SUCCESS) &&
                    (cu_.cuModuleGetFunction(&fn_r4_, mod_, "k_dif_r4") == CUDA_SUCCESS) &&
                    (cu_.cuModuleGetFunction(&fn_r2_, mod_, "k_dif_r2") == CUDA_SUCCESS) &&
                    (cu_.cuModuleGetFunction(&fn_inner_, mod_, "k_dif_inner512_power") == CUDA_SUCCESS) &&
                    (cu_.cuModuleGetFunction(&fn_reduce_, mod_, "k_reduce_power_segments") == CUDA_SUCCESS) &&
                    (cu_.cuModuleGetFunction(&fn_wf_ds_, mod_, "k_wf_downsample_db") == CUDA_SUCCESS);
            }
        }
        if (!fns_ok) {
            probe_log += "CUDA: failed to resolve PTX kernel functions.\n";
            cleanup();
            return false;
        }

        std::string drv_str = "CC " + std::to_string(best_cc_major) + "." + std::to_string(best_cc_minor);
        if (drv_ver > 0) {
            drv_str += ", CUDA " + std::to_string(drv_ver / 1000) + "." + std::to_string((drv_ver % 1000) / 10);
        }

        info_.backend = GpuBackendType::Cuda;
        info_.backend_name = "NVIDIA CUDA";
        info_.short_badge = "CUDA";
        info_.device_name = best_name;
        info_.driver_info = drv_str;
        info_.dedicated_vram_bytes = static_cast<uint64_t>(best_vram);
        info_.is_gpu = true;
        info_.is_software_emulated = false;
        info_.is_verified = false;

        probe_log += "CUDA: initialized '" + best_name + "' (" + drv_str +
                     ", " + std::to_string(best_sm) + " SMs, " +
                     std::to_string(best_vram / (1024ULL * 1024ULL)) + " MB VRAM).\n";
        ready_ = true;
        return true;
    }

    GpuBackendType type() const override { return GpuBackendType::Cuda; }
    GpuDeviceInfo device_info() const override { return info_; }
    bool is_ready() const override { return ready_; }

    bool prepare_fft(int nfft, const float* window_coeffs) override {
        if (!ready_ || !window_coeffs || !GpuComputeEngine::supports_fft_size(nfft)) {
            return false;
        }
        CtxGuard guard(cu_, ctx_);
        if (!guard.ok()) return false;

        std::vector<float> tw;
        GpuComputeEngine::build_dif_twiddles(nfft, tw);

        const size_t win_bytes = static_cast<size_t>(nfft) * sizeof(float);
        const size_t tw_bytes = tw.size() * sizeof(float);

        if (!ensure_dev_buf(d_win_, cap_win_bytes_, win_bytes)) return false;
        if (!ensure_dev_buf(d_tw_, cap_tw_bytes_, tw_bytes)) return false;

        if (cu_.cuMemcpyHtoD_v2(d_win_, window_coeffs, win_bytes) != CUDA_SUCCESS) return false;
        if (cu_.cuMemcpyHtoD_v2(d_tw_, tw.data(), tw_bytes) != CUDA_SUCCESS) return false;

        prepared_nfft_ = nfft;
        return true;
    }

    bool process_cs16_batch(
        const int16_t* raw_cs16_iq,
        size_t num_complex_samples,
        int nfft,
        int hop_samples,
        int num_blocks,
        int blocks_per_wf_row,
        int init_wf_row_blocks,
        std::vector<double>& out_chunk_total,
        std::vector<double>& out_wf_segments
    ) override {
        if (!ready_ || !raw_cs16_iq || nfft != prepared_nfft_ || num_blocks <= 0 || hop_samples <= 0 || init_wf_row_blocks < 0) {
            return false;
        }
        const size_t needed_samples = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop_samples) + static_cast<size_t>(nfft);
        if (needed_samples > num_complex_samples) return false;

        CtxGuard guard(cu_, ctx_);
        if (!guard.ok()) return false;

        const int total_wf_segs = (blocks_per_wf_row > 0)
            ? ((init_wf_row_blocks + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;
        const int base_seg = (blocks_per_wf_row > 0) ? (init_wf_row_blocks / blocks_per_wf_row) : 0;
        const int local_init = (blocks_per_wf_row > 0) ? (init_wf_row_blocks % blocks_per_wf_row) : 0;
        const int local_segs = (blocks_per_wf_row > 0)
            ? ((local_init + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;

        const size_t total_elems = static_cast<size_t>(num_blocks) * static_cast<size_t>(nfft);
        if (total_elems > 0x3FFFFFFFu || needed_samples > 0x3FFFFFFFu) return false;
        const size_t raw_bytes = needed_samples * 2 * sizeof(int16_t);
        const size_t plane_bytes = total_elems * sizeof(float);
        const size_t tot_bytes = static_cast<size_t>(nfft) * 2 * sizeof(float);
        const size_t wf_bytes = static_cast<size_t>(std::max(1, local_segs)) * static_cast<size_t>(nfft) * 2 * sizeof(float);

        if (!ensure_dev_buf(d_raw_iq_, cap_raw_bytes_, raw_bytes)) return false;
        if (!ensure_dev_buf(d_buf_re_, cap_re_bytes_, plane_bytes)) return false;
        if (!ensure_dev_buf(d_buf_im_, cap_im_bytes_, plane_bytes)) return false;
        if (!ensure_dev_buf(d_out_tot_, cap_tot_bytes_, tot_bytes)) return false;
        if (!ensure_dev_buf(d_out_wf_, cap_wf_bytes_, wf_bytes)) return false;

        if (cu_.cuMemcpyHtoD_v2(d_raw_iq_, raw_cs16_iq, raw_bytes) != CUDA_SUCCESS) return false;

        // 1. Unpack CS16 + window
        uint32_t u_total = static_cast<uint32_t>(total_elems);
        uint32_t u_log2 = static_cast<uint32_t>(ilog2_pow2(nfft));
        uint32_t u_mask = static_cast<uint32_t>(nfft - 1);
        uint32_t u_hop = static_cast<uint32_t>(hop_samples);
        {
            void* params[] = { &d_raw_iq_, &d_win_, &d_buf_re_, &d_buf_im_, &u_total, &u_log2, &u_mask, &u_hop };
            unsigned int grid = (u_total + kBlockDim - 1u) / kBlockDim;
            if (cu_.cuLaunchKernel(fn_unpack_, grid, 1, 1, kBlockDim, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                return false;
            }
        }

        // 2. Outer Radix-4 and optional Radix-2 DIF stages
        const int inner_n = std::min(nfft, 512);
        int span = nfft;
        while (span >= inner_n * 4) {
            uint32_t quarter = static_cast<uint32_t>(span / 4);
            uint32_t total_butts = static_cast<uint32_t>(total_elems / 4);
            void* params[] = { &d_buf_re_, &d_buf_im_, &d_tw_, &quarter, &total_butts };
            unsigned int grid = (total_butts + kBlockDim - 1u) / kBlockDim;
            if (cu_.cuLaunchKernel(fn_r4_, grid, 1, 1, kBlockDim, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                return false;
            }
            span /= 4;
        }

        if (span == inner_n * 2) {
            uint32_t half_span = static_cast<uint32_t>(span / 2);
            uint32_t total_butts = static_cast<uint32_t>(total_elems / 2);
            void* params[] = { &d_buf_re_, &d_buf_im_, &d_tw_, &half_span, &total_butts };
            unsigned int grid = (total_butts + kBlockDim - 1u) / kBlockDim;
            if (cu_.cuLaunchKernel(fn_r2_, grid, 1, 1, kBlockDim, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                return false;
            }
        }

        // 3. Inner 512 shared-memory tile + |X|^2 -> buf_re
        {
            uint32_t u_inner = static_cast<uint32_t>(inner_n);
            uint32_t u_tiles = static_cast<uint32_t>(total_elems / static_cast<size_t>(inner_n));
            void* params[] = { &d_buf_re_, &d_buf_im_, &d_tw_, &u_inner, &u_tiles };
            if (cu_.cuLaunchKernel(fn_inner_, u_tiles, 1, 1, kBlockDim, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                return false;
            }
        }

        // 4. Neumaier reduction + bit-reversal unscrambling
        {
            uint32_t u_nfft = static_cast<uint32_t>(nfft);
            uint32_t u_blocks = static_cast<uint32_t>(num_blocks);
            uint32_t u_bpr = static_cast<uint32_t>(std::max(0, blocks_per_wf_row));
            uint32_t u_init = static_cast<uint32_t>(local_init);
            uint32_t u_segs = static_cast<uint32_t>(local_segs);
            void* params[] = { &d_buf_re_, &d_out_tot_, &d_out_wf_, &u_nfft, &u_log2, &u_blocks, &u_bpr, &u_init, &u_segs };
            unsigned int grid = (u_nfft + kBlockDim - 1u) / kBlockDim;
            if (cu_.cuLaunchKernel(fn_reduce_, grid, 1, 1, kBlockDim, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                return false;
            }
        }

        if (cu_.cuCtxSynchronize() != CUDA_SUCCESS) return false;

        host_tot_f2_.resize(static_cast<size_t>(nfft) * 2);
        if (cu_.cuMemcpyDtoH_v2(host_tot_f2_.data(), d_out_tot_, tot_bytes) != CUDA_SUCCESS) return false;

        out_chunk_total.resize(static_cast<size_t>(nfft));
        for (int k = 0; k < nfft; ++k) {
            out_chunk_total[k] = static_cast<double>(host_tot_f2_[2 * k]) + static_cast<double>(host_tot_f2_[2 * k + 1]);
        }

        if (total_wf_segs > 0) {
            const size_t read_wf_bytes = static_cast<size_t>(local_segs) * static_cast<size_t>(nfft) * 2 * sizeof(float);
            host_wf_f2_.resize(static_cast<size_t>(local_segs) * static_cast<size_t>(nfft) * 2);
            if (cu_.cuMemcpyDtoH_v2(host_wf_f2_.data(), d_out_wf_, read_wf_bytes) != CUDA_SUCCESS) return false;

            out_wf_segments.assign(static_cast<size_t>(total_wf_segs) * static_cast<size_t>(nfft), 0.0);
            for (int s = 0; s < local_segs; ++s) {
                const size_t dst_off = static_cast<size_t>(base_seg + s) * static_cast<size_t>(nfft);
                const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(nfft);
                for (int k = 0; k < nfft; ++k) {
                    out_wf_segments[dst_off + k] =
                        static_cast<double>(host_wf_f2_[2 * (src_off + k)]) +
                        static_cast<double>(host_wf_f2_[2 * (src_off + k) + 1]);
                }
            }
        } else {
            out_wf_segments.clear();
        }

        return true;
    }

    bool compute_waterfall_downsample_db(
        const float* src_power,
        int src_rows,
        int src_cols,
        int out_w,
        int out_h,
        double inv_ref_power,
        std::vector<float>& out_rel_db
    ) override {
        if (!ready_ || !src_power || src_rows <= 0 || src_cols <= 0 || out_w <= 0 || out_h <= 0 ||
            !std::isfinite(inv_ref_power) || inv_ref_power <= 0.0) {
            return false;
        }
        CtxGuard guard(cu_, ctx_);
        if (!guard.ok()) return false;

        const size_t src_elems = static_cast<size_t>(src_rows) * static_cast<size_t>(src_cols);
        const size_t dst_count = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
        if (src_elems > 0x3FFFFFFFu || dst_count > 0x3FFFFFFFu) return false;
        const size_t src_bytes = src_elems * sizeof(float);
        const size_t dst_bytes = dst_count * sizeof(float);

        if (!ensure_dev_buf(d_wf_src_, cap_wf_src_bytes_, src_bytes)) return false;
        if (!ensure_dev_buf(d_wf_dst_, cap_wf_dst_bytes_, dst_bytes)) return false;

        if (cu_.cuMemcpyHtoD_v2(d_wf_src_, src_power, src_bytes) != CUDA_SUCCESS) return false;

        uint32_t u_sr = static_cast<uint32_t>(src_rows);
        uint32_t u_sc = static_cast<uint32_t>(src_cols);
        uint32_t u_ow = static_cast<uint32_t>(out_w);
        uint32_t u_oh = static_cast<uint32_t>(out_h);
        float db_offset = static_cast<float>(10.0 * std::log10(inv_ref_power));

        void* params[] = { &d_wf_src_, &d_wf_dst_, &u_sr, &u_sc, &u_ow, &u_oh, &db_offset };
        unsigned int gx = (u_ow + 15u) / 16u;
        unsigned int gy = (u_oh + 15u) / 16u;
        if (cu_.cuLaunchKernel(fn_wf_ds_, gx, gy, 1, 16, 16, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
            return false;
        }
        if (cu_.cuCtxSynchronize() != CUDA_SUCCESS) return false;

        out_rel_db.resize(dst_count);
        if (cu_.cuMemcpyDtoH_v2(out_rel_db.data(), d_wf_dst_, dst_bytes) != CUDA_SUCCESS) return false;
        return true;
    }

private:
    struct CtxGuard {
        const CudaDriverApi& api;
        bool pushed = false;
        CtxGuard(const CudaDriverApi& a, CUcontext c) : api(a) {
            if (c && api.cuCtxPushCurrent_v2 && api.cuCtxPushCurrent_v2(c) == CUDA_SUCCESS) {
                pushed = true;
            }
        }
        ~CtxGuard() {
            if (pushed && api.cuCtxPopCurrent_v2) {
                CUcontext dummy = nullptr;
                api.cuCtxPopCurrent_v2(&dummy);
            }
        }
        bool ok() const { return pushed; }
    };

    bool ensure_dev_buf(CUdeviceptr& ptr, size_t& cap, size_t req) {
        if (ptr && cap >= req) return true;
        if (ptr) {
            cu_.cuMemFree_v2(ptr);
            ptr = 0;
            cap = 0;
        }
        const size_t alloc_bytes = std::max<size_t>(req, 64);
        if (cu_.cuMemAlloc_v2(&ptr, alloc_bytes) != CUDA_SUCCESS || !ptr) {
            ptr = 0;
            return false;
        }
        cap = alloc_bytes;
        return true;
    }

    void cleanup() {
        if (ctx_ && cu_.cuCtxPushCurrent_v2 && cu_.cuCtxPopCurrent_v2) {
            if (cu_.cuCtxPushCurrent_v2(ctx_) == CUDA_SUCCESS) {
                auto free_d = [&](CUdeviceptr& p, size_t& cap) {
                    if (p && cu_.cuMemFree_v2) {
                        cu_.cuMemFree_v2(p);
                    }
                    p = 0;
                    cap = 0;
                };
                free_d(d_win_, cap_win_bytes_);
                free_d(d_tw_, cap_tw_bytes_);
                free_d(d_raw_iq_, cap_raw_bytes_);
                free_d(d_buf_re_, cap_re_bytes_);
                free_d(d_buf_im_, cap_im_bytes_);
                free_d(d_out_tot_, cap_tot_bytes_);
                free_d(d_out_wf_, cap_wf_bytes_);
                free_d(d_wf_src_, cap_wf_src_bytes_);
                free_d(d_wf_dst_, cap_wf_dst_bytes_);
                if (mod_ && cu_.cuModuleUnload) {
                    cu_.cuModuleUnload(mod_);
                    mod_ = nullptr;
                }
                CUcontext popped = nullptr;
                cu_.cuCtxPopCurrent_v2(&popped);
            }
            if (cu_.cuCtxDestroy_v2) {
                cu_.cuCtxDestroy_v2(ctx_);
            }
            ctx_ = nullptr;
        }
        fn_unpack_ = nullptr;
        fn_r4_ = nullptr;
        fn_r2_ = nullptr;
        fn_inner_ = nullptr;
        fn_reduce_ = nullptr;
        fn_wf_ds_ = nullptr;
        cap_win_bytes_ = 0;
        cap_tw_bytes_ = 0;
        cap_raw_bytes_ = 0;
        cap_re_bytes_ = 0;
        cap_im_bytes_ = 0;
        cap_tot_bytes_ = 0;
        cap_wf_bytes_ = 0;
        cap_wf_src_bytes_ = 0;
        cap_wf_dst_bytes_ = 0;
        prepared_nfft_ = 0;
        ready_ = false;
        cu_ = CudaDriverApi{};
        if (lib_) {
#ifdef _WIN32
            FreeLibrary(lib_);
#else
            dlclose(lib_);
#endif
            lib_ = nullptr;
        }
    }

#ifdef _WIN32
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    CudaDriverApi cu_;
    GpuDeviceInfo info_;
    bool ready_ = false;
    int prepared_nfft_ = 0;

    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    CUfunction fn_unpack_ = nullptr;
    CUfunction fn_r4_ = nullptr;
    CUfunction fn_r2_ = nullptr;
    CUfunction fn_inner_ = nullptr;
    CUfunction fn_reduce_ = nullptr;
    CUfunction fn_wf_ds_ = nullptr;

    CUdeviceptr d_win_ = 0;
    CUdeviceptr d_tw_ = 0;
    CUdeviceptr d_raw_iq_ = 0;
    CUdeviceptr d_buf_re_ = 0;
    CUdeviceptr d_buf_im_ = 0;
    CUdeviceptr d_out_tot_ = 0;
    CUdeviceptr d_out_wf_ = 0;
    CUdeviceptr d_wf_src_ = 0;
    CUdeviceptr d_wf_dst_ = 0;

    size_t cap_win_bytes_ = 0;
    size_t cap_tw_bytes_ = 0;
    size_t cap_raw_bytes_ = 0;
    size_t cap_re_bytes_ = 0;
    size_t cap_im_bytes_ = 0;
    size_t cap_tot_bytes_ = 0;
    size_t cap_wf_bytes_ = 0;
    size_t cap_wf_src_bytes_ = 0;
    size_t cap_wf_dst_bytes_ = 0;

    std::vector<float> host_tot_f2_;
    std::vector<float> host_wf_f2_;
};

} // namespace

std::unique_ptr<IGpuComputeBackend> create_cuda_backend(std::string& probe_log) {
    auto backend = std::make_unique<CudaComputeBackend>();
    if (!backend->init(probe_log)) {
        return nullptr;
    }
    return backend;
}

} // namespace astro
