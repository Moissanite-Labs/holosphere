// cdqi_v4_metal.mm
// Live Apple M1 Max Metal Study for CDQI v4 (Moissanite-Labs/holosphere#31 @ d9a421b6)
//
// Implements four live Apple7 Metal components:
// 1. Hardware-native nibble-packed symmetric INT4 ([-7, +7], group-64, 36 B/group = 7.11x)
//    with fused in-register 6-stage Sylvester H_64 butterfly FWHT (W4-H64) vs plain W4 vs FP32
//    across all 9 CDQI v4 nn.Linear layers (zero Peel2, FP32 bias).
// 2. Live MTLMathModeSafe WD-CSD v6 + CSOT + RMD + Sink-Boosted ExactPivot (dh=16, 48 B/cluster,
//    variable-length partial clusters) across 3 clustering modes:
//      Mode A: CPU-parity key-ID bucketing (bc <= 16)
//      Mode B: key-ID-free time-order blocks (bc = 16)
//      Mode C: key-ID-free recursive PCA grouping (size <= 5, zero key IDs)
//    with 100% FP64 head/cluster verification and naive FP16 vs safe FP32 envelope audit.
// 3. Long-context dh=128 (272 B/cluster, H=4, B=1, T=1K..64K) live M1 Max Metal crossover sweep
//    testing WHY_PEEL.md's N*=35,575 estimate under fail-closed GPUPH P6=1, IOReport DCS DRAM &
//    GPU energy, and fresh Tick-2 AppleSMC PHPC+PMVR whole-SoC energy (smc_fallback=0).
// 4. Dual-mode portable selftest (-DHAVE_M1MAX_SENSE=0 and =1, zero external files).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 0
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else
struct m1max_sense_ctx_t { int dummy; };
struct m1max_ior_snapshot_t { int dummy; };
struct m1max_ior_delta_t {
    uint64_t gpu_energy_nj = 0, gfx_dcs_rd_bytes = 0;
    double gpu_mj_per_decode = 0.0, gpu_tok_per_joule = 0.0;
    double group13_slc_hit_rate = 0.0, gpuph_weighted_mhz = 0.0;
    int gpuph_p6_locked = 1;
};
static inline m1max_sense_ctx_t *m1max_sense_create(void) { return new m1max_sense_ctx_t{0}; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *c) { delete c; }
static inline void m1max_ior_snapshot(m1max_sense_ctx_t *, m1max_ior_snapshot_t *) {}
static inline void m1max_ior_compute_delta(const m1max_ior_snapshot_t *, const m1max_ior_snapshot_t *,
                                           uint64_t, m1max_ior_delta_t *d) { *d = {}; d->gpuph_p6_locked = 1; }
static inline uint64_t m1max_read_cntvct(void) {
    uint64_t v = 0; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
}
static inline uint64_t m1max_read_cntfrq(void) {
    uint64_t v = 0; asm volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v;
}
#endif

static NSString *const kCdqiShaders = @R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

// -------------------- Apple7 Bit-Level DAZ/FTZ-Immune Scalar Guards --------------------
static inline bool f32_is_bad(float x) {
    uint u = as_type<uint>(x);
    return (u & 0x7F800000u) == 0x7F800000u; // NaN or Inf
}
static inline bool scalar_pos_bad(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x80000000u) != 0u) return true; // negative or -0
    uint exp = (u >> 23) & 0xFFu;
    return (exp == 0u || exp == 0xFFu);       // 0, subnormal, Inf, NaN
}
static inline bool scalar_nonneg_bad(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return false; // +0 or -0 OK
    if ((u & 0x80000000u) != 0u) return true;  // rejects negative subnormals (-2^-149)!
    return (u & 0x7F800000u) == 0x7F800000u;   // rejects +Inf / NaN
}
static inline float bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }

// -------------------- 1. Register-Only 6-Stage Sylvester H_64 Butterfly --------------------
// 32 lanes hold a = x[l], b = x[l + 32]. 5 simd_shuffle_xor stages + 1 local pair = exact H_64!
static inline void fwht64_simd(thread float &a, thread float &b, ushort lane) {
    for (ushort s = 1u; s < 32u; s <<= 1u) {
        float pa = simd_shuffle_xor(a, s);
        float pb = simd_shuffle_xor(b, s);
        bool hi = (lane & s) != 0u;
        a = hi ? (pa - a) : (a + pa);
        b = hi ? (pb - b) : (b + pb);
    }
    float t0 = (a + b) * 0.125f;
    float t1 = (a - b) * 0.125f;
    a = t0;
    b = t1;
}

kernel void fwht64_test_kernel(
    device const float *X [[buffer(0)]],
    device float *Y       [[buffer(1)]],
    constant uint &M      [[buffer(2)]],
    uint gid              [[threadgroup_position_in_grid]],
    uint lane             [[thread_index_in_simdgroup]])
{
    if (gid >= M) return;
    float a = X[gid * 64u + lane];
    float b = X[gid * 64u + lane + 32u];
    fwht64_simd(a, b, (ushort)lane);
    Y[gid * 64u + lane] = a;
    Y[gid * 64u + lane + 32u] = b;
}

// -------------------- 2. Linear Layers: FP32 & Nibble-Packed W4 / W4-H64 --------------------
// 4 SIMDgroups per threadgroup (128 threads); each SIMDgroup computes 1 output element (m, n).
kernel void linear_fp32_metal(
    device const float *X    [[buffer(0)]],
    device const float *W    [[buffer(1)]],
    device const float *Bias [[buffer(2)]],
    device float *Y          [[buffer(3)]],
    constant uint &M         [[buffer(4)]],
    constant uint &N         [[buffer(5)]],
    constant uint &K         [[buffer(6)]],
    constant uint &has_bias  [[buffer(7)]],
    uint2 tgp                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint n = tgp.x * 4u + sg;
    uint m = tgp.y;
    if (m >= M || n >= N) return;
    device const float *xr = X + ulong(m) * K;
    device const float *wr = W + ulong(n) * K;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) acc += xr[k] * wr[k];
    float sum = simd_sum(acc);
    if (lane == 0u) Y[ulong(m) * N + n] = sum + (has_bias ? Bias[n] : 0.0f);
}

// Split-half nibble-packed INT4 [-7, +7] (biased by +7 to [0, 14]):
//   W_q4[(n * ng + g) * 32 + l] = (q[l] + 7) | ((q[l + 32] + 7) << 4)
// When use_h64 == 1, applies exact in-register 6-stage H_64 butterfly to X before dot product!
kernel void linear_w4_packed_metal(
    device const float *X    [[buffer(0)]],
    device const uchar *W_q4 [[buffer(1)]],
    device const float *W_sc [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *Y          [[buffer(4)]],
    constant uint &M         [[buffer(5)]],
    constant uint &N         [[buffer(6)]],
    constant uint &K         [[buffer(7)]],
    constant uint &has_bias  [[buffer(8)]],
    constant uint &use_h64   [[buffer(9)]],
    uint2 tgp                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint n = tgp.x * 4u + sg;
    uint m = tgp.y;
    if (m >= M || n >= N) return;
    uint ng = K / 64u;
    device const float *xr = X + ulong(m) * K;
    ulong w_base_g = ulong(n) * ng;
    float acc = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
        float a = xr[g * 64u + lane];
        float b = xr[g * 64u + lane + 32u];
        if (use_h64 != 0u) fwht64_simd(a, b, (ushort)lane);
        uchar pk = W_q4[(w_base_g + g) * 32u + lane];
        float q0 = float(int(pk & 0xFu) - 7);
        float q1 = float(int((pk >> 4) & 0xFu) - 7);
        float part = a * q0 + b * q1;
        acc += simd_sum(part) * W_sc[w_base_g + g];
    }
    if (lane == 0u) Y[ulong(m) * N + n] = acc + (has_bias ? Bias[n] : 0.0f);
}

// -------------------- 3. Live CDQI v4 dh=16 WD-CSD v6 + CSOT + Sink (MTLMathModeSafe) --------------------
// One SIMDgroup (32 threads) per (b, h) head-query. Variable-length partial clusters [s0, s1).
// Envelope: 48 B/cluster = 32 B BMinMax (16x uint16) + 4 B BScale + 4 B RMid + 4 B OMax + 4 B RmdMax.
kernel void cdqi_v6_dh16_safe(
    device const float  *Q        [[buffer(0)]],   // [BH, 16]
    device const float  *K_s      [[buffer(1)]],   // [BH, N, 16]
    device const float  *V_s      [[buffer(2)]],   // [BH, N, 16]
    device const float  *Occ_s    [[buffer(3)]],   // [BH, N]
    device const float  *Rmd_s    [[buffer(4)]],   // [BH, N]
    device const float  *Y_rec    [[buffer(5)]],   // [BH, 16]
    device const float  *GK       [[buffer(6)]],   // [BH]
    device const float  *Sink     [[buffer(7)]],   // [BH]
    device const uint   *ClOff    [[buffer(8)]],   // [BH + 1] cluster offset per head-query
    device const uint2  *Spans    [[buffer(9)]],   // [TotC] (s0, s1) within [0, N)
    device const ushort *BMinMax  [[buffer(10)]],  // [TotC, 16]
    device const float  *BScale   [[buffer(11)]],  // [TotC]
    device const float  *RMid     [[buffer(12)]],  // [TotC]
    device const float  *OMax     [[buffer(13)]],  // [TotC]
    device const float  *RmdMax   [[buffer(14)]],  // [TotC]
    device float        *UB_out   [[buffer(15)]],  // [TotC]
    device float        *Anc_out  [[buffer(16)]],  // [BH]
    device uint         *Piv_out  [[buffer(17)]],  // [BH]
    device uint         *KeptC    [[buffer(18)]],  // [BH]
    device uint         *KeptE    [[buffer(19)]],  // [BH]
    device float        *Out      [[buffer(20)]],  // [BH, 16]
    constant uint       &BH       [[buffer(21)]],
    constant uint       &N        [[buffer(22)]],
    constant float      &margin   [[buffer(23)]],
    constant uint       &fp16_env [[buffer(24)]],  // 0 = safe FP32, 1 = half body + FP32 ub, 2 = FP32 body + half(ub_raw) cast
    uint bh                       [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    if (bh >= BH) return;
    float gk = GK[bh];
    float sink = Sink[bh];
    float qv = (lane < 16u) ? Q[ulong(bh) * 16u + lane] : 0.0f;
    bool q_bad = (lane < 16u) && f32_is_bad(qv);
    bool pois = simd_any(q_bad) || scalar_pos_bad(gk) || f32_is_bad(sink) || scalar_nonneg_bad(margin);
    float q_norm = sqrt(simd_sum(qv * qv));
    if (f32_is_bad(q_norm)) pois = true;

    uint c_beg = ClOff[bh];
    uint c_end = ClOff[bh + 1u];
    uint n_c = c_end - c_beg;

    if (N == 0u || n_c == 0u) {
        if (lane < 16u) Out[ulong(bh) * 16u + lane] = pois ? NAN : Y_rec[ulong(bh) * 16u + lane];
        if (lane == 0u) { Anc_out[bh] = sink; Piv_out[bh] = 0u; KeptC[bh] = 0u; KeptE[bh] = 0u; }
        return;
    }

    // Stage 1: Screen all clusters in [c_beg, c_end)
    float best_mid = -INFINITY;
    uint best_piv = 0u;
    for (uint ci = 0u; ci < n_c; ++ci) {
        uint gc = c_beg + ci;
        float bs = BScale[gc];
        float rm = RMid[gc];
        float om = OMax[gc];
        float rmdm = RmdMax[gc];
        bool c_bad = scalar_pos_bad(bs) || scalar_nonneg_bad(rm) || f32_is_bad(om) || f32_is_bad(rmdm);
        float mc_d = 0.0f, hc_d = 0.0f;
        if (lane < 16u) {
            ushort packed = BMinMax[ulong(gc) * 16u + lane];
            int lo = int(char(packed & 0xFFu));
            int hi = int(char((packed >> 8) & 0xFFu));
            if (lo > hi) c_bad = true;
            if (fp16_env == 1u) {
                half hbs = half(bs);
                mc_d = float(half(0.5h) * half(lo + hi) * hbs);
                hc_d = float(half(0.5h) * half(hi - lo) * hbs);
            } else {
                mc_d = 0.5f * float(lo + hi) * bs;
                hc_d = 0.5f * float(hi - lo) * bs;
            }
        }
        if (simd_any(c_bad)) pois = true;
        float q_mc = simd_sum(qv * mc_d);
        float box_h = simd_sum(fabs(qv) * hc_d);
        float ball_h = q_norm * (fp16_env == 1u ? float(half(rm)) : rm);
        float half_b = fmin(ball_h, box_h);
        float ub_raw = gk * (q_mc + half_b) + om + rmdm;
        float ub = (fp16_env == 2u) ? float(half(ub_raw))
                 : (fp16_env == 1u) ? ub_raw
                 : (ub_raw + fmax(1e-5f, fabs(ub_raw) * 1e-5f));
        float cmid = gk * q_mc + om + rmdm;
        if (f32_is_bad(ub) || f32_is_bad(cmid)) pois = true;
        if (lane == 0u) UB_out[gc] = ub;
        if (cmid > best_mid) { best_mid = cmid; best_piv = ci; }
    }

    // Stage 2: Sink-Boosted ExactPivot on winning cluster best_piv
    uint2 pspan = Spans[c_beg + best_piv];
    float piv_max = -INFINITY;
    device const float *kh_base = K_s + ulong(bh) * N * 16u;
    device const float *vh_base = V_s + ulong(bh) * N * 16u;
    device const float *oh_base = Occ_s + ulong(bh) * N;
    device const float *rh_base = Rmd_s + ulong(bh) * N;
    for (uint t = pspan.x; t < pspan.y; ++t) {
        float kv = (lane < 16u) ? kh_base[ulong(t) * 16u + lane] : 0.0f;
        if (simd_any((lane < 16u) && f32_is_bad(kv))) pois = true;
        float dot = simd_sum(qv * kv);
        float st = gk * dot + oh_base[t] + rh_base[t];
        if (f32_is_bad(st)) pois = true;
        piv_max = fmax(piv_max, st);
    }
    // Lower-bound outward pad on ExactPivot score so anchor <= exact FP64 max
    float piv_lo = piv_max - fmax(1e-5f, fabs(piv_max) * 1e-5f);
    float anchor = fmax(sink, piv_lo);
    if (f32_is_bad(anchor)) pois = true;
    float thresh = anchor - margin;
    if (f32_is_bad(thresh)) pois = true;

    if (lane == 0u) { Anc_out[bh] = anchor; Piv_out[bh] = best_piv; }
    if (pois) {
        if (lane < 16u) Out[ulong(bh) * 16u + lane] = NAN;
        if (lane == 0u) { KeptC[bh] = 0xFFFFFFFFu; KeptE[bh] = 0xFFFFFFFFu; }
        return;
    }

    // Stage 3: Sparse Gather + Exact Online Softmax + Markov Null Bypass
    uint kc_cnt = 0u, ke_cnt = 0u;
    float m_run = sink;
    float l_run = 1.0f;
    float acc_v = (lane < 16u) ? Y_rec[ulong(bh) * 16u + lane] : 0.0f;
    for (uint ci = 0u; ci < n_c; ++ci) {
        uint gc = c_beg + ci;
        if (UB_out[gc] >= thresh) {
            kc_cnt++;
            uint2 sp = Spans[gc];
            ke_cnt += (sp.y - sp.x);
            for (uint t = sp.x; t < sp.y; ++t) {
                float kv = (lane < 16u) ? kh_base[ulong(t) * 16u + lane] : 0.0f;
                float vv = (lane < 16u) ? vh_base[ulong(t) * 16u + lane] : 0.0f;
                float s_t = gk * simd_sum(qv * kv) + oh_base[t] + rh_base[t];
                float mn = fmax(m_run, s_t);
                float al = exp(m_run - mn);
                float wt = exp(s_t - mn);
                l_run = l_run * al + wt;
                acc_v = acc_v * al + vv * wt;
                m_run = mn;
            }
        }
    }
    if (lane == 0u) { KeptC[bh] = kc_cnt; KeptE[bh] = ke_cnt; }
    if (lane < 16u) Out[ulong(bh) * 16u + lane] = (kc_cnt == 0u) ? Y_rec[ulong(bh) * 16u + lane] : (acc_v / l_run);
}

// -------------------- 4. Long-Context dh=128 (272 B/cluster, H=4, T=1K..64K) --------------------
kernel void cdqi_dense_bf16_dh128(
    device const float  *Q      [[buffer(0)]],   // [H, 128]
    device const ushort *K_bf   [[buffer(1)]],   // [H, N, 128]
    device const ushort *V_bf   [[buffer(2)]],   // [H, N, 128]
    device const float  *Occ    [[buffer(3)]],   // [H, N]
    device const float  *Rmd    [[buffer(4)]],   // [H, N]
    device float        *PartO  [[buffer(5)]],   // [H, nSp, 128]
    device float2       *PartML [[buffer(6)]],   // [H, nSp]
    constant uint       &H      [[buffer(7)]],
    constant uint       &N      [[buffer(8)]],
    constant uint       &nSp    [[buffer(9)]],
    constant float      &gk     [[buffer(10)]],
    uint2 tgp                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    uint sp = tgp.x, h = tgp.y;
    if (h >= H || sp >= nSp) return;
    uint chunk = (N + nSp - 1u) / nSp;
    uint t0 = sp * chunk;
    uint t1 = min(N, t0 + chunk);

    threadgroup float sq[128];
    sq[tid] = Q[ulong(h) * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -INFINITY, l_run = 0.0f, acc = 0.0f;
    device const ushort *kh = K_bf + ulong(h) * N * 128u;
    device const ushort *vh = V_bf + ulong(h) * N * 128u;
    device const float  *oh = Occ  + ulong(h) * N;
    device const float  *rh = Rmd  + ulong(h) * N;

    threadgroup float s_red[4];
    uint sg = tid >> 5u, lane = tid & 31u;
    for (uint t = t0; t < t1; ++t) {
        float prod = sq[tid] * bf16_to_f32(kh[ulong(t) * 128u + tid]);
        float s32 = simd_sum(prod);
        if (lane == 0u) s_red[sg] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float s_log2 = (gk * dot + oh[t] + rh[t]) * 1.4426950408889634f;
        float mn = fmax(m_run, s_log2);
        float al = (m_run == -INFINITY) ? 0.0f : fast::exp2(m_run - mn);
        float wt = fast::exp2(s_log2 - mn);
        l_run = l_run * al + wt;
        acc = acc * al + bf16_to_f32(vh[ulong(t) * 128u + tid]) * wt;
        m_run = mn;
    }
    ulong po = (ulong(h) * nSp + sp) * 128u + tid;
    PartO[po] = acc;
    if (tid == 0u) PartML[ulong(h) * nSp + sp] = float2(m_run, l_run);
}

// 272 B/cluster safe screen (MTLMathModeSafe): 4 SIMDgroups per TG process 4 clusters in parallel
kernel void cdqi_v6_screen_dh128(
    device const float  *Q       [[buffer(0)]],   // [H, 128]
    device const ushort *BMinMax [[buffer(1)]],   // [H, C, 128]
    device const float  *BScale  [[buffer(2)]],   // [H, C]
    device const float  *RMid    [[buffer(3)]],   // [H, C]
    device const float  *OMax    [[buffer(4)]],   // [H, C]
    device const float  *RmdMax  [[buffer(5)]],   // [H, C]
    device float        *UB      [[buffer(6)]],   // [H, C]
    device float        *PMid    [[buffer(7)]],   // [H, s_scr]
    device uint         *PMPiv   [[buffer(8)]],   // [H, s_scr]
    device uint         *PPois   [[buffer(9)]],   // [H, s_scr]
    constant uint       &H       [[buffer(10)]],
    constant uint       &C       [[buffer(11)]],
    constant uint       &s_scr   [[buffer(12)]],
    constant float      &gk      [[buffer(13)]],
    uint2 tgp                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    uint sp = tgp.x, h = tgp.y;
    if (h >= H || sp >= s_scr) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint c_per = (C + s_scr - 1u) / s_scr;
    uint c0 = sp * c_per, c1 = min(C, c0 + c_per);

    float q0 = Q[ulong(h) * 128u + lane];
    float q1 = Q[ulong(h) * 128u + lane + 32u];
    float q2 = Q[ulong(h) * 128u + lane + 64u];
    float q3 = Q[ulong(h) * 128u + lane + 96u];
    bool q_bad = f32_is_bad(q0) || f32_is_bad(q1) || f32_is_bad(q2) || f32_is_bad(q3);
    bool pois = simd_any(q_bad) || scalar_pos_bad(gk);
    float qn = sqrt(simd_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3));
    if (f32_is_bad(qn)) pois = true;

    float best_m = -INFINITY;
    uint best_c = c0;
    ulong hC = ulong(h) * C;

    for (uint c = c0 + sg; c < c1; c += 4u) {
        ulong hc = hC + c;
        float bs = BScale[hc], rm = RMid[hc], om = OMax[hc], rmdm = RmdMax[hc];
        bool cb = scalar_pos_bad(bs) || scalar_nonneg_bad(rm) || f32_is_bad(om) || f32_is_bad(rmdm);
        device const ushort *bm = BMinMax + hc * 128u;
        ushort p0 = bm[lane], p1 = bm[lane + 32u], p2 = bm[lane + 64u], p3 = bm[lane + 96u];
        int l0 = int(char(p0 & 0xFFu)), h0 = int(char(p0 >> 8));
        int l1 = int(char(p1 & 0xFFu)), h1 = int(char(p1 >> 8));
        int l2 = int(char(p2 & 0xFFu)), h2 = int(char(p2 >> 8));
        int l3 = int(char(p3 & 0xFFu)), h3 = int(char(p3 >> 8));
        if (l0 > h0 || l1 > h1 || l2 > h2 || l3 > h3) cb = true;
        if (simd_any(cb)) pois = true;

        float qm = 0.5f * bs * (q0*float(l0+h0) + q1*float(l1+h1) + q2*float(l2+h2) + q3*float(l3+h3));
        float bh = 0.5f * bs * (fabs(q0)*float(h0-l0) + fabs(q1)*float(h1-l1) + fabs(q2)*float(h2-l2) + fabs(q3)*float(h3-l3));
        float q_mc = simd_sum(qm);
        float box_h = simd_sum(bh);
        float ub_raw = gk * (q_mc + fmin(qn * rm, box_h)) + om + rmdm;
        float ub = ub_raw + fmax(1e-4f, fabs(ub_raw) * 1e-5f);
        float cmid = gk * q_mc + om + rmdm;
        if (f32_is_bad(ub) || f32_is_bad(cmid)) pois = true;
        if (lane == 0u) UB[hc] = ub;
        if (cmid > best_m) { best_m = cmid; best_c = c; }
    }

    threadgroup float sg_m[4];
    threadgroup uint  sg_c[4];
    threadgroup uint  sg_p[4];
    if (lane == 0u) { sg_m[sg] = best_m; sg_c[sg] = best_c; sg_p[sg] = pois ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = sg_m[0]; uint fc = sg_c[0]; uint fp = sg_p[0];
        for (uint k = 1u; k < 4u; ++k) {
            fp |= sg_p[k];
            if (sg_m[k] > fm) { fm = sg_m[k]; fc = sg_c[k]; }
        }
        PMid[ulong(h) * s_scr + sp] = fm;
        PMPiv[ulong(h) * s_scr + sp] = fc;
        PPois[ulong(h) * s_scr + sp] = fp;
    }
}

kernel void cdqi_v6_compact_exactpivot_dh128(
    device const float  *Q      [[buffer(0)]],
    device const ushort *K_bf   [[buffer(1)]],
    device const float  *Occ    [[buffer(2)]],
    device const float  *Rmd    [[buffer(3)]],
    device const uint2  *Spans  [[buffer(4)]],   // [H, C] (s0, s1)
    device const float  *UB     [[buffer(5)]],   // [H, C]
    device const float  *PMid   [[buffer(6)]],   // [H, s_scr]
    device const uint   *PMPiv  [[buffer(7)]],   // [H, s_scr]
    device const uint   *PPois  [[buffer(8)]],   // [H, s_scr]
    device uint         *HBlks  [[buffer(9)]],   // [H, C]
    device uint         *HCnt   [[buffer(10)]],  // [H]
    device uint         *PivOut [[buffer(11)]],  // [H]
    device float        *AncOut [[buffer(12)]],  // [H]
    constant uint       &N      [[buffer(13)]],
    constant uint       &C      [[buffer(14)]],
    constant uint       &s_scr  [[buffer(15)]],
    constant float      &gk     [[buffer(16)]],
    constant float      &sink   [[buffer(17)]],
    constant float      &margin [[buffer(18)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    threadgroup float sq[128];
    threadgroup float s_red[4];
    threadgroup float sh_anc;
    threadgroup uint  sh_piv, sh_pois;
    threadgroup atomic_uint sh_cnt;

    sq[tid] = Q[ulong(h) * 128u + tid];
    if (tid == 0u) {
        atomic_store_explicit(&sh_cnt, 0u, memory_order_relaxed);
        uint pois = (scalar_pos_bad(gk) || f32_is_bad(sink) || scalar_nonneg_bad(margin)) ? 1u : 0u;
        float bm = -INFINITY; uint bp = 0u;
        for (uint s = 0u; s < s_scr; ++s) {
            pois |= PPois[ulong(h) * s_scr + s];
            float m = PMid[ulong(h) * s_scr + s];
            if (f32_is_bad(m)) pois = 1u;
            if (m > bm) { bm = m; bp = PMPiv[ulong(h) * s_scr + s]; }
        }
        sh_piv = bp; sh_pois = pois;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ExactPivot on winning cluster sh_piv
    uint2 psp = Spans[ulong(h) * C + sh_piv];
    device const ushort *kh = K_bf + ulong(h) * N * 128u;
    device const float  *oh = Occ  + ulong(h) * N;
    device const float  *rh = Rmd  + ulong(h) * N;
    uint sg = tid >> 5u, lane = tid & 31u;
    float pmax = -INFINITY;
    for (uint t = psp.x; t < psp.y; ++t) {
        float prod = sq[tid] * bf16_to_f32(kh[ulong(t) * 128u + tid]);
        float s32 = simd_sum(prod);
        if (lane == 0u) s_red[sg] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float st = gk * (s_red[0] + s_red[1] + s_red[2] + s_red[3]) + oh[t] + rh[t];
        if (f32_is_bad(st)) { if (tid == 0u) sh_pois = 1u; }
        else pmax = fmax(pmax, st);
    }
    if (tid == 0u) {
        float plo = pmax - fmax(1e-4f, fabs(pmax) * 1e-5f);
        float anc = fmax(sink, plo);
        if (f32_is_bad(anc)) sh_pois = 1u;
        sh_anc = anc;
        PivOut[h] = sh_piv;
        AncOut[h] = anc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh_pois != 0u) {
        if (tid == 0u) HCnt[h] = 0xFFFFFFFFu;
        return;
    }
    float thresh = sh_anc - margin;
    device const float *ubh = UB + ulong(h) * C;
    device uint *outh = HBlks + ulong(h) * C;
    for (uint c = tid; c < C; c += 128u) {
        if (ubh[c] >= thresh) {
            uint pos = atomic_fetch_add_explicit(&sh_cnt, 1u, memory_order_relaxed);
            outh[pos] = c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) HCnt[h] = atomic_load_explicit(&sh_cnt, memory_order_relaxed);
}

kernel void cdqi_v6_gather_dh128(
    device const float  *Q      [[buffer(0)]],
    device const ushort *K_bf   [[buffer(1)]],
    device const ushort *V_bf   [[buffer(2)]],
    device const float  *Occ    [[buffer(3)]],
    device const float  *Rmd    [[buffer(4)]],
    device const uint2  *Spans  [[buffer(5)]],
    device const uint   *HBlks  [[buffer(6)]],
    device const uint   *HCnt   [[buffer(7)]],
    device float        *PartO  [[buffer(8)]],
    device float2       *PartML [[buffer(9)]],
    constant uint       &N      [[buffer(10)]],
    constant uint       &C      [[buffer(11)]],
    constant uint       &maxSp  [[buffer(12)]],
    constant uint       &chkC   [[buffer(13)]],
    constant float      &gk     [[buffer(14)]],
    uint2 tgp                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    uint h = tgp.x, sp = tgp.y;
    uint cnt = HCnt[h];
    if (cnt == 0xFFFFFFFFu || cnt == 0u) {
        if (sp == 0u) {
            PartO[(ulong(h) * maxSp + sp) * 128u + tid] = (cnt == 0xFFFFFFFFu) ? NAN : 0.0f;
            if (tid == 0u) PartML[ulong(h) * maxSp + sp] = float2((cnt == 0xFFFFFFFFu) ? NAN : -INFINITY, 0.0f);
        }
        return;
    }
    uint n_sp = min(maxSp, (cnt + chkC - 1u) / chkC);
    if (sp >= n_sp) return;
    uint b_per = (cnt + n_sp - 1u) / n_sp;
    uint bi0 = sp * b_per, bi1 = min(cnt, bi0 + b_per);

    threadgroup float sq[128];
    threadgroup float s_red[4];
    sq[tid] = Q[ulong(h) * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -INFINITY, l_run = 0.0f, acc = 0.0f;
    device const ushort *kh = K_bf + ulong(h) * N * 128u;
    device const ushort *vh = V_bf + ulong(h) * N * 128u;
    device const float  *oh = Occ  + ulong(h) * N;
    device const float  *rh = Rmd  + ulong(h) * N;
    device const uint2  *sph = Spans + ulong(h) * C;
    device const uint   *blh = HBlks + ulong(h) * C;
    uint sg = tid >> 5u, lane = tid & 31u;

    for (uint bi = bi0; bi < bi1; ++bi) {
        uint2 rng = sph[blh[bi]];
        for (uint t = rng.x; t < rng.y; ++t) {
            float prod = sq[tid] * bf16_to_f32(kh[ulong(t) * 128u + tid]);
            float s32 = simd_sum(prod);
            if (lane == 0u) s_red[sg] = s32;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float dot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float s_log2 = (gk * dot + oh[t] + rh[t]) * 1.4426950408889634f;
            float mn = fmax(m_run, s_log2);
            float al = (m_run == -INFINITY) ? 0.0f : fast::exp2(m_run - mn);
            float wt = fast::exp2(s_log2 - mn);
            l_run = l_run * al + wt;
            acc = acc * al + bf16_to_f32(vh[ulong(t) * 128u + tid]) * wt;
            m_run = mn;
        }
    }
    PartO[(ulong(h) * maxSp + sp) * 128u + tid] = acc;
    if (tid == 0u) PartML[ulong(h) * maxSp + sp] = float2(m_run, l_run);
}

kernel void cdqi_stage2_reduce_dh128(
    device const float  *PartO  [[buffer(0)]],
    device const float2 *PartML [[buffer(1)]],
    device const uint   *HCnt   [[buffer(2)]],
    device const float  *Y_rec  [[buffer(3)]],
    device float        *FinO   [[buffer(4)]],
    constant uint       &maxSp  [[buffer(5)]],
    constant uint       &chkC   [[buffer(6)]],
    constant uint       &fixedSp[[buffer(7)]],
    constant float      &sink   [[buffer(8)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    uint n_sp = fixedSp;
    if (fixedSp == 0u) {
        uint cnt = HCnt[h];
        if (cnt == 0xFFFFFFFFu) { FinO[ulong(h) * 128u + tid] = NAN; return; }
        if (cnt == 0u) { FinO[ulong(h) * 128u + tid] = Y_rec[ulong(h) * 128u + tid]; return; }
        n_sp = min(maxSp, (cnt + chkC - 1u) / chkC);
    }
    // Seed with recurrent sink anchor!
    float sink_log2 = sink * 1.4426950408889634f;
    float m_run = sink_log2;
    float l_run = 1.0f;
    float acc = Y_rec[ulong(h) * 128u + tid];
    for (uint sp = 0u; sp < n_sp; ++sp) {
        float2 ml = PartML[ulong(h) * maxSp + sp];
        if (ml.y == 0.0f && ml.x == -INFINITY) continue;
        float mn = fmax(m_run, ml.x);
        float al = fast::exp2(m_run - mn);
        float bt = fast::exp2(ml.x - mn);
        l_run = l_run * al + ml.y * bt;
        acc = acc * al + PartO[(ulong(h) * maxSp + sp) * 128u + tid] * bt;
        m_run = mn;
    }
    FinO[ulong(h) * 128u + tid] = acc / l_run;
}

kernel void p6_warmup_fma(device float *buf [[buffer(0)]], constant uint &iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float a = 1.0001f + float(gid & 255u) * 1e-4f, b = 0.9999f, c = 1.0f;
    for (uint i = 0u; i < iters; ++i) { c = fma(a, b, c); a = fma(b, 0.99999f, 1e-4f); }
    if (gid < 256u) buf[gid] = c;
}
)METAL";

// -------------------- Helpers: FP32/BF16, Exact FP64 BScale, SplitMix64, SMC --------------------

static inline uint64_t splitmix64_next(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rand_uniform(uint64_t &st) { return (double)(splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0); }
static inline double rand_normal(uint64_t &st) {
    double u1 = std::max(1e-12, rand_uniform(st)), u2 = rand_uniform(st);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f = 0; std::memcpy(&f, &u, 4); return f;
}
static inline float round_to_bf16_f32(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static inline float ceil_f32(double x) {
    float f = (float)x;
    if ((double)f < x) f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    return f;
}
static inline float fp32_scale_ceil_127_exact(double amax) {
    double floor_s = std::ldexp(1.0, -120);
    float s = (float)std::max(amax / 127.0, floor_s);
    for (int step = 0; step < 8; ++step) {
        if (127.0 * (double)s >= amax) break;
        s = std::nextafterf(s, std::numeric_limits<float>::infinity());
    }
    return s;
}

// Exact Sylvester H_64 transform on CPU (matches verify_cdqi_v4.py build_hadamard_64())
static void fwht64_cpu_inplace(double x[64]) {
    for (int s = 1; s < 64; s <<= 1) {
        for (int i = 0; i < 64; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                double a = x[i + j], b = x[i + j + s];
                x[i + j] = a + b;
                x[i + j + s] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125;
}

struct PackedW4Layer {
    uint32_t N = 0, K = 0;
    bool has_bias = false, use_h64 = false;
    int min_code = 7, max_code = -7;
    uint64_t minus8_count = 0;
    id<MTLBuffer> W_fp32 = nil;
    id<MTLBuffer> W_q4 = nil;
    id<MTLBuffer> W_sc = nil;
    id<MTLBuffer> Bias = nil;
};

static PackedW4Layer pack_linear_layer(id<MTLDevice> dev, uint32_t N, uint32_t K,
                                       const float *w_src, const float *b_src, bool use_h64) {
    PackedW4Layer L;
    L.N = N; L.K = K; L.has_bias = (b_src != nullptr); L.use_h64 = use_h64;
    uint32_t ng = K / 64u;
    L.W_fp32 = [dev newBufferWithLength:(size_t)N * K * 4 options:MTLResourceStorageModeShared];
    L.W_q4   = [dev newBufferWithLength:(size_t)N * ng * 32 options:MTLResourceStorageModeShared];
    L.W_sc   = [dev newBufferWithLength:(size_t)N * ng * 4 options:MTLResourceStorageModeShared];
    L.Bias   = [dev newBufferWithLength:(b_src ? (size_t)N * 4 : 16ul) options:MTLResourceStorageModeShared];
    std::memcpy(L.W_fp32.contents, w_src, (size_t)N * K * 4);
    if (b_src) std::memcpy(L.Bias.contents, b_src, (size_t)N * 4);

    uint8_t *q4_p = (uint8_t *)L.W_q4.contents;
    float *sc_p = (float *)L.W_sc.contents;

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < ng; ++g) {
            double blk[64];
            for (uint32_t i = 0; i < 64; ++i) blk[i] = (double)w_src[(size_t)n * K + g * 64u + i];
            if (use_h64) fwht64_cpu_inplace(blk);
            double amax = 0.0;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(blk[i]));
            float sc = (float)(std::max(amax, 1e-8) / 7.0);
            sc_p[(size_t)n * ng + g] = sc;
            int q[64];
            for (int i = 0; i < 64; ++i) {
                // Round-to-nearest-even matching PyTorch torch.round
                double scaled = blk[i] / (double)sc;
                int qi = (int)std::lrint(scaled);
                if (qi == -8) L.minus8_count++;
                qi = std::max(-7, std::min(7, qi));
                q[i] = qi;
                L.min_code = std::min(L.min_code, qi);
                L.max_code = std::max(L.max_code, qi);
            }
            uint8_t *dst = q4_p + ((size_t)n * ng + g) * 32u;
            for (int l = 0; l < 32; ++l) {
                uint8_t lo = (uint8_t)(q[l] + 7);
                uint8_t hi = (uint8_t)(q[l + 32] + 7);
                dst[l] = (uint8_t)((lo & 0xFu) | ((hi & 0xFu) << 4));
            }
        }
    }
    return L;
}

// -------------------- AppleSMC Tick-#2 + P6=1 Harness --------------------

struct SmcPowerReading { double phpc_w = 0.0, pmvr_w = 0.0, soc_compute_w = 0.0; int valid = 0, fallback = 0; };
struct SmcTickTracker { uint32_t last_raw = 0u; int ticks_seen = 0; SmcPowerReading reading; };
static SmcTickTracker smc_tracker_start(m1max_sense_ctx_t *sense) {
    SmcTickTracker tr;
#if HAVE_M1MAX_SENSE
    float v = 0.0f; (void)m1max_smc_read_f32(sense, "PHPC", &v, &tr.last_raw);
#else
    (void)sense;
#endif
    return tr;
}
static bool smc_tracker_poll(m1max_sense_ctx_t *sense, SmcTickTracker &tr) {
#if HAVE_M1MAX_SENSE
    float phpc = 0.0f; uint32_t raw = 0u;
    if (m1max_smc_read_f32(sense, "PHPC", &phpc, &raw) == 0 && std::isfinite(phpc) && phpc > 0.0f) {
        if (raw != tr.last_raw) {
            tr.last_raw = raw; tr.ticks_seen++;
            if (tr.ticks_seen >= 2) {
                float pmvr = 0.0f;
                if (m1max_smc_read_f32(sense, "PMVR", &pmvr, nullptr) == 0 && std::isfinite(pmvr) && pmvr > 0.0f) {
                    tr.reading = {(double)phpc, (double)pmvr, (double)phpc + (double)pmvr, 1, 0};
                    return true;
                }
            }
        }
    }
    return false;
#else
    (void)sense; (void)tr; return true;
#endif
}

struct GpuBenchResult {
    double med_us = 0.0, min_us = 0.0, p95_us = 0.0;
    double gfx_dcs_rd_mb = 0.0, group13_slc_hit = 0.0;
    double gpu_mj = 0.0, gpu_tok_per_j = 0.0;
    double e2e_soc_mj = 0.0, e2e_soc_tpj = 0.0;
    double smc_phpc_w = 0.0, smc_pmvr_w = 0.0, smc_soc_w = 0.0;
    double gpuph_mhz = 0.0; int gpuph_p6_locked = 0, smc_fallback = 0;
};

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "PSO fail %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); std::exit(1); }
    return pso;
}

static void warmup_p6(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf) {
    uint32_t iters = 1600u;
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:28];
    for (int i = 0; i < 28; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pWarm]; [e setBuffer:scratchBuf offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cbs addObject:cb];
    }
    [cbs[20] waitUntilCompleted];
}

static GpuBenchResult run_gpu_p6_bench(
    m1max_sense_ctx_t *sense, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf,
    void (^encode_one)(id<MTLComputeCommandEncoder> e))
{
    warmup_p6(queue, pWarm, scratchBuf);
    NSMutableArray<id<MTLCommandBuffer>> *probe = [NSMutableArray arrayWithCapacity:8];
    for (int i = 0; i < 8; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode_one(e); [e endEncoding]; [cb commit]; [probe addObject:cb];
    }
    [[probe lastObject] waitUntilCompleted];
    double est_us = std::max(10.0, (probe[6].GPUEndTime - probe[6].GPUStartTime) * 1e6);
    int decodes_per_cb = std::max(1, std::min(64, (int)std::llround(4000.0 / est_us)));
    double frq = (double)m1max_read_cntfrq();

    m1max_ior_delta_t delta = {}; SmcPowerReading smc_steady = {};
    std::vector<double> us;
    int total_decodes_final = 1;
    bool locked_ok = false;

    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt > 0) usleep(300000);
        warmup_p6(queue, pWarm, scratchBuf);
        NSMutableArray<id<MTLCommandBuffer>> *pre = [NSMutableArray arrayWithCapacity:6];
        for (int i = 0; i < 6; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit]; [pre addObject:cb];
        }
        [pre[5] waitUntilCompleted];

        smc_steady = {};
        SmcTickTracker tr = smc_tracker_start(sense);
        m1max_ior_snapshot_t s0 = {}, s1 = {};
        m1max_ior_snapshot(sense, &s0);
        uint64_t t_start = m1max_read_cntvct(), t_poll = t_start;

        const int QDEPTH = 8;
        id<MTLCommandBuffer> ring[QDEPTH];
        for (int q = 0; q < QDEPTH; ++q) ring[q] = nil;
        us.clear(); int cbs_done = 0, total_decodes = 0;
        bool smc_ready = false;

        for (int i = 0; i < 2000; ++i) {
            int slot = i % QDEPTH;
            if (ring[slot] != nil) {
                [ring[slot] waitUntilCompleted];
                if (ring[slot].status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "FATAL: CB err\n"); std::exit(6); }
                double cb_us = (ring[slot].GPUEndTime - ring[slot].GPUStartTime) * 1e6;
                if (cbs_done >= 3 && cb_us > 0.0) us.push_back(cb_us / (double)decodes_per_cb);
                cbs_done++; ring[slot] = nil;
            }
            uint64_t now = m1max_read_cntvct();
            double elapsed_s = (double)(now - t_start) / frq;
            if (!smc_ready && (double)(now - t_poll) / frq >= 0.04) {
                t_poll = now;
                if (smc_tracker_poll(sense, tr)) { smc_steady = tr.reading; smc_ready = true; }
            }
            if ((smc_ready || elapsed_s >= 2.35) && i >= 20) break;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit];
            ring[slot] = cb; total_decodes += decodes_per_cb;
        }
        for (int q = 0; q < QDEPTH; ++q) {
            if (ring[q] != nil) {
                [ring[q] waitUntilCompleted];
                double cb_us = (ring[q].GPUEndTime - ring[q].GPUStartTime) * 1e6;
                if (cbs_done >= 3 && cb_us > 0.0) us.push_back(cb_us / (double)decodes_per_cb);
                cbs_done++; ring[q] = nil;
            }
        }
        m1max_ior_snapshot(sense, &s1);
        delta = {}; m1max_ior_compute_delta(&s0, &s1, total_decodes, &delta);
        total_decodes_final = total_decodes;
#if HAVE_M1MAX_SENSE
        if (delta.gpu_energy_nj > 0 && std::isfinite(delta.gpu_tok_per_joule) &&
            delta.gpuph_p6_locked == 1 && smc_steady.valid && smc_steady.fallback == 0) {
            locked_ok = true; break;
        }
#else
        locked_ok = true; break;
#endif
    }
#if HAVE_M1MAX_SENSE
    if (!locked_ok) {
        fprintf(stderr, "FATAL: P6=1 + Tick-2 SMC lock failed after 5 retries (P6=%d valid=%d)\n",
                delta.gpuph_p6_locked, smc_steady.valid);
        std::exit(7);
    }
#else
    (void)locked_ok;
#endif

    std::sort(us.begin(), us.end());
    GpuBenchResult r;
    r.med_us = us[us.size() / 2]; r.min_us = us.front(); r.p95_us = us[(us.size() * 95) / 100];
    r.gfx_dcs_rd_mb = ((double)delta.gfx_dcs_rd_bytes / (double)total_decodes_final) / 1e6;
    r.group13_slc_hit = std::isfinite(delta.group13_slc_hit_rate) ? delta.group13_slc_hit_rate : 0.0;
    r.gpu_mj = delta.gpu_mj_per_decode; r.gpu_tok_per_j = delta.gpu_tok_per_joule;
    r.smc_phpc_w = smc_steady.phpc_w; r.smc_pmvr_w = smc_steady.pmvr_w; r.smc_soc_w = smc_steady.soc_compute_w;
    r.e2e_soc_mj = smc_steady.soc_compute_w * (r.med_us * 1e-3);
    r.e2e_soc_tpj = (r.e2e_soc_mj > 0.0) ? (1000.0 / r.e2e_soc_mj) : 0.0;
    r.gpuph_mhz = delta.gpuph_weighted_mhz; r.gpuph_p6_locked = delta.gpuph_p6_locked;
    r.smc_fallback = smc_steady.fallback;
    return r;
}

static double time_single_stage_us(id<MTLCommandQueue> queue, void (^enc)(id<MTLComputeCommandEncoder> e)) {
    std::vector<double> us;
    for (int i = 0; i < 18; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int k = 0; k < 4; ++k) enc(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (i >= 3) us.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 4.0);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

static double time_eager_single_cb_us(id<MTLCommandQueue> queue, void (^enc)(id<MTLComputeCommandEncoder> e)) {
    double frq = (double)m1max_read_cntfrq();
    std::vector<double> us;
    for (int i = 0; i < 18; ++i) {
        uint64_t t0 = m1max_read_cntvct();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        uint64_t t1 = m1max_read_cntvct();
        if (i >= 3) us.push_back((double)(t1 - t0) * 1e6 / frq);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// Sound Apple7 FTZ output bound (Opus 5.6 B1+N1 hardened: s_tile+5, 2^-15, +2*s*2^-126*(D*k_span_inf+q_norm1))
static double certify_output_bound_ftz(
    uint32_t D, uint32_t Bc, uint32_t N_live, uint32_t C, uint32_t max_splits, uint32_t chunk_c,
    float scale_f32, double q_norm2, double q_norm1, double k_span2_global, double k_span_inf_global,
    double v_stored_inf)
{
    if (N_live == 0u) return 0.0;
    if (!std::isfinite(v_stored_inf) || 2.0 * (double)N_live * v_stored_inf >= (double)FLT_MAX)
        return std::numeric_limits<double>::infinity();
    double s = (double)scale_f32, u = std::ldexp(1.0, -24);
    uint32_t c_tile = std::min(C, std::max(chunk_c, (C + max_splits - 1u) / max_splits));
    uint32_t s_tile = c_tile;
    uint32_t n_sp_max = std::min(max_splits, std::max(1u, (C + chunk_c - 1u) / chunk_c));
    double gamma_dot = ((double)(D + 2u) * u) / (1.0 - (double)(D + 2u) * u);
    double dot_base = gamma_dot * s * std::min(q_norm1 * k_span_inf_global, q_norm2 * k_span2_global);
    double l_acc = (double)(Bc + 2u * s_tile + n_sp_max + 8u);
    if (l_acc * u >= 0.5) return std::numeric_limits<double>::infinity();
    double gamma_acc = (l_acc * u) / (1.0 - l_acc * u);
    double sub_floor = std::ldexp(1.0, -126);
    double exp_step = std::ldexp(1.0, -15);
    double ds_exp = (double)(s_tile + 5u) * exp_step;
    double rel_f32 = std::tanh(0.5 * ds_exp) + (2.0 * gamma_acc) / (1.0 - gamma_acc) + (double)N_live * sub_floor;
    double ds_dot = dot_base + (double)(D + 2u) * sub_floor * (1.0 + s)
                  + 2.0 * s * sub_floor * ((double)D * k_span_inf_global + q_norm1);
    double tv_dot = std::tanh(0.5 * ds_dot);
    double eta_sub = (double)(2u * N_live + 2u * s_tile + 2u * n_sp_max + 4u) * sub_floor;
    double fp32_t = 2.0 * v_stored_inf * rel_f32 + eta_sub;
    return 2.0 * v_stored_inf * tv_dot + fp32_t;
}

// -------------------- Exact Recursive PCA Splitter (Key-ID-Free Mode C!) --------------------
// Splits index list along top principal component of centered keys K[idx] until |group| <= max_sz.
static void pca_recursive_split(const float *K, uint32_t D, std::vector<uint32_t> &idxs,
                                uint32_t lo, uint32_t hi, uint32_t max_sz,
                                std::vector<std::pair<uint32_t, uint32_t>> &spans)
{
    uint32_t n = hi - lo;
    if (n <= max_sz) {
        if (n > 0) spans.push_back({lo, hi});
        return;
    }
    std::vector<double> mean(D, 0.0);
    for (uint32_t i = lo; i < hi; ++i) {
        const float *kv = K + (size_t)idxs[i] * D;
        for (uint32_t d = 0; d < D; ++d) mean[d] += (double)kv[d];
    }
    for (uint32_t d = 0; d < D; ++d) mean[d] /= (double)n;

    // 4-step power iteration on X_c^T X_c starting from coordinate with highest variance
    std::vector<double> v(D, 0.0), w(D, 0.0);
    uint32_t best_d = 0; double best_var = -1.0;
    for (uint32_t d = 0; d < D; ++d) {
        double vv = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            double df = (double)K[(size_t)idxs[i] * D + d] - mean[d];
            vv += df * df;
        }
        if (vv > best_var) { best_var = vv; best_d = d; }
    }
    v[best_d] = 1.0;
    if (best_var > 1e-18) {
        for (int it = 0; it < 4; ++it) {
            std::fill(w.begin(), w.end(), 0.0);
            for (uint32_t i = lo; i < hi; ++i) {
                const float *kv = K + (size_t)idxs[i] * D;
                double proj = 0.0;
                for (uint32_t d = 0; d < D; ++d) proj += ((double)kv[d] - mean[d]) * v[d];
                for (uint32_t d = 0; d < D; ++d) w[d] += ((double)kv[d] - mean[d]) * proj;
            }
            double wn = 0.0;
            for (uint32_t d = 0; d < D; ++d) wn += w[d] * w[d];
            if (wn <= 1e-24) break;
            double inv = 1.0 / std::sqrt(wn);
            for (uint32_t d = 0; d < D; ++d) v[d] = w[d] * inv;
        }
    }
    std::vector<std::pair<double, uint32_t>> scored;
    scored.reserve(n);
    for (uint32_t i = lo; i < hi; ++i) {
        const float *kv = K + (size_t)idxs[i] * D;
        double proj = 0.0;
        for (uint32_t d = 0; d < D; ++d) proj += ((double)kv[d] - mean[d]) * v[d];
        scored.push_back({proj, idxs[i]});
    }
    uint32_t mid_rel = n / 2u;
    std::nth_element(scored.begin(), scored.begin() + mid_rel, scored.end(),
                     [](const auto &a, const auto &b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });
    for (uint32_t i = 0; i < n; ++i) idxs[lo + i] = scored[i].second;
    pca_recursive_split(K, D, idxs, lo, lo + mid_rel, max_sz, spans);
    pca_recursive_split(K, D, idxs, lo + mid_rel, hi, max_sz, spans);
}

// Build exact FP64-enclosed cluster envelope for span [s0, s1)
static void build_cluster_envelope(const float *K_s, const float *Occ_s, const float *Rmd_s,
                                   uint32_t D, uint32_t s0, uint32_t s1,
                                   uint16_t *bm_dst, float &bs_dst, float &rm_dst,
                                   float &om_dst, float &rmdm_dst)
{
    std::vector<double> xmin(D, 1e300), xmax(D, -1e300);
    double om = -1e300, rmdm = -1e300;
    for (uint32_t t = s0; t < s1; ++t) {
        const float *kv = K_s + (size_t)t * D;
        for (uint32_t d = 0; d < D; ++d) {
            double v = (double)kv[d];
            if (v < xmin[d]) xmin[d] = v;
            if (v > xmax[d]) xmax[d] = v;
        }
        om = std::max(om, (double)Occ_s[t]);
        rmdm = std::max(rmdm, (double)Rmd_s[t]);
    }
    double amax = 0.0;
    for (uint32_t d = 0; d < D; ++d) amax = std::max(amax, std::max(std::fabs(xmin[d]), std::fabs(xmax[d])));
    float bsc = fp32_scale_ceil_127_exact(amax);
    bs_dst = bsc;
    om_dst = (float)om;
    rmdm_dst = (float)rmdm;

    std::vector<double> mid(D, 0.0);
    for (uint32_t d = 0; d < D; ++d) {
        int lo = std::max(-127, std::min(127, (int)std::floor(xmin[d] / (double)bsc)));
        int hi = std::max(-127, std::min(127, (int)std::ceil(xmax[d] / (double)bsc)));
        for (int p = 0; p < 4; ++p) {
            if ((double)lo * (double)bsc > xmin[d] && lo > -127) lo--;
            if ((double)hi * (double)bsc < xmax[d] && hi < 127) hi++;
        }
        if (lo > hi) lo = hi;
        bm_dst[d] = (uint16_t)((uint8_t)(int8_t)lo) | ((uint16_t)((uint8_t)(int8_t)hi) << 8);
        mid[d] = 0.5 * ((double)lo + (double)hi) * (double)bsc;
    }
    double r2 = 0.0;
    for (uint32_t t = s0; t < s1; ++t) {
        const float *kv = K_s + (size_t)t * D;
        double d2 = 0.0;
        for (uint32_t d = 0; d < D; ++d) { double df = (double)kv[d] - mid[d]; d2 += df * df; }
        if (d2 > r2) r2 = d2;
    }
    rm_dst = std::nextafterf(ceil_f32(std::sqrt(r2) * (1.0 + 1e-6)), std::numeric_limits<float>::infinity());
}

// -------------------- Binary Readers for Python-Exported Bundles --------------------
template <typename T>
static void read_exact(std::ifstream &f, T *dst, size_t count) {
    f.read((char *)dst, (std::streamsize)(count * sizeof(T)));
    if (!f) { fprintf(stderr, "FATAL: truncated binary bundle\n"); std::exit(2); }
}

// -------------------- Exact CDQI v4 Inference Helpers (Metal Linear Layers) --------------------
static void run_metal_linear(id<MTLCommandQueue> queue,
                             id<MTLComputePipelineState> pFp32,
                             id<MTLComputePipelineState> pW4,
                             const PackedW4Layer &L,
                             id<MTLBuffer> Xbuf, id<MTLBuffer> Ybuf,
                             uint32_t M, int mode /*0=fp32, 1=w4_h64, 2=w4_plain*/)
{
    uint32_t hb = L.has_bias ? 1u : 0u;
    uint32_t uh = (mode == 1) ? 1u : 0u;
    uint32_t gx = (L.N + 3u) / 4u;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (mode == 0) {
        [e setComputePipelineState:pFp32];
        [e setBuffer:Xbuf offset:0 atIndex:0];
        [e setBuffer:L.W_fp32 offset:0 atIndex:1];
        [e setBuffer:L.Bias offset:0 atIndex:2];
        [e setBuffer:Ybuf offset:0 atIndex:3];
        [e setBytes:&M length:4 atIndex:4];
        [e setBytes:&L.N length:4 atIndex:5];
        [e setBytes:&L.K length:4 atIndex:6];
        [e setBytes:&hb length:4 atIndex:7];
    } else {
        [e setComputePipelineState:pW4];
        [e setBuffer:Xbuf offset:0 atIndex:0];
        [e setBuffer:L.W_q4 offset:0 atIndex:1];
        [e setBuffer:L.W_sc offset:0 atIndex:2];
        [e setBuffer:L.Bias offset:0 atIndex:3];
        [e setBuffer:Ybuf offset:0 atIndex:4];
        [e setBytes:&M length:4 atIndex:5];
        [e setBytes:&L.N length:4 atIndex:6];
        [e setBytes:&L.K length:4 atIndex:7];
        [e setBytes:&hb length:4 atIndex:8];
        [e setBytes:&uh length:4 atIndex:9];
    }
    [e dispatchThreadgroups:MTLSizeMake(gx, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
}

static void cbnorm64_cpu(const float *x, const float *raw_g, float *y, uint32_t M, uint32_t D) {
    uint32_t nb = D / 64u;
    std::vector<float> gain(D);
    for (uint32_t d = 0; d < D; ++d) gain[d] = 2.0f * std::tanh(raw_g[d]);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float *xb = x + (size_t)m * D + b * 64u;
            float *yb = y + (size_t)m * D + b * 64u;
            double s2 = 0.0;
            for (uint32_t i = 0; i < 64u; ++i) s2 += (double)xb[i] * (double)xb[i];
            float inv = 1.0f / std::sqrt(1.0f + (float)(s2 / 64.0));
            for (uint32_t i = 0; i < 64u; ++i) yb[i] = xb[i] * inv * gain[b * 64u + i];
        }
    }
}

struct CdqiV4Weights {
    std::vector<float> key_emb, val_emb;      // 33*32 each
    std::vector<float> in_norm_g, norm1_g;    // 64 each
    std::vector<float> delay_logits;          // 3*4*4 = 48
    std::vector<float> wq, wk, wv, wo;        // 64*64 each
    std::vector<float> w_beta_w, w_beta_b;    // 4*64, 4
    std::vector<float> raw_temp, theta0, raw_occ, raw_alpha; // 4 each
    std::vector<float> out_ball1_g, norm2_g;  // 64 each
    float raw_g1 = 0.0f, raw_g2 = 0.0f;
    std::vector<float> w_gate, w_up;          // 128*64 each
    std::vector<float> ffn_ball_g;            // 128
    std::vector<float> w_down;                // 64*128
    std::vector<float> out_ball2_g, final_norm_g; // 64 each
    std::vector<float> head_w;                // 32*64
};

static CdqiV4Weights read_cdqi_weights(std::ifstream &f) {
    CdqiV4Weights w;
    auto rd = [&](std::vector<float> &v, size_t n) { v.resize(n); read_exact(f, v.data(), n); };
    rd(w.key_emb, 33*32); rd(w.val_emb, 33*32);
    rd(w.in_norm_g, 64); rd(w.norm1_g, 64);
    rd(w.delay_logits, 48);
    rd(w.wq, 64*64); rd(w.wk, 64*64); rd(w.wv, 64*64); rd(w.wo, 64*64);
    rd(w.w_beta_w, 4*64); rd(w.w_beta_b, 4);
    rd(w.raw_temp, 4); rd(w.theta0, 4); rd(w.raw_occ, 4); rd(w.raw_alpha, 4);
    rd(w.out_ball1_g, 64); read_exact(f, &w.raw_g1, 1);
    rd(w.norm2_g, 64);
    rd(w.w_gate, 128*64); rd(w.w_up, 128*64);
    rd(w.ffn_ball_g, 128);
    rd(w.w_down, 64*128);
    rd(w.out_ball2_g, 64); read_exact(f, &w.raw_g2, 1);
    rd(w.final_norm_g, 64);
    rd(w.head_w, 32*64);
    return w;
}

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Exact CDQI v4 forward pass with ALL 9 linear layers executing on LIVE Apple7 Metal GPU!
static std::vector<float> run_cdqi_forward_metal_linears(
    id<MTLDevice> dev, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pFp32, id<MTLComputePipelineState> pW4,
    const CdqiV4Weights &w, const std::array<PackedW4Layer, 9> &layers,
    const uint32_t *keys, const uint32_t *vals, uint32_t B, uint32_t T, int lin_mode)
{
    const uint32_t D = 64u, H = 4u, DH = 16u;
    uint32_t BT = B * T;
    std::vector<float> h0((size_t)BT * D), h((size_t)BT * D), u((size_t)BT * D);
    for (uint32_t bt = 0; bt < BT; ++bt) {
        uint32_t kid = keys[bt], vid = vals[bt];
        std::memcpy(&h0[(size_t)bt * D],      &w.key_emb[(size_t)kid * 32u], 32 * 4);
        std::memcpy(&h0[(size_t)bt * D + 32], &w.val_emb[(size_t)vid * 32u], 32 * 4);
    }
    cbnorm64_cpu(h0.data(), w.in_norm_g.data(), h.data(), BT, D);
    cbnorm64_cpu(h.data(),  w.norm1_g.data(),   u.data(), BT, D);

    id<MTLBuffer> bufU  = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufQ0 = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufK0 = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufV0 = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufBt = [dev newBufferWithLength:(size_t)BT * H * 4 options:MTLResourceStorageModeShared];
    std::memcpy(bufU.contents, u.data(), (size_t)BT * D * 4);

    // Layers 0..4: wq, wk, wv, w_beta on LIVE Metal GPU!
    run_metal_linear(queue, pFp32, pW4, layers[0], bufU, bufQ0, BT, lin_mode);
    run_metal_linear(queue, pFp32, pW4, layers[1], bufU, bufK0, BT, lin_mode);
    run_metal_linear(queue, pFp32, pW4, layers[2], bufU, bufV0, BT, lin_mode);
    run_metal_linear(queue, pFp32, pW4, layers[4], bufU, bufBt, BT, lin_mode);

    const float *q0 = (const float *)bufQ0.contents;
    const float *k0 = (const float *)bufK0.contents;
    const float *v0 = (const float *)bufV0.contents;
    const float *bt_raw = (const float *)bufBt.contents;

    // Causal delay-tap simplex LAGS = (0, 1, 2, 4)
    const uint32_t LAGS[4] = {0u, 1u, 2u, 4u};
    float mu[3][4][4];
    for (int kind = 0; kind < 3; ++kind) {
        for (uint32_t hi = 0; hi < H; ++hi) {
            float mx = -1e30f;
            for (int l = 0; l < 4; ++l) mx = std::max(mx, w.delay_logits[(kind * 4 + hi) * 4 + l]);
            float sm = 0.0f;
            for (int l = 0; l < 4; ++l) { mu[kind][hi][l] = std::exp(w.delay_logits[(kind * 4 + hi) * 4 + l] - mx); sm += mu[kind][hi][l]; }
            for (int l = 0; l < 4; ++l) mu[kind][hi][l] /= sm;
        }
    }

    std::vector<float> Q((size_t)B * H * T * DH), K((size_t)B * H * T * DH), V((size_t)B * H * T * DH);
    std::vector<float> Beta((size_t)B * H * T);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t hi = 0; hi < H; ++hi) {
            for (uint32_t t = 0; t < T; ++t) {
                Beta[((size_t)b * H + hi) * T + t] = 2.0f * sigmoid_f(bt_raw[((size_t)b * T + t) * H + hi]);
                float qv[16] = {}, kv[16] = {}, vv[16] = {};
                for (int li = 0; li < 4; ++li) {
                    uint32_t lag = LAGS[li];
                    if (t >= lag) {
                        size_t src = ((size_t)b * T + (t - lag)) * D + hi * DH;
                        for (uint32_t d = 0; d < DH; ++d) {
                            qv[d] += mu[0][hi][li] * q0[src + d];
                            kv[d] += mu[1][hi][li] * k0[src + d];
                            vv[d] += mu[2][hi][li] * v0[src + d];
                        }
                    }
                }
                float qs = 0.015625f, ks = 0.015625f, vs = 0.0f;
                for (uint32_t d = 0; d < DH; ++d) { qs += qv[d]*qv[d]; ks += kv[d]*kv[d]; vs += vv[d]*vv[d]; }
                float iq = 1.0f / std::sqrt(qs), ik = 1.0f / std::sqrt(ks), iv = 1.0f / std::sqrt(1.0f + vs / 16.0f);
                size_t dst = (((size_t)b * H + hi) * T + t) * DH;
                for (uint32_t d = 0; d < DH; ++d) {
                    Q[dst + d] = qv[d] * iq;
                    K[dst + d] = kv[d] * ik;
                    V[dst + d] = vv[d] * iv;
                }
            }
        }
    }

    // HouseholderDelta chunk-16 pre-write WY scan + CSOT + RMD + Sink (exact FP32 parity)
    float gamma_h[4], alpha_occ[4], alpha_rmd[4];
    for (uint32_t hi = 0; hi < H; ++hi) {
        gamma_h[hi]   = 8.0f + 24.0f * sigmoid_f(w.raw_temp[hi]);
        alpha_occ[hi] = 4.0f + 60.0f * sigmoid_f(w.raw_occ[hi]);
        alpha_rmd[hi] = 2.0f * sigmoid_f(w.raw_alpha[hi]);
    }
    std::vector<float> kappa(T);
    const double log_denom = std::log(M_E + 32.0);
    for (uint32_t t = 0; t < T; ++t) kappa[t] = (float)std::max(1.0, std::log(M_E + (double)(t + 1u)) / log_denom);
    const float taus[6] = {1.0f, 4.0f, 16.0f, 64.0f, 256.0f, 1024.0f};
    std::vector<float> hd_rmd_lut(T, 0.0f);
    for (uint32_t dt = 0; dt < T; ++dt) {
        float acc = 0.0f;
        for (int m = 0; m < 6; ++m) acc += (float)dt / ((float)dt + taus[m]);
        hd_rmd_lut[dt] = acc / 6.0f;
    }

    std::vector<float> y_flat((size_t)BT * D, 0.0f);
    const float decay = 63.0f / 64.0f;
    const float s_dh = 4.0f;
    const float *Qp = Q.data(), *Kp = K.data(), *Vp = V.data(), *Bp = Beta.data();
    const float *kap_p = kappa.data(), *rmd_p = hd_rmd_lut.data(), *th0_p = w.theta0.data();
    const float *gh_p = gamma_h, *ao_p = alpha_occ, *ar_p = alpha_rmd;
    float *yf_p = y_flat.data();

    dispatch_apply((size_t)B * H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bh) {
        uint32_t b = (uint32_t)(bh / H), hi = (uint32_t)(bh % H);
        const float *qh = Qp + bh * T * DH;
        const float *kh = Kp + bh * T * DH;
        const float *vh = Vp + bh * T * DH;
        const float *bth = Bp + bh * T;

        // 1. Chunk-16 Frobenius-capped HouseholderDelta pre-write
        std::vector<float> y_rec((size_t)T * DH, 0.0f);
        float S[16][16] = {};
        for (uint32_t c0 = 0; c0 < T; c0 += 16u) {
            uint32_t C = std::min(16u, T - c0);
            float U[16][16] = {};
            float dec_p[17]; dec_p[0] = 1.0f;
            for (uint32_t i = 1; i <= C; ++i) dec_p[i] = dec_p[i - 1] * decay;
            // Forward-substitute (I + M) U = rhs
            for (uint32_t a = 0; a < C; ++a) {
                const float *ka = kh + (c0 + a) * DH;
                const float *va = vh + (c0 + a) * DH;
                float ba = bth[c0 + a];
                float sk[16] = {};
                for (uint32_t r = 0; r < DH; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0; c < DH; ++c) s += S[r][c] * ka[c];
                    sk[r] = s;
                }
                for (uint32_t d = 0; d < DH; ++d) U[a][d] = ba * (va[d] / s_dh - dec_p[a + 1u] * sk[d]);
                for (uint32_t j = 0; j < a; ++j) {
                    const float *kj = kh + (c0 + j) * DH;
                    float kk = 0.0f;
                    for (uint32_t d = 0; d < DH; ++d) kk += ka[d] * kj[d];
                    float m_aj = ba * dec_p[a - j] * kk;
                    for (uint32_t d = 0; d < DH; ++d) U[a][d] -= m_aj * U[j][d];
                }
            }
            for (uint32_t a = 0; a < C; ++a) {
                const float *qa = qh + (c0 + a) * DH;
                float yr[16] = {};
                for (uint32_t r = 0; r < DH; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0; c < DH; ++c) s += S[r][c] * qa[c];
                    yr[r] = dec_p[a] * s;
                }
                for (uint32_t j = 0; j < a; ++j) {
                    const float *kj = kh + (c0 + j) * DH;
                    float qk = 0.0f;
                    for (uint32_t d = 0; d < DH; ++d) qk += qa[d] * kj[d];
                    float coeff = qk * dec_p[a - 1u - j];
                    for (uint32_t d = 0; d < DH; ++d) yr[d] += coeff * U[j][d];
                }
                float n2 = 0.0f;
                for (uint32_t d = 0; d < DH; ++d) n2 += yr[d] * yr[d];
                float sc = s_dh / std::sqrt(1.0f + n2);
                for (uint32_t d = 0; d < DH; ++d) y_rec[(c0 + a) * DH + d] = yr[d] * sc;
            }
            float fn2 = 1e-12f;
            for (uint32_t r = 0; r < DH; ++r) {
                for (uint32_t c = 0; c < DH; ++c) {
                    float st = dec_p[C] * S[r][c];
                    for (uint32_t j = 0; j < C; ++j) st += (U[j][r] * dec_p[C - 1u - j]) * kh[(c0 + j) * DH + c];
                    S[r][c] = st;
                    fn2 += st * st;
                }
            }
            float fn = std::sqrt(fn2);
            if (fn > s_dh) {
                float inv = s_dh / fn;
                for (uint32_t r = 0; r < DH; ++r)
                    for (uint32_t c = 0; c < DH; ++c) S[r][c] *= inv;
            }
        }

        // 2. CSOT + RMD + Sink Attention across all t = 0..T-1
        std::vector<float> occ_cum(T, 0.0f);
        std::vector<float> scores(T + 1u);
        for (uint32_t t = 0; t < T; ++t) {
            const float *qt = qh + t * DH;
            float gk_t = gh_p[hi] * kap_p[t];
            float ao_t = ao_p[hi] * kap_p[t];
            float sink_t = th0_p[hi] * kap_p[t];
            scores[0] = sink_t;
            float mx = sink_t;
            for (uint32_t j = 0; j < t; ++j) {
                const float *kj = kh + j * DH;
                float dot = 0.0f;
                for (uint32_t d = 0; d < DH; ++d) dot += qt[d] * kj[d];
                float sc = gk_t * dot - ao_t * occ_cum[j] - ar_p[hi] * rmd_p[t - j];
                scores[j + 1u] = sc;
                if (sc > mx) mx = sc;
            }
            double sum_w = std::exp((double)(scores[0] - mx));
            double acc[16];
            for (uint32_t d = 0; d < DH; ++d) acc[d] = sum_w * (double)y_rec[t * DH + d];
            for (uint32_t j = 0; j < t; ++j) {
                double wt = std::exp((double)(scores[j + 1u] - mx));
                sum_w += wt;
                const float *vj = vh + j * DH;
                for (uint32_t d = 0; d < DH; ++d) acc[d] += wt * (double)vj[d];
            }
            float *dst = yf_p + ((size_t)b * T + t) * D + hi * DH;
            for (uint32_t d = 0; d < DH; ++d) dst[d] = (float)(acc[d] / sum_w);

            // Update occ_cum for steps > t
            const float *kt = kh + t * DH;
            float half_bt = 0.5f * bth[t];
            for (uint32_t j = 0; j < t; ++j) {
                const float *kj = kh + j * DH;
                float dot = 0.0f;
                for (uint32_t d = 0; d < DH; ++d) dot += kt[d] * kj[d];
                float r = dot - 0.5f;
                if (r > 0.0f) occ_cum[j] += half_bt * r * r;
            }
        }
    });

    // Layer 3 (wo) on LIVE Metal GPU!
    id<MTLBuffer> bufY  = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufWo = [dev newBufferWithLength:(size_t)BT * D * 4 options:MTLResourceStorageModeShared];
    std::memcpy(bufY.contents, y_flat.data(), (size_t)BT * D * 4);
    run_metal_linear(queue, pFp32, pW4, layers[3], bufY, bufWo, BT, lin_mode);

    std::vector<float> phi1((size_t)BT * D);
    cbnorm64_cpu((const float *)bufWo.contents, w.out_ball1_g.data(), phi1.data(), BT, D);
    float g1 = 0.05f + 0.90f * sigmoid_f(w.raw_g1);
    for (size_t i = 0; i < (size_t)BT * D; ++i) h[i] = (1.0f - g1) * h[i] + g1 * phi1[i];

    // Only final token t = T - 1 is needed for final FFN + head!
    std::vector<float> h_last((size_t)B * D), u2((size_t)B * D);
    for (uint32_t b = 0; b < B; ++b)
        std::memcpy(&h_last[(size_t)b * D], &h[((size_t)b * T + (T - 1u)) * D], D * 4);
    cbnorm64_cpu(h_last.data(), w.norm2_g.data(), u2.data(), B, D);

    // Layers 5 (w_gate), 6 (w_up), 7 (w_down), 8 (head) on LIVE Metal GPU!
    id<MTLBuffer> bufU2 = [dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufGt = [dev newBufferWithLength:(size_t)B * 128 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufUp = [dev newBufferWithLength:(size_t)B * 128 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufZ  = [dev newBufferWithLength:(size_t)B * 128 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufDn = [dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufFn = [dev newBufferWithLength:(size_t)B * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufLg = [dev newBufferWithLength:(size_t)B * 32 * 4 options:MTLResourceStorageModeShared];

    std::memcpy(bufU2.contents, u2.data(), (size_t)B * D * 4);
    run_metal_linear(queue, pFp32, pW4, layers[5], bufU2, bufGt, B, lin_mode);
    run_metal_linear(queue, pFp32, pW4, layers[6], bufU2, bufUp, B, lin_mode);

    std::vector<float> prod((size_t)B * 128), z((size_t)B * 128);
    const float *gtp = (const float *)bufGt.contents, *upp = (const float *)bufUp.contents;
    for (size_t i = 0; i < prod.size(); ++i) prod[i] = (gtp[i] * sigmoid_f(gtp[i])) * upp[i];
    cbnorm64_cpu(prod.data(), w.ffn_ball_g.data(), z.data(), B, 128u);

    std::memcpy(bufZ.contents, z.data(), (size_t)B * 128 * 4);
    run_metal_linear(queue, pFp32, pW4, layers[7], bufZ, bufDn, B, lin_mode);

    std::vector<float> phi2((size_t)B * D), fn_out((size_t)B * D);
    cbnorm64_cpu((const float *)bufDn.contents, w.out_ball2_g.data(), phi2.data(), B, D);
    float g2 = 0.05f + 0.90f * sigmoid_f(w.raw_g2);
    for (size_t i = 0; i < (size_t)B * D; ++i) h_last[i] = (1.0f - g2) * h_last[i] + g2 * phi2[i];
    cbnorm64_cpu(h_last.data(), w.final_norm_g.data(), fn_out.data(), B, D);

    std::memcpy(bufFn.contents, fn_out.data(), (size_t)B * D * 4);
    run_metal_linear(queue, pFp32, pW4, layers[8], bufFn, bufLg, B, lin_mode);

    std::vector<float> logits((size_t)B * 32);
    std::memcpy(logits.data(), bufLg.contents, (size_t)B * 32 * 4);
    return logits;
}

// Downstream tail from last-token attention output y_last [B, 4, 16] + h_last [B, 64] -> logits [B, 32]
static std::vector<float> run_cdqi_tail_fp32(const CdqiV4Weights &w, const float *y_last, const float *h_last_in, uint32_t B) {
    const uint32_t D = 64u;
    std::vector<float> wo_out((size_t)B * D, 0.0f), phi1((size_t)B * D), h((size_t)B * D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, 64, 64, 1.0f, y_last, 64, w.wo.data(), 64, 0.0f, wo_out.data(), 64);
    cbnorm64_cpu(wo_out.data(), w.out_ball1_g.data(), phi1.data(), B, D);
    float g1 = 0.05f + 0.90f * sigmoid_f(w.raw_g1);
    for (size_t i = 0; i < (size_t)B * D; ++i) h[i] = (1.0f - g1) * h_last_in[i] + g1 * phi1[i];
    std::vector<float> u2((size_t)B * D), gt((size_t)B * 128), up((size_t)B * 128), pr((size_t)B * 128), z((size_t)B * 128);
    cbnorm64_cpu(h.data(), w.norm2_g.data(), u2.data(), B, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, 128, 64, 1.0f, u2.data(), 64, w.w_gate.data(), 64, 0.0f, gt.data(), 128);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, 128, 64, 1.0f, u2.data(), 64, w.w_up.data(), 64, 0.0f, up.data(), 128);
    for (size_t i = 0; i < pr.size(); ++i) pr[i] = (gt[i] * sigmoid_f(gt[i])) * up[i];
    cbnorm64_cpu(pr.data(), w.ffn_ball_g.data(), z.data(), B, 128u);
    std::vector<float> dn((size_t)B * D), phi2((size_t)B * D), fn((size_t)B * D), lg((size_t)B * 32);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, 64, 128, 1.0f, z.data(), 128, w.w_down.data(), 128, 0.0f, dn.data(), 64);
    cbnorm64_cpu(dn.data(), w.out_ball2_g.data(), phi2.data(), B, D);
    float g2 = 0.05f + 0.90f * sigmoid_f(w.raw_g2);
    for (size_t i = 0; i < (size_t)B * D; ++i) h[i] = (1.0f - g2) * h[i] + g2 * phi2[i];
    cbnorm64_cpu(h.data(), w.final_norm_g.data(), fn.data(), B, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)B, 32, 64, 1.0f, fn.data(), 64, w.head_w.data(), 64, 0.0f, lg.data(), 32);
    return lg;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <selftest | eval_w4 <in.bin> <out.json> | eval_sparse <in.bin> <out.json> | bench_crossover <out.csv>>\n", argv[0]);
            return 1;
        }
        std::string cmd = argv[1];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *coptsSafe = [MTLCompileOptions new];
        coptsSafe.mathMode = MTLMathModeSafe;
        id<MTLLibrary> libSafe = [dev newLibraryWithSource:kCdqiShaders options:coptsSafe error:&err];
        if (!libSafe) { fprintf(stderr, "Metal safe err: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLLibrary> libFast = [dev newLibraryWithSource:kCdqiShaders options:nil error:&err];
        if (!libFast) { fprintf(stderr, "Metal fast err: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        id<MTLComputePipelineState> pFwht   = makePSO(dev, libSafe, @"fwht64_test_kernel");
        id<MTLComputePipelineState> pLinFp  = makePSO(dev, libSafe, @"linear_fp32_metal");
        id<MTLComputePipelineState> pLinW4  = makePSO(dev, libSafe, @"linear_w4_packed_metal");
        id<MTLComputePipelineState> pV6Dh16 = makePSO(dev, libSafe, @"cdqi_v6_dh16_safe");
        id<MTLComputePipelineState> pDns128 = makePSO(dev, libFast, @"cdqi_dense_bf16_dh128");
        id<MTLComputePipelineState> pScr128 = makePSO(dev, libSafe, @"cdqi_v6_screen_dh128");
        id<MTLComputePipelineState> pCmp128 = makePSO(dev, libSafe, @"cdqi_v6_compact_exactpivot_dh128");
        id<MTLComputePipelineState> pGth128 = makePSO(dev, libFast, @"cdqi_v6_gather_dh128");
        id<MTLComputePipelineState> pRed128 = makePSO(dev, libFast, @"cdqi_stage2_reduce_dh128");
        id<MTLComputePipelineState> pWarm   = makePSO(dev, libFast, @"p6_warmup_fma");

        // ==================== 1. Dual-Mode Portable Selftest ====================
        if (cmd == "selftest") {
            uint64_t rng = 0xCD010004ULL;
            // (a) Exact 6-stage in-register H_64 butterfly vs CPU Sylvester H_64 & involution H^2 = I
            bool ok_fwht = true;
            {
                uint32_t M = 16u;
                id<MTLBuffer> bx = [dev newBufferWithLength:M * 64 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * 64 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bz = [dev newBufferWithLength:M * 64 * 4 options:MTLResourceStorageModeShared];
                float *xp = (float *)bx.contents;
                for (uint32_t i = 0; i < M * 64u; ++i) xp[i] = (float)rand_normal(rng);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pFwht];
                [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:by offset:0 atIndex:1];
                [e setBytes:&M length:4 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e setBuffer:by offset:0 atIndex:0]; [e setBuffer:bz offset:0 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const float *yp = (const float *)by.contents, *zp = (const float *)bz.contents;
                for (uint32_t m = 0; m < M; ++m) {
                    double ref[64];
                    for (int i = 0; i < 64; ++i) ref[i] = (double)xp[m * 64u + i];
                    fwht64_cpu_inplace(ref);
                    for (int i = 0; i < 64; ++i) {
                        if (std::fabs((double)yp[m * 64u + i] - ref[i]) > 1e-5) ok_fwht = false;
                        if (std::fabs((double)zp[m * 64u + i] - (double)xp[m * 64u + i]) > 1e-5) ok_fwht = false;
                    }
                }
            }

            // (b) Nibble-packed W4-H64 & Plain W4 Metal parity vs CPU reconstructed FP32
            bool ok_w4h64 = true, ok_w4plain = true;
            for (int use_h = 0; use_h <= 1; ++use_h) {
                uint32_t M = 8u, N = 64u, K = 128u;
                std::vector<float> X(M * K), W(N * K), B(N);
                for (auto &v : X) v = (float)rand_normal(rng);
                for (auto &v : W) v = (float)(rand_normal(rng) * 0.25);
                for (auto &v : B) v = (float)(rand_normal(rng) * 0.1);
                PackedW4Layer L = pack_linear_layer(dev, N, K, W.data(), B.data(), use_h == 1);
                if (L.min_code < -7 || L.max_code > 7) { if (use_h) ok_w4h64 = false; else ok_w4plain = false; }
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
                std::memcpy(bx.contents, X.data(), M * K * 4);
                run_metal_linear(queue, pLinFp, pLinW4, L, bx, by, M, use_h ? 1 : 2);
                const float *got = (const float *)by.contents;

                // Reconstruct W_r on CPU exactly as quant4_h64_group64 / plain quant4_group64
                std::vector<double> Wr(N * K);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t g = 0; g < K / 64u; ++g) {
                        double blk[64];
                        for (int i = 0; i < 64; ++i) blk[i] = (double)W[n * K + g * 64u + i];
                        if (use_h) fwht64_cpu_inplace(blk);
                        double amax = 0.0;
                        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(blk[i]));
                        float sc = (float)(std::max(amax, 1e-8) / 7.0);
                        for (int i = 0; i < 64; ++i) {
                            int qi = std::max(-7, std::min(7, (int)std::lrint(blk[i] / (double)sc)));
                            blk[i] = (double)qi * (double)sc;
                        }
                        if (use_h) fwht64_cpu_inplace(blk);
                        for (int i = 0; i < 64; ++i) Wr[n * K + g * 64u + i] = blk[i];
                    }
                }
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double ref = (double)B[n];
                        for (uint32_t k = 0; k < K; ++k) ref += (double)X[m * K + k] * Wr[n * K + k];
                        if (std::fabs((double)got[m * N + n] - ref) > 2e-5) {
                            if (use_h) ok_w4h64 = false; else ok_w4plain = false;
                        }
                    }
                }
            }

            // (c) Exact FP64 BScale witness (amax=1 -> 0x3c010205)
            float bs1 = fp32_scale_ceil_127_exact(1.0);
            uint32_t bs1_bits = 0; std::memcpy(&bs1_bits, &bs1, 4);
            bool ok_bscale = (127.0 * (double)bs1 >= 1.0) && (bs1_bits == 0x3c010205u);

            // (d) Live Metal dh=16 WD-CSD v6 + CSOT + Sink + Markov-null + DAZ poison + FP16 env check
            bool ok_v6_csot = true, ok_daz = true, ok_fp16_env = true;
            {
                const uint32_t BH = 4u, N = 46u, TotC = 4u * 8u; // 4 regimes: iso, aniso_20x, skew, markov_null (partial tail 46!)
                id<MTLBuffer> bQ   = [dev newBufferWithLength:BH * 16 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bK   = [dev newBufferWithLength:BH * N * 16 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bV   = [dev newBufferWithLength:BH * N * 16 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOcc = [dev newBufferWithLength:BH * N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRmd = [dev newBufferWithLength:BH * N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYr  = [dev newBufferWithLength:BH * 16 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bGK  = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSk  = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOff = [dev newBufferWithLength:(BH + 1) * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSp  = [dev newBufferWithLength:TotC * 8 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBM  = [dev newBufferWithLength:TotC * 16 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBS  = [dev newBufferWithLength:TotC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRM  = [dev newBufferWithLength:TotC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOM  = [dev newBufferWithLength:TotC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRDM = [dev newBufferWithLength:TotC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bUB  = [dev newBufferWithLength:TotC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bAnc = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPiv = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bKC  = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bKE  = [dev newBufferWithLength:BH * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOut = [dev newBufferWithLength:BH * 16 * 4 options:MTLResourceStorageModeShared];

                float *Qp = (float *)bQ.contents, *Kp = (float *)bK.contents, *Vp = (float *)bV.contents;
                float *Op = (float *)bOcc.contents, *Rp = (float *)bRmd.contents, *Yrp = (float *)bYr.contents;
                float *GKp = (float *)bGK.contents, *Skp = (float *)bSk.contents;
                uint32_t *Offp = (uint32_t *)bOff.contents;
                uint32_t *Spp = (uint32_t *)bSp.contents;
                uint16_t *BMp = (uint16_t *)bBM.contents;
                float *BSp = (float *)bBS.contents, *RMp = (float *)bRM.contents, *OMp = (float *)bOM.contents, *RDMp = (float *)bRDM.contents;

                for (uint32_t bh = 0; bh < BH; ++bh) {
                    Offp[bh] = bh * 8u;
                    GKp[bh] = 24.0f; Skp[bh] = 12.0f;
                    for (uint32_t d = 0; d < 16u; ++d) {
                        Qp[bh * 16u + d] = (bh == 3u) ? 0.02f : ((d == 1u) ? 1.0f : 0.0f);
                        Yrp[bh * 16u + d] = 0.25f * (float)(d + 1u);
                    }
                    uint32_t cur = 0u;
                    for (uint32_t c = 0; c < 8u; ++c) {
                        uint32_t cnt = (c == 7u) ? (N - cur) : 6u;
                        uint32_t gc = bh * 8u + c;
                        Spp[gc * 2u] = cur; Spp[gc * 2u + 1u] = cur + cnt;
                        for (uint32_t t = cur; t < cur + cnt; ++t) {
                            float *kt = Kp + (bh * N + t) * 16u;
                            float *vt = Vp + (bh * N + t) * 16u;
                            std::memset(kt, 0, 16 * 4);
                            kt[c] = 1.0f;
                            if (bh == 1u && c != 1u) kt[0] = ((t & 1u) ? 1.5f : -1.5f); // aniso_20x on dim 0!
                            if (bh == 2u && c != 1u) kt[0] = 0.40f + 0.01f * (float)(t - cur); // onesided_skew!
                            for (uint32_t d = 0; d < 16u; ++d) vt[d] = (float)(c + 1u) * 0.1f + (float)d * 0.01f;
                            Op[bh * N + t] = (c >= 5u) ? -12.0f : 0.0f;
                            Rp[bh * N + t] = -0.05f * (float)c;
                        }
                        build_cluster_envelope(Kp + bh * N * 16u, Op + bh * N, Rp + bh * N, 16u, cur, cur + cnt,
                                               BMp + gc * 16u, BSp[gc], RMp[gc], OMp[gc], RDMp[gc]);
                        cur += cnt;
                    }
                }
                Offp[BH] = TotC;

                auto dispatch_dh16 = [&](float mrg, uint32_t fp16_flag) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pV6Dh16];
                    [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                    [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bOcc offset:0 atIndex:3];
                    [e setBuffer:bRmd offset:0 atIndex:4]; [e setBuffer:bYr offset:0 atIndex:5];
                    [e setBuffer:bGK offset:0 atIndex:6]; [e setBuffer:bSk offset:0 atIndex:7];
                    [e setBuffer:bOff offset:0 atIndex:8]; [e setBuffer:bSp offset:0 atIndex:9];
                    [e setBuffer:bBM offset:0 atIndex:10]; [e setBuffer:bBS offset:0 atIndex:11];
                    [e setBuffer:bRM offset:0 atIndex:12]; [e setBuffer:bOM offset:0 atIndex:13];
                    [e setBuffer:bRDM offset:0 atIndex:14]; [e setBuffer:bUB offset:0 atIndex:15];
                    [e setBuffer:bAnc offset:0 atIndex:16]; [e setBuffer:bPiv offset:0 atIndex:17];
                    [e setBuffer:bKC offset:0 atIndex:18]; [e setBuffer:bKE offset:0 atIndex:19];
                    [e setBuffer:bOut offset:0 atIndex:20];
                    [e setBytes:&BH length:4 atIndex:21]; [e setBytes:&N length:4 atIndex:22];
                    [e setBytes:&mrg length:4 atIndex:23]; [e setBytes:&fp16_flag length:4 atIndex:24];
                    [e dispatchThreadgroups:MTLSizeMake(BH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                };

                dispatch_dh16(6.5f, 0u);
                const uint32_t *kcp = (const uint32_t *)bKC.contents;
                const float *outp = (const float *)bOut.contents, *ubp = (const float *)bUB.contents;
                // bh=0,1,2 keep only cluster 1 (1/8 kept); bh=3 (markov_null) keeps 0/8 and outputs exact Y_rec!
                if (kcp[0] != 1u || kcp[1] != 1u || kcp[2] != 1u || kcp[3] != 0u) ok_v6_csot = false;
                for (uint32_t d = 0; d < 16u; ++d)
                    if (std::fabs(outp[3 * 16u + d] - Yrp[3 * 16u + d]) > 1e-6f) ok_v6_csot = false;
                for (uint32_t bh = 0; bh < BH; ++bh) {
                    for (uint32_t c = 0; c < 8u; ++c) {
                        uint32_t gc = bh * 8u + c;
                        for (uint32_t t = Spp[gc*2u]; t < Spp[gc*2u+1u]; ++t) {
                            double dot = 0.0;
                            for (uint32_t d = 0; d < 16u; ++d) dot += (double)Qp[bh*16u+d] * (double)Kp[(bh*N+t)*16u+d];
                            double s = (double)GKp[bh] * dot + (double)Op[bh*N+t] + (double)Rp[bh*N+t];
                            if (s > (double)ubp[gc]) ok_v6_csot = false;
                        }
                    }
                }
                // Live FP16 separation witness (Opus 5.6 B3):
                // Zero-key cluster with exact score -0.625244677f:
                //   fp16_env=2 (half ub cast) rounds down to -0.625488281 < exact -> violation!
                //   fp16_env=1 (half body + FP32 ub) and fp16_env=0 (safe FP32) stay >= exact!
                {
                    float saved_q0 = Qp[0], saved_om0 = OMp[0], saved_rmd0 = RDMp[0], saved_rm0 = RMp[0];
                    uint16_t saved_bm[16];
                    std::memcpy(saved_bm, BMp, 16 * 2);
                    std::memset(BMp, 0, 16 * 2);
                    float witness_score = -0.625244677f;
                    OMp[0] = witness_score; RDMp[0] = 0.0f; RMp[0] = 0.0f; Qp[0] = 0.0f;
                    dispatch_dh16(6.5f, 2u);
                    float ub_half_cast = ((const float *)bUB.contents)[0];
                    dispatch_dh16(6.5f, 1u);
                    float ub_half_body = ((const float *)bUB.contents)[0];
                    dispatch_dh16(6.5f, 0u);
                    float ub_safe = ((const float *)bUB.contents)[0];
                    ok_fp16_env = (ub_half_cast < witness_score - 1e-4f) &&
                                  (ub_half_body >= witness_score) &&
                                  (ub_safe >= witness_score);
                    Qp[0] = saved_q0; OMp[0] = saved_om0; RDMp[0] = saved_rmd0; RMp[0] = saved_rm0;
                    std::memcpy(BMp, saved_bm, 16 * 2);
                }

                // DAZ/FTZ poison checks: negative subnormal margin = -2^-149, GK=0, BScale=0, inverted bmin>bmax
                uint32_t neg_sub_u = 0x80000001u; float neg_sub = 0.0f; std::memcpy(&neg_sub, &neg_sub_u, 4);
                dispatch_dh16(neg_sub, 0u);
                if (!std::isnan(((const float *)bOut.contents)[0])) ok_daz = false;
                GKp[0] = 0.0f; dispatch_dh16(6.5f, 0u);
                if (!std::isnan(((const float *)bOut.contents)[0])) ok_daz = false;
                GKp[0] = 24.0f;
                float orig_bs = BSp[0]; BSp[0] = 0.0f; dispatch_dh16(6.5f, 0u);
                if (!std::isnan(((const float *)bOut.contents)[0])) ok_daz = false;
                BSp[0] = orig_bs;
                uint16_t orig_bm = BMp[0];
                BMp[0] = (uint16_t)((uint8_t)(int8_t)5) | ((uint16_t)((uint8_t)(int8_t)-5) << 8);
                dispatch_dh16(6.5f, 0u);
                if (!std::isnan(((const float *)bOut.contents)[0])) ok_daz = false;
                BMp[0] = orig_bm;
            }

            // (e) dh=128 N=4096 live Metal dense vs WD-CSD v6 parity
            bool ok_dh128 = true;
            {
                const uint32_t H = 4u, N = 4096u, C = 128u, nSp = 32u, maxSp = 32u, chkC = 4u, s_scr = 16u;
                float gk = 12.0f / std::sqrt(128.0f), sink = 3.0f, margin = 6.5f;
                id<MTLBuffer> bQ = [dev newBufferWithLength:H * 128 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bK = [dev newBufferWithLength:H * N * 128 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bV = [dev newBufferWithLength:H * N * 128 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOcc = [dev newBufferWithLength:H * N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRmd = [dev newBufferWithLength:H * N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYr  = [dev newBufferWithLength:H * 128 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSp  = [dev newBufferWithLength:H * C * 8 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBM  = [dev newBufferWithLength:H * C * 128 * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBS  = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRM  = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOM  = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bRDM = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bUB  = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPM  = [dev newBufferWithLength:H * s_scr * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPMP = [dev newBufferWithLength:H * s_scr * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPP  = [dev newBufferWithLength:H * s_scr * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bHB  = [dev newBufferWithLength:H * C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bHC  = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPiv = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bAnc = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPO  = [dev newBufferWithLength:H * nSp * 128 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPML = [dev newBufferWithLength:H * nSp * 8 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bFin = [dev newBufferWithLength:H * 128 * 4 options:MTLResourceStorageModeShared];

                float *Qp = (float *)bQ.contents, *Op = (float *)bOcc.contents, *Rp = (float *)bRmd.contents, *Yrp = (float *)bYr.contents;
                uint16_t *Kp = (uint16_t *)bK.contents, *Vp = (uint16_t *)bV.contents, *BMp = (uint16_t *)bBM.contents;
                uint32_t *Spp = (uint32_t *)bSp.contents;
                float *BSp = (float *)bBS.contents, *RMp = (float *)bRM.contents, *OMp = (float *)bOM.contents, *RDMp = (float *)bRDM.contents;
                std::vector<float> k_f32(N * 128u);
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t d = 0; d < 128u; ++d) { Qp[h*128u+d] = round_to_bf16_f32((float)rand_normal(rng)); Yrp[h*128u+d] = 0.1f; }
                    for (uint32_t c = 0; c < C; ++c) {
                        uint32_t s0 = c * 32u, s1 = s0 + 32u;
                        Spp[(h*C + c)*2u] = s0; Spp[(h*C + c)*2u + 1u] = s1;
                        float topic[128];
                        for (uint32_t d = 0; d < 128u; ++d) topic[d] = (c == 0u) ? Qp[h*128u+d] : (float)rand_normal(rng);
                        for (uint32_t t = s0; t < s1; ++t) {
                            for (uint32_t d = 0; d < 128u; ++d) {
                                float kf = round_to_bf16_f32(topic[d] + 0.08f * (float)rand_normal(rng));
                                k_f32[t*128u+d] = kf;
                                Kp[(h*N + t)*128u + d] = f32_to_bf16(kf);
                                Vp[(h*N + t)*128u + d] = f32_to_bf16((float)std::tanh(rand_normal(rng)));
                            }
                            Op[h*N + t] = (c >= 32u) ? -10.0f : 0.0f;
                            Rp[h*N + t] = -0.1f * (float)c / (float)C;
                        }
                        build_cluster_envelope(k_f32.data(), Op + h*N, Rp + h*N, 128u, s0, s1,
                                               BMp + (h*C+c)*128u, BSp[h*C+c], RMp[h*C+c], OMp[h*C+c], RDMp[h*C+c]);
                    }
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pScr128];
                [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bBM offset:0 atIndex:1];
                [e setBuffer:bBS offset:0 atIndex:2]; [e setBuffer:bRM offset:0 atIndex:3];
                [e setBuffer:bOM offset:0 atIndex:4]; [e setBuffer:bRDM offset:0 atIndex:5];
                [e setBuffer:bUB offset:0 atIndex:6]; [e setBuffer:bPM offset:0 atIndex:7];
                [e setBuffer:bPMP offset:0 atIndex:8]; [e setBuffer:bPP offset:0 atIndex:9];
                [e setBytes:&H length:4 atIndex:10]; [e setBytes:&C length:4 atIndex:11];
                [e setBytes:&s_scr length:4 atIndex:12]; [e setBytes:&gk length:4 atIndex:13];
                [e dispatchThreadgroups:MTLSizeMake(s_scr, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:pCmp128];
                [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                [e setBuffer:bOcc offset:0 atIndex:2]; [e setBuffer:bRmd offset:0 atIndex:3];
                [e setBuffer:bSp offset:0 atIndex:4]; [e setBuffer:bUB offset:0 atIndex:5];
                [e setBuffer:bPM offset:0 atIndex:6]; [e setBuffer:bPMP offset:0 atIndex:7];
                [e setBuffer:bPP offset:0 atIndex:8]; [e setBuffer:bHB offset:0 atIndex:9];
                [e setBuffer:bHC offset:0 atIndex:10]; [e setBuffer:bPiv offset:0 atIndex:11];
                [e setBuffer:bAnc offset:0 atIndex:12]; [e setBytes:&N length:4 atIndex:13];
                [e setBytes:&C length:4 atIndex:14]; [e setBytes:&s_scr length:4 atIndex:15];
                [e setBytes:&gk length:4 atIndex:16]; [e setBytes:&sink length:4 atIndex:17];
                [e setBytes:&margin length:4 atIndex:18];
                [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:pGth128];
                [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bOcc offset:0 atIndex:3];
                [e setBuffer:bRmd offset:0 atIndex:4]; [e setBuffer:bSp offset:0 atIndex:5];
                [e setBuffer:bHB offset:0 atIndex:6]; [e setBuffer:bHC offset:0 atIndex:7];
                [e setBuffer:bPO offset:0 atIndex:8]; [e setBuffer:bPML offset:0 atIndex:9];
                [e setBytes:&N length:4 atIndex:10]; [e setBytes:&C length:4 atIndex:11];
                [e setBytes:&maxSp length:4 atIndex:12]; [e setBytes:&chkC length:4 atIndex:13];
                [e setBytes:&gk length:4 atIndex:14];
                [e dispatchThreadgroups:MTLSizeMake(H, maxSp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                uint32_t dyn = 0u;
                [e setComputePipelineState:pRed128];
                [e setBuffer:bPO offset:0 atIndex:0]; [e setBuffer:bPML offset:0 atIndex:1];
                [e setBuffer:bHC offset:0 atIndex:2]; [e setBuffer:bYr offset:0 atIndex:3];
                [e setBuffer:bFin offset:0 atIndex:4]; [e setBytes:&maxSp length:4 atIndex:5];
                [e setBytes:&chkC length:4 atIndex:6]; [e setBytes:&dyn length:4 atIndex:7];
                [e setBytes:&sink length:4 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const uint32_t *hcp = (const uint32_t *)bHC.contents, *hbp = (const uint32_t *)bHB.contents;
                const float *finp = (const float *)bFin.contents;
                for (uint32_t h = 0; h < H; ++h) {
                    if (hcp[h] == 0xFFFFFFFFu || hcp[h] == 0u || hcp[h] >= C) ok_dh128 = false;
                    // Exact FP64 kept ref
                    double m = (double)sink, l = 1.0, acc[128];
                    for (uint32_t d = 0; d < 128u; ++d) acc[d] = (double)Yrp[h*128u+d];
                    for (uint32_t bi = 0; bi < hcp[h]; ++bi) {
                        uint32_t c = hbp[h*C + bi];
                        for (uint32_t t = c*32u; t < (c+1u)*32u; ++t) {
                            double dot = 0.0;
                            for (uint32_t d = 0; d < 128u; ++d) dot += (double)Qp[h*128u+d] * (double)bf16_to_f32(Kp[(h*N+t)*128u+d]);
                            double s = (double)gk * dot + (double)Op[h*N+t] + (double)Rp[h*N+t];
                            double mn = std::max(m, s), al = std::exp(m - mn), wt = std::exp(s - mn);
                            l = l * al + wt; m = mn;
                            for (uint32_t d = 0; d < 128u; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(Vp[(h*N+t)*128u+d]) * wt;
                        }
                    }
                    for (uint32_t d = 0; d < 128u; ++d) {
                        double ref = acc[d] / l;
                        if (!std::isfinite(finp[h*128u+d]) || std::fabs((double)finp[h*128u+d] - ref) > 1e-4) ok_dh128 = false;
                    }
                }
            }

            printf("[SELFTEST cdqi_v4 HAVE_M1MAX_SENSE=%d] fwht64=%d w4h64=%d w4plain=%d bscale_fp64=%d v6_csot=%d daz_pois=%d fp16_env=%d dh128=%d\n",
                   (int)HAVE_M1MAX_SENSE, (int)ok_fwht, (int)ok_w4h64, (int)ok_w4plain,
                   (int)ok_bscale, (int)ok_v6_csot, (int)ok_daz, (int)ok_fp16_env, (int)ok_dh128);
            return (ok_fwht && ok_w4h64 && ok_w4plain && ok_bscale && ok_v6_csot && ok_daz && ok_fp16_env && ok_dh128) ? 0 : 1;
        }

        // ==================== 2. eval_w4: Live Metal FP32 vs W4-H64 vs Plain W4 ====================
        if (cmd == "eval_w4") {
            if (argc < 4) { fprintf(stderr, "Usage: %s eval_w4 <in.bin> <out.json>\n", argv[0]); return 1; }
            std::ifstream f(argv[2], std::ios::binary);
            if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", argv[2]); return 1; }
            uint64_t magic = 0; read_exact(f, &magic, 1);
            if (magic != 0x4344514957343031ULL) { fprintf(stderr, "FATAL: bad eval_w4 magic\n"); return 1; }
            CdqiV4Weights w = read_cdqi_weights(f);

            // Pack all 9 linear layers in BOTH W4-H64 and Plain W4!
            std::array<PackedW4Layer, 9> layers_h64 = {
                pack_linear_layer(dev, 64, 64, w.wq.data(), nullptr, true),
                pack_linear_layer(dev, 64, 64, w.wk.data(), nullptr, true),
                pack_linear_layer(dev, 64, 64, w.wv.data(), nullptr, true),
                pack_linear_layer(dev, 64, 64, w.wo.data(), nullptr, true),
                pack_linear_layer(dev,  4, 64, w.w_beta_w.data(), w.w_beta_b.data(), true),
                pack_linear_layer(dev,128, 64, w.w_gate.data(), nullptr, true),
                pack_linear_layer(dev,128, 64, w.w_up.data(), nullptr, true),
                pack_linear_layer(dev, 64,128, w.w_down.data(), nullptr, true),
                pack_linear_layer(dev, 32, 64, w.head_w.data(), nullptr, true),
            };
            std::array<PackedW4Layer, 9> layers_plain = {
                pack_linear_layer(dev, 64, 64, w.wq.data(), nullptr, false),
                pack_linear_layer(dev, 64, 64, w.wk.data(), nullptr, false),
                pack_linear_layer(dev, 64, 64, w.wv.data(), nullptr, false),
                pack_linear_layer(dev, 64, 64, w.wo.data(), nullptr, false),
                pack_linear_layer(dev,  4, 64, w.w_beta_w.data(), w.w_beta_b.data(), false),
                pack_linear_layer(dev,128, 64, w.w_gate.data(), nullptr, false),
                pack_linear_layer(dev,128, 64, w.w_up.data(), nullptr, false),
                pack_linear_layer(dev, 64,128, w.w_down.data(), nullptr, false),
                pack_linear_layer(dev, 32, 64, w.head_w.data(), nullptr, false),
            };
            int min_c_h = 7, max_c_h = -7, min_c_p = 7, max_c_p = -7;
            uint64_t m8_h = 0, m8_p = 0;
            size_t fp32_bytes = 0, q4_bytes = 0;
            for (int i = 0; i < 9; ++i) {
                min_c_h = std::min(min_c_h, layers_h64[i].min_code);
                max_c_h = std::max(max_c_h, layers_h64[i].max_code);
                m8_h += layers_h64[i].minus8_count;
                min_c_p = std::min(min_c_p, layers_plain[i].min_code);
                max_c_p = std::max(max_c_p, layers_plain[i].max_code);
                m8_p += layers_plain[i].minus8_count;
                fp32_bytes += (size_t)layers_h64[i].N * layers_h64[i].K * 4;
                q4_bytes   += (size_t)layers_h64[i].N * (layers_h64[i].K / 64u) * 36u;
            }

            // Per-layer exact Metal vs CPU probe (9 layers x 16 rows)
            const char *lnames[9] = {"wq","wk","wv","wo","w_beta","w_gate","w_up","w_down","head"};
            double layer_max_err_h64 = 0.0, layer_max_err_plain = 0.0;
            uint32_t n_layer_probes = 0; read_exact(f, &n_layer_probes, 1);
            for (uint32_t li = 0; li < n_layer_probes; ++li) {
                uint32_t M_p = 0, K_p = 0, N_p = 0;
                read_exact(f, &M_p, 1); read_exact(f, &K_p, 1); read_exact(f, &N_p, 1);
                std::vector<float> X(M_p * K_p), ref_h(M_p * N_p), ref_p(M_p * N_p);
                read_exact(f, X.data(), X.size());
                read_exact(f, ref_h.data(), ref_h.size());
                read_exact(f, ref_p.data(), ref_p.size());
                id<MTLBuffer> bx = [dev newBufferWithLength:X.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:ref_h.size() * 4 options:MTLResourceStorageModeShared];
                std::memcpy(bx.contents, X.data(), X.size() * 4);
                run_metal_linear(queue, pLinFp, pLinW4, layers_h64[li], bx, by, M_p, 1);
                const float *gh = (const float *)by.contents;
                for (size_t j = 0; j < ref_h.size(); ++j)
                    layer_max_err_h64 = std::max(layer_max_err_h64, (double)std::fabs(gh[j] - ref_h[j]));
                run_metal_linear(queue, pLinFp, pLinW4, layers_plain[li], bx, by, M_p, 2);
                const float *gp = (const float *)by.contents;
                for (size_t j = 0; j < ref_p.size(); ++j)
                    layer_max_err_plain = std::max(layer_max_err_plain, (double)std::fabs(gp[j] - ref_p[j]));
            }
            (void)lnames;

            uint32_t n_cases = 0; read_exact(f, &n_cases, 1);
            std::ofstream jf(argv[3]);
            jf << "{\n"
               << "  \"w4_h64_min_code\": " << min_c_h << ", \"w4_h64_max_code\": " << max_c_h << ", \"w4_h64_minus8_clamped\": " << m8_h << ",\n"
               << "  \"w4_plain_min_code\": " << min_c_p << ", \"w4_plain_max_code\": " << max_c_p << ", \"w4_plain_minus8_clamped\": " << m8_p << ",\n"
               << "  \"linear_fp32_bytes\": " << fp32_bytes << ", \"linear_q4_packed_bytes\": " << q4_bytes << ",\n"
               << "  \"layer_parity_max_err_w4_h64\": " << std::scientific << std::setprecision(4) << layer_max_err_h64 << ",\n"
               << "  \"layer_parity_max_err_w4_plain\": " << layer_max_err_plain << ",\n"
               << "  \"cases\": [\n";

            for (uint32_t ci = 0; ci < n_cases; ++ci) {
                uint32_t B = 0, T = 0, is_null = 0;
                read_exact(f, &B, 1); read_exact(f, &T, 1); read_exact(f, &is_null, 1);
                std::vector<uint32_t> keys((size_t)B * T), vals((size_t)B * T), targets(B);
                std::vector<float> cpu_fp32(B * 32u), cpu_h64(B * 32u), cpu_pln(B * 32u);
                read_exact(f, keys.data(), keys.size());
                read_exact(f, vals.data(), vals.size());
                read_exact(f, targets.data(), targets.size());
                read_exact(f, cpu_fp32.data(), cpu_fp32.size());
                read_exact(f, cpu_h64.data(), cpu_h64.size());
                read_exact(f, cpu_pln.data(), cpu_pln.size());

                auto eval_one = [&](int mode, const std::array<PackedW4Layer, 9> &ls, const std::vector<float> &cpu_ref,
                                    uint32_t &corr, uint32_t &am_match, double &mx_err, double &rms_err) {
                    std::vector<float> lg = run_cdqi_forward_metal_linears(dev, queue, pLinFp, pLinW4, w, ls,
                                                                           keys.data(), vals.data(), B, T, mode);
                    corr = 0; am_match = 0; mx_err = 0.0; double s2 = 0.0;
                    for (uint32_t b = 0; b < B; ++b) {
                        uint32_t pg = 0, pr = 0; float mg = -1e30f, mr = -1e30f;
                        for (uint32_t c = 0; c < 32u; ++c) {
                            float gv = lg[b * 32u + c], rv = cpu_ref[b * 32u + c];
                            if (gv > mg) { mg = gv; pg = c; }
                            if (rv > mr) { mr = rv; pr = c; }
                            double df = std::fabs((double)gv - (double)rv);
                            mx_err = std::max(mx_err, df); s2 += df * df;
                        }
                        if (pg == targets[b]) corr++;
                        if (pg == pr) am_match++;
                    }
                    rms_err = std::sqrt(s2 / (double)(B * 32u));
                };

                uint32_t c0, a0, c1, a1, c2, a2; double e0, r0, e1, r1, e2, r2;
                eval_one(0, layers_h64,   cpu_fp32, c0, a0, e0, r0);
                eval_one(1, layers_h64,   cpu_h64,  c1, a1, e1, r1);
                eval_one(2, layers_plain, cpu_pln,  c2, a2, e2, r2);

                jf << "    {\"B\": " << B << ", \"T\": " << T << ", \"is_null\": " << is_null
                   << ", \"fp32_corr\": " << c0 << ", \"fp32_am_match\": " << a0
                   << ", \"fp32_max_err\": " << std::scientific << std::setprecision(4) << e0 << ", \"fp32_rms_err\": " << r0
                   << ", \"w4_h64_corr\": " << c1 << ", \"w4_h64_am_match\": " << a1
                   << ", \"w4_h64_max_err\": " << e1 << ", \"w4_h64_rms_err\": " << r1
                   << ", \"w4_plain_corr\": " << c2 << ", \"w4_plain_am_match\": " << a2
                   << ", \"w4_plain_max_err\": " << e2 << ", \"w4_plain_rms_err\": " << r2
                   << "}" << (ci + 1 < n_cases ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
            return 0;
        }

        // ==================== 3. eval_sparse: 3-Mode Live Metal WD-CSD v6 Pruning ====================
        if (cmd == "eval_sparse") {
            if (argc < 4) { fprintf(stderr, "Usage: %s eval_sparse <in.bin> <out.json>\n", argv[0]); return 1; }
            std::ifstream f(argv[2], std::ios::binary);
            if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", argv[2]); return 1; }
            uint64_t magic = 0; read_exact(f, &magic, 1);
            if (magic != 0x4344514953503031ULL) { fprintf(stderr, "FATAL: bad eval_sparse magic\n"); return 1; }
            CdqiV4Weights w = read_cdqi_weights(f);
            uint32_t n_cases = 0; read_exact(f, &n_cases, 1);
            double frq = (double)m1max_read_cntfrq();

            std::ofstream jf(argv[3]);
            jf << "{\n  \"results\": [\n";
            bool first_entry = true;

            for (uint32_t ci = 0; ci < n_cases; ++ci) {
                uint32_t B = 0, H = 0, N = 0, DH = 0;
                read_exact(f, &B, 1); read_exact(f, &H, 1); read_exact(f, &N, 1); read_exact(f, &DH, 1);
                uint32_t BH = B * H;
                std::vector<float> Q_last(BH * DH), K_past(BH * N * DH), V_past(BH * N * DH);
                std::vector<uint32_t> K_ids(B * N), targets(B);
                std::vector<float> Occ_last(BH * N), Rmd_last(H * N), Y_rec(BH * DH), GK(H), Sink(H), H_last(B * 64u);
                read_exact(f, Q_last.data(), Q_last.size());
                read_exact(f, K_past.data(), K_past.size());
                read_exact(f, V_past.data(), V_past.size());
                read_exact(f, K_ids.data(), K_ids.size());
                read_exact(f, Occ_last.data(), Occ_last.size());
                read_exact(f, Rmd_last.data(), Rmd_last.size());
                read_exact(f, Y_rec.data(), Y_rec.size());
                read_exact(f, GK.data(), GK.size());
                read_exact(f, Sink.data(), Sink.size());
                read_exact(f, H_last.data(), H_last.size());
                read_exact(f, targets.data(), targets.size());

                // Exact dense FP64 reference y_last and dense accuracy
                std::vector<float> y_dense(BH * DH);
                for (uint32_t bh = 0; bh < BH; ++bh) {
                    uint32_t hi = bh % H;
                    const float *qh = &Q_last[bh * DH];
                    double gk = (double)GK[hi], sk = (double)Sink[hi];
                    double mx = sk;
                    std::vector<double> sc(N);
                    for (uint32_t t = 0; t < N; ++t) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < DH; ++d) dot += (double)qh[d] * (double)K_past[(bh * N + t) * DH + d];
                        sc[t] = gk * dot + (double)Occ_last[bh * N + t] + (double)Rmd_last[hi * N + t];
                        if (sc[t] > mx) mx = sc[t];
                    }
                    double l = std::exp(sk - mx), acc[16];
                    for (uint32_t d = 0; d < DH; ++d) acc[d] = l * (double)Y_rec[bh * DH + d];
                    for (uint32_t t = 0; t < N; ++t) {
                        double wt = std::exp(sc[t] - mx); l += wt;
                        for (uint32_t d = 0; d < DH; ++d) acc[d] += wt * (double)V_past[(bh * N + t) * DH + d];
                    }
                    for (uint32_t d = 0; d < DH; ++d) y_dense[bh * DH + d] = (float)(acc[d] / l);
                }
                std::vector<float> dense_lg = run_cdqi_tail_fp32(w, y_dense.data(), H_last.data(), B);
                uint32_t dense_corr = 0;
                for (uint32_t b = 0; b < B; ++b) {
                    uint32_t p = 0; float mv = -1e30f;
                    for (uint32_t c = 0; c < 32u; ++c) if (dense_lg[b*32u+c] > mv) { mv = dense_lg[b*32u+c]; p = c; }
                    if (p == targets[b]) dense_corr++;
                }

                // Full 2x3 matched-cap grouping modes (closing B1 cluster-cap confound):
                // 0=key_id_bucket(<=16), 1=time_order_bc16(16), 2=pca_group_max16(<=16),
                // 3=key_id_bucket_max5(<=5), 4=time_order_bc4(4), 5=pca_group_max5(<=5)
                const char *mnames[6] = {
                    "key_id_bucket", "time_order_bc16", "pca_group_max16",
                    "key_id_bucket_max5", "time_order_bc4", "pca_group_max5"
                };
                for (int gmode = 0; gmode < 6; ++gmode) {
                    uint64_t t_b0 = m1max_read_cntvct();
                    std::vector<float> K_s(BH * N * DH), V_s(BH * N * DH), Occ_s(BH * N), Rmd_s(BH * N);
                    std::vector<uint32_t> ClOff(BH + 1u, 0u);
                    std::vector<std::pair<uint32_t, uint32_t>> all_spans;
                    std::vector<uint16_t> all_bm;
                    std::vector<float> all_bs, all_rm, all_om, all_rmdm;

                    for (uint32_t bh = 0; bh < BH; ++bh) {
                        uint32_t b = bh / H, hi = bh % H;
                        ClOff[bh] = (uint32_t)all_spans.size();
                        std::vector<uint32_t> perm(N);
                        for (uint32_t i = 0; i < N; ++i) perm[i] = i;
                        std::vector<std::pair<uint32_t, uint32_t>> local_spans;

                        if (gmode == 0 || gmode == 3) {
                            uint32_t cap = (gmode == 0) ? 16u : 5u;
                            std::vector<uint32_t> bkeys(N);
                            for (uint32_t i = 0; i < N; ++i)
                                bkeys[i] = (Occ_last[bh * N + i] < -3.0f ? 64u : 0u) + K_ids[b * N + i];
                            std::stable_sort(perm.begin(), perm.end(), [&](uint32_t i, uint32_t j) { return bkeys[i] < bkeys[j]; });
                            uint32_t cur = 0;
                            while (cur < N) {
                                uint32_t bv = bkeys[perm[cur]], ed = cur + 1u;
                                while (ed < N && bkeys[perm[ed]] == bv && (ed - cur) < cap) ed++;
                                local_spans.push_back({cur, ed});
                                cur = ed;
                            }
                        } else if (gmode == 1 || gmode == 4) {
                            uint32_t cap = (gmode == 1) ? 16u : 4u;
                            for (uint32_t cur = 0; cur < N; cur += cap)
                                local_spans.push_back({cur, std::min(N, cur + cap)});
                        } else {
                            uint32_t cap = (gmode == 2) ? 16u : 5u;
                            pca_recursive_split(&K_past[(size_t)bh * N * DH], DH, perm, 0u, N, cap, local_spans);
                        }

                        for (uint32_t i = 0; i < N; ++i) {
                            uint32_t src = perm[i];
                            std::memcpy(&K_s[(bh * N + i) * DH], &K_past[(bh * N + src) * DH], DH * 4);
                            std::memcpy(&V_s[(bh * N + i) * DH], &V_past[(bh * N + src) * DH], DH * 4);
                            Occ_s[bh * N + i] = Occ_last[bh * N + src];
                            Rmd_s[bh * N + i] = Rmd_last[hi * N + src];
                        }
                        for (auto &sp : local_spans) {
                            size_t old_bm = all_bm.size();
                            all_bm.resize(old_bm + DH);
                            float bs = 0, rm = 0, om = 0, rmdm = 0;
                            build_cluster_envelope(&K_s[bh * N * DH], &Occ_s[bh * N], &Rmd_s[bh * N],
                                                   DH, sp.first, sp.second, &all_bm[old_bm], bs, rm, om, rmdm);
                            all_spans.push_back(sp);
                            all_bs.push_back(bs); all_rm.push_back(rm); all_om.push_back(om); all_rmdm.push_back(rmdm);
                        }
                    }
                    ClOff[BH] = (uint32_t)all_spans.size();
                    uint64_t t_b1 = m1max_read_cntvct();
                    double build_us_per_ex = ((double)(t_b1 - t_b0) * 1e6 / frq) / (double)B;

                    uint32_t TotC = (uint32_t)all_spans.size();
                    id<MTLBuffer> bQ   = [dev newBufferWithLength:Q_last.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bK   = [dev newBufferWithLength:K_s.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bV   = [dev newBufferWithLength:V_s.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOcc = [dev newBufferWithLength:Occ_s.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRmd = [dev newBufferWithLength:Rmd_s.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bYr  = [dev newBufferWithLength:Y_rec.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bGK  = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bSk  = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOff = [dev newBufferWithLength:ClOff.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bSp  = [dev newBufferWithLength:TotC*8 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bBM  = [dev newBufferWithLength:all_bm.size()*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bBS  = [dev newBufferWithLength:TotC*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRM  = [dev newBufferWithLength:TotC*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOM  = [dev newBufferWithLength:TotC*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRDM = [dev newBufferWithLength:TotC*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bUB  = [dev newBufferWithLength:TotC*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bAnc = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPiv = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bKC  = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bKE  = [dev newBufferWithLength:BH*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOut = [dev newBufferWithLength:BH*DH*4 options:MTLResourceStorageModeShared];

                    std::memcpy(bQ.contents, Q_last.data(), Q_last.size()*4);
                    std::memcpy(bK.contents, K_s.data(), K_s.size()*4);
                    std::memcpy(bV.contents, V_s.data(), V_s.size()*4);
                    std::memcpy(bOcc.contents, Occ_s.data(), Occ_s.size()*4);
                    std::memcpy(bRmd.contents, Rmd_s.data(), Rmd_s.size()*4);
                    std::memcpy(bYr.contents, Y_rec.data(), Y_rec.size()*4);
                    for (uint32_t bh = 0; bh < BH; ++bh) {
                        ((float *)bGK.contents)[bh] = GK[bh % H];
                        ((float *)bSk.contents)[bh] = Sink[bh % H];
                    }
                    std::memcpy(bOff.contents, ClOff.data(), ClOff.size()*4);
                    for (uint32_t c = 0; c < TotC; ++c) {
                        ((uint32_t *)bSp.contents)[c*2u]   = all_spans[c].first;
                        ((uint32_t *)bSp.contents)[c*2u+1] = all_spans[c].second;
                    }
                    std::memcpy(bBM.contents, all_bm.data(), all_bm.size()*2);
                    std::memcpy(bBS.contents, all_bs.data(), TotC*4);
                    std::memcpy(bRM.contents, all_rm.data(), TotC*4);
                    std::memcpy(bOM.contents, all_om.data(), TotC*4);
                    std::memcpy(bRDM.contents, all_rmdm.data(), TotC*4);

                    // Separate FP16 probes (closing B3):
                    //   fp16_env=1: half BScale/mc/hc/RMid + FP32 ub (measures body rounding only)
                    //   fp16_env=2: FP32 body + final half(ub_raw) cast (isolates final cast under-bounds)
                    auto count_fp16_viols = [&](uint32_t mode_flag) -> uint64_t {
                        float m65 = 6.5f; uint64_t vcnt = 0;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pV6Dh16];
                        [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                        [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bOcc offset:0 atIndex:3];
                        [e setBuffer:bRmd offset:0 atIndex:4]; [e setBuffer:bYr offset:0 atIndex:5];
                        [e setBuffer:bGK offset:0 atIndex:6]; [e setBuffer:bSk offset:0 atIndex:7];
                        [e setBuffer:bOff offset:0 atIndex:8]; [e setBuffer:bSp offset:0 atIndex:9];
                        [e setBuffer:bBM offset:0 atIndex:10]; [e setBuffer:bBS offset:0 atIndex:11];
                        [e setBuffer:bRM offset:0 atIndex:12]; [e setBuffer:bOM offset:0 atIndex:13];
                        [e setBuffer:bRDM offset:0 atIndex:14]; [e setBuffer:bUB offset:0 atIndex:15];
                        [e setBuffer:bAnc offset:0 atIndex:16]; [e setBuffer:bPiv offset:0 atIndex:17];
                        [e setBuffer:bKC offset:0 atIndex:18]; [e setBuffer:bKE offset:0 atIndex:19];
                        [e setBuffer:bOut offset:0 atIndex:20];
                        [e setBytes:&BH length:4 atIndex:21]; [e setBytes:&N length:4 atIndex:22];
                        [e setBytes:&m65 length:4 atIndex:23]; [e setBytes:&mode_flag length:4 atIndex:24];
                        [e dispatchThreadgroups:MTLSizeMake(BH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const float *ub16 = (const float *)bUB.contents;
                        for (uint32_t bh = 0; bh < BH; ++bh) {
                            uint32_t hi = bh % H; double gk = (double)GK[hi];
                            for (uint32_t gc = ClOff[bh]; gc < ClOff[bh + 1u]; ++gc) {
                                double ubv = (double)ub16[gc];
                                for (uint32_t t = all_spans[gc].first; t < all_spans[gc].second; ++t) {
                                    double dot = 0.0;
                                    for (uint32_t d = 0; d < DH; ++d) dot += (double)Q_last[bh*DH+d] * (double)K_s[(bh*N+t)*DH+d];
                                    double s = gk * dot + (double)Occ_s[bh*N+t] + (double)Rmd_s[bh*N+t];
                                    if (!std::isfinite(ubv) || s > ubv) { vcnt++; break; }
                                }
                            }
                        }
                        return vcnt;
                    };
                    uint64_t fp16_body_viols = count_fp16_viols(1u);
                    uint64_t fp16_cast_viols = count_fp16_viols(2u);

                    for (float mrg : {6.5f, 8.0f}) {
                        uint32_t f0 = 0u;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pV6Dh16];
                        [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                        [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bOcc offset:0 atIndex:3];
                        [e setBuffer:bRmd offset:0 atIndex:4]; [e setBuffer:bYr offset:0 atIndex:5];
                        [e setBuffer:bGK offset:0 atIndex:6]; [e setBuffer:bSk offset:0 atIndex:7];
                        [e setBuffer:bOff offset:0 atIndex:8]; [e setBuffer:bSp offset:0 atIndex:9];
                        [e setBuffer:bBM offset:0 atIndex:10]; [e setBuffer:bBS offset:0 atIndex:11];
                        [e setBuffer:bRM offset:0 atIndex:12]; [e setBuffer:bOM offset:0 atIndex:13];
                        [e setBuffer:bRDM offset:0 atIndex:14]; [e setBuffer:bUB offset:0 atIndex:15];
                        [e setBuffer:bAnc offset:0 atIndex:16]; [e setBuffer:bPiv offset:0 atIndex:17];
                        [e setBuffer:bKC offset:0 atIndex:18]; [e setBuffer:bKE offset:0 atIndex:19];
                        [e setBuffer:bOut offset:0 atIndex:20];
                        [e setBytes:&BH length:4 atIndex:21]; [e setBytes:&N length:4 atIndex:22];
                        [e setBytes:&mrg length:4 atIndex:23]; [e setBytes:&f0 length:4 atIndex:24];
                        [e dispatchThreadgroups:MTLSizeMake(BH, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        // 100% FP64 head/cluster audit + kept output parity!
                        const float *ubp = (const float *)bUB.contents, *ancp = (const float *)bAnc.contents;
                        const uint32_t *pivp = (const uint32_t *)bPiv.contents;
                        const uint32_t *kcp = (const uint32_t *)bKC.contents, *kep = (const uint32_t *)bKE.contents;
                        const float *outp = (const float *)bOut.contents;

                        uint64_t viols = 0, tot_c_h[4] = {}, kept_c_h[4] = {}, kept_e_tot = 0;
                        double max_err_fp64 = 0.0;
                        for (uint32_t bh = 0; bh < BH; ++bh) {
                            uint32_t hi = bh % H; double gk = (double)GK[hi], sk = (double)Sink[hi];
                            uint32_t c_beg = ClOff[bh], c_end = ClOff[bh + 1u];
                            tot_c_h[hi] += (c_end - c_beg);
                            kept_c_h[hi] += kcp[bh];
                            kept_e_tot += kep[bh];
                            double piv_mx = -1e300, glb_mx = -1e300;
                            double m_ref = sk, l_ref = 1.0, acc_ref[16];
                            for (uint32_t d = 0; d < DH; ++d) acc_ref[d] = (double)Y_rec[bh*DH+d];
                            double thresh = (double)ancp[bh] - (double)mrg;

                            for (uint32_t gc = c_beg; gc < c_end; ++gc) {
                                double ubv = (double)ubp[gc], bs = (double)all_bs[gc];
                                double cmx = -1e300;
                                bool kept_this = (ubv >= thresh);
                                for (uint32_t t = all_spans[gc].first; t < all_spans[gc].second; ++t) {
                                    double dot = 0.0;
                                    for (uint32_t d = 0; d < DH; ++d) {
                                        double kv = (double)K_s[(bh*N+t)*DH+d];
                                        int8_t lo = (int8_t)(all_bm[gc*DH+d] & 0xFFu), hi8 = (int8_t)(all_bm[gc*DH+d] >> 8);
                                        if (!std::isfinite(kv) || kv < (double)lo * bs || kv > (double)hi8 * bs) viols++;
                                        dot += (double)Q_last[bh*DH+d] * kv;
                                    }
                                    double s = gk * dot + (double)Occ_s[bh*N+t] + (double)Rmd_s[bh*N+t];
                                    if (!std::isfinite(s) || !std::isfinite(ubv) || s > ubv) viols++;
                                    cmx = std::max(cmx, s);
                                    if (kept_this) {
                                        double mn = std::max(m_ref, s), al = std::exp(m_ref - mn), wt = std::exp(s - mn);
                                        l_ref = l_ref * al + wt; m_ref = mn;
                                        for (uint32_t d = 0; d < DH; ++d) acc_ref[d] = acc_ref[d] * al + (double)V_s[(bh*N+t)*DH+d] * wt;
                                    }
                                }
                                if (gc == c_beg + pivp[bh]) piv_mx = cmx;
                                glb_mx = std::max(glb_mx, cmx);
                            }
                            if (!std::isfinite(ancp[bh]) || (double)ancp[bh] > std::max(sk, piv_mx) || (double)ancp[bh] > std::max(sk, glb_mx))
                                viols++;
                            for (uint32_t d = 0; d < DH; ++d) {
                                double rv = (kcp[bh] == 0u) ? (double)Y_rec[bh*DH+d] : (acc_ref[d] / l_ref);
                                double gv = (double)outp[bh*DH+d];
                                if (!std::isfinite(gv)) viols++;
                                else max_err_fp64 = std::max(max_err_fp64, std::fabs(gv - rv));
                            }
                        }

                        std::vector<float> sp_lg = run_cdqi_tail_fp32(w, outp, H_last.data(), B);
                        uint32_t sp_corr = 0;
                        for (uint32_t b = 0; b < B; ++b) {
                            uint32_t p = 0; float mv = -1e30f;
                            for (uint32_t c = 0; c < 32u; ++c) if (sp_lg[b*32u+c] > mv) { mv = sp_lg[b*32u+c]; p = c; }
                            if (p == targets[b]) sp_corr++;
                        }

                        uint64_t tot_c = tot_c_h[0]+tot_c_h[1]+tot_c_h[2]+tot_c_h[3];
                        uint64_t kept_c = kept_c_h[0]+kept_c_h[1]+kept_c_h[2]+kept_c_h[3];
                        uint64_t tot_e = (uint64_t)BH * N;
                        double cl_prn = 100.0 * (1.0 - (double)kept_c / (double)tot_c);
                        double top_h_prn = 0.0;
                        for (uint32_t hi = 0; hi < H; ++hi)
                            top_h_prn = std::max(top_h_prn, 100.0 * (1.0 - (double)kept_c_h[hi] / (double)tot_c_h[hi]));
                        double ent_skip = 100.0 * (1.0 - (double)kept_e_tot / (double)tot_e);
                        // FP16 KV = 64 B/entry (32 B K + 32 B V), envelope = 48 B/cluster
                        double bytes_pct = 100.0 * ((double)tot_c * 48.0 + (double)kept_e_tot * 64.0) / ((double)tot_e * 64.0);

                        if (!first_entry) jf << ",\n";
                        first_entry = false;
                        jf << "    {\"T\": " << (N + 1u) << ", \"B\": " << B << ", \"grouping\": \"" << mnames[gmode]
                           << "\", \"margin\": " << std::fixed << std::setprecision(1) << mrg
                           << ", \"total_clusters\": " << tot_c << ", \"kept_clusters\": " << kept_c
                           << ", \"total_entries\": " << tot_e << ", \"kept_entries\": " << kept_e_tot
                           << ", \"clusters_pruned_pct\": " << std::setprecision(2) << cl_prn
                           << ", \"top_head_clusters_pruned_pct\": " << top_h_prn
                           << ", \"entries_skipped_pct\": " << ent_skip
                           << ", \"bytes_read_pct_of_dense\": " << bytes_pct
                           << ", \"build_us_per_decode\": " << std::setprecision(2) << build_us_per_ex
                           << ", \"dense_corr\": " << dense_corr << ", \"sparse_corr\": " << sp_corr
                           << ", \"bound_violations\": " << viols
                           << ", \"fp16_body_fp32_ub_violations\": " << fp16_body_viols
                           << ", \"fp16_ub_cast_violations\": " << fp16_cast_viols
                           << ", \"max_out_err_vs_fp64\": " << std::scientific << std::setprecision(4) << max_err_fp64 << "}";
                    }
                }
            }
            jf << "\n  ]\n}\n";
            return 0;
        }

        // ==================== 4. bench_crossover: Live M1 Max dh=128 T=1K..64K Sweep ====================
        if (cmd == "bench_crossover") {
            if (argc < 3) { fprintf(stderr, "Usage: %s bench_crossover <out.csv>\n", argv[0]); return 1; }
            m1max_sense_ctx_t *sense = m1max_sense_create();
            id<MTLBuffer> scratchBuf = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
            std::ofstream fcsv(argv[2], std::ios::trunc);
            fcsv << "N,H,dh,arm,meta_bytes_per_cluster,total_clusters,kept_clusters,total_entries,kept_entries,"
                 << "clusters_pruned_pct,entries_skipped_pct,pca_build_ms,"
                 << "e2e_gpu_us,e2e_min_us,e2e_p95_us,eager_inclusive_us,"
                 << "screen_us,compact_us,gather_us,reduce_us,stage_sum_us,speedup_vs_dense_bf16,"
                 << "gfx_dcs_rd_mb,group13_slc_hit_rate,gpu_mj_per_decode,gpu_tok_per_joule,"
                 << "e2e_soc_mj_per_decode,e2e_soc_tok_per_joule,smc_phpc_w,smc_pmvr_w,smc_soc_compute_w,"
                 << "gpuph_weighted_mhz,gpuph_p6_locked,smc_fallback,cert_violations,"
                 << "linf_vs_stored_kept_fp64,stored_kept_bound_ftz\n";

            const uint32_t H = 4u, DH = 128u;
            const float margin = 6.5f;
            const uint32_t Ns[5] = {1024u, 4096u, 16384u, 32768u, 65536u};
            double frq = (double)m1max_read_cntfrq();

            for (uint32_t N : Ns) {
                @autoreleasepool {
                    uint64_t seed = 0xCD412800ULL ^ (uint64_t)N;
                    double kappa_n = std::max(1.0, std::log(M_E + (double)N) / std::log(M_E + 32.0));
                    float gk = (float)(16.0 * kappa_n);
                    float sink = (float)(3.0 * kappa_n);

                    id<MTLBuffer> bQ   = [dev newBufferWithLength:H * DH * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bK   = [dev newBufferWithLength:(size_t)H * N * DH * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bV   = [dev newBufferWithLength:(size_t)H * N * DH * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bOcc = [dev newBufferWithLength:(size_t)H * N * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRmd = [dev newBufferWithLength:(size_t)H * N * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bYr  = [dev newBufferWithLength:H * DH * 4 options:MTLResourceStorageModeShared];

                    float *Qp = (float *)bQ.contents, *Op = (float *)bOcc.contents, *Rp = (float *)bRmd.contents, *Yrp = (float *)bYr.contents;
                    uint16_t *Kp = (uint16_t *)bK.contents, *Vp = (uint16_t *)bV.contents;

                    // Unit-norm CDQI v4 dh=128 archive (||q||_2 < 1, ||k||_2 < 1, kappa(N) length scaling):
                    // 70% of past clusters carry stale CSOT occlusion (-10*kappa); ~25% live near-margin
                    // clusters survive (realistic ~70-75% entry skip matching CDQI v4), while high-sparse
                    // skips ~95%+ and markov_null skips 100% (returning y_rec directly).
                    const uint32_t C32 = N / 32u;
                    uint32_t win_c_h[4] = {};
                    std::vector<float> k_f32_all((size_t)H * N * DH);
                    double v_stored_inf = 0.0, k_max2 = 0.0, k_max_inf = 0.0;
                    for (uint32_t h = 0; h < H; ++h) {
                        uint64_t st = seed ^ ((uint64_t)(h + 1u) * 0x9E3779B97F4A7C15ULL);
                        std::vector<float> q_raw(DH);
                        double qn2 = 0.015625;
                        for (uint32_t d = 0; d < DH; ++d) { q_raw[d] = (float)rand_normal(st); qn2 += (double)q_raw[d]*q_raw[d]; }
                        double iq = 1.0 / std::sqrt(qn2);
                        for (uint32_t d = 0; d < DH; ++d) {
                            Qp[h*DH + d] = round_to_bf16_f32((float)(q_raw[d] * iq));
                            Yrp[h*DH + d] = 0.25f * (float)std::tanh(rand_normal(st));
                        }
                        uint32_t win_c = (uint32_t)(splitmix64_next(st) % std::max(1u, C32 / 4u));
                        win_c_h[h] = win_c;
                        for (uint32_t c = 0; c < C32; ++c) {
                            bool occluded = (c != win_c) && ((c % 10u) >= 3u); // 70% stale CSOT-occluded
                            bool near_live = (c != win_c) && !occluded;        // ~30% active near-margin clusters
                            float topic[128];
                            double tn2 = 0.015625;
                            for (uint32_t d = 0; d < DH; ++d) {
                                float z = (float)rand_normal(st);
                                if (c == win_c) topic[d] = 0.90f * Qp[h*DH + d] + 0.04f * z;
                                else if (near_live) topic[d] = 0.62f * Qp[h*DH + d] + 0.07f * z;
                                else topic[d] = z;
                                tn2 += (double)topic[d] * topic[d];
                            }
                            double it = 1.0 / std::sqrt(tn2);
                            for (uint32_t d = 0; d < DH; ++d) topic[d] = (float)(topic[d] * it);

                            for (uint32_t t = 0; t < 32u; ++t) {
                                uint32_t tok = c * 32u + t;
                                float rawk[128]; double kn2 = 0.015625;
                                for (uint32_t d = 0; d < DH; ++d) {
                                    rawk[d] = topic[d] + 0.012f * (float)rand_normal(st);
                                    kn2 += (double)rawk[d] * rawk[d];
                                }
                                double ik = 1.0 / std::sqrt(kn2);
                                double k2 = 0.0;
                                for (uint32_t d = 0; d < DH; ++d) {
                                    float kf = round_to_bf16_f32((float)(rawk[d] * ik));
                                    float vf = round_to_bf16_f32((float)std::tanh(0.8 * rand_normal(st) + 0.3 * kf));
                                    k_f32_all[((size_t)h * N + tok) * DH + d] = kf;
                                    Kp[((size_t)h * N + tok) * DH + d] = f32_to_bf16(kf);
                                    Vp[((size_t)h * N + tok) * DH + d] = f32_to_bf16(vf);
                                    k2 += (double)kf * (double)kf;
                                    k_max_inf = std::max(k_max_inf, (double)std::fabs(kf));
                                    v_stored_inf = std::max(v_stored_inf, (double)std::fabs(vf));
                                }
                                k_max2 = std::max(k_max2, std::sqrt(k2));
                                Op[(size_t)h * N + tok] = occluded ? (float)(-10.0 * kappa_n) : 0.0f;
                                Rp[(size_t)h * N + tok] = -0.25f * (float)(N - tok) / (float)N;
                            }
                        }
                    }

                    double q2m = 0.0, q1m = 0.0;
                    for (uint32_t h = 0; h < H; ++h) {
                        double n2 = 0.0, n1 = 0.0;
                        for (uint32_t d = 0; d < DH; ++d) { double v = (double)Qp[h*DH+d]; n2 += v*v; n1 += std::fabs(v); }
                        q2m = std::max(q2m, std::sqrt(n2)); q1m = std::max(q1m, n1);
                    }

                    // 1. Dense BF16 + CSOT + RMD + Sink baseline
                    uint32_t dnsSp = std::min(128u, std::max(16u, N / 64u));
                    id<MTLBuffer> bPO  = [dev newBufferWithLength:(size_t)H * 128u * DH * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPML = [dev newBufferWithLength:(size_t)H * 128u * 8 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bHC  = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bFin = [dev newBufferWithLength:H * DH * 4 options:MTLResourceStorageModeShared];

                    auto enc_dense = ^(id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:pDns128];
                        [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1];
                        [e setBuffer:bV offset:0 atIndex:2]; [e setBuffer:bOcc offset:0 atIndex:3];
                        [e setBuffer:bRmd offset:0 atIndex:4]; [e setBuffer:bPO offset:0 atIndex:5];
                        [e setBuffer:bPML offset:0 atIndex:6]; [e setBytes:&H length:4 atIndex:7];
                        [e setBytes:&N length:4 atIndex:8]; [e setBytes:&dnsSp length:4 atIndex:9];
                        [e setBytes:&gk length:4 atIndex:10];
                        [e dispatchThreadgroups:MTLSizeMake(dnsSp, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        uint32_t one = 1u;
                        [e setComputePipelineState:pRed128];
                        [e setBuffer:bPO offset:0 atIndex:0]; [e setBuffer:bPML offset:0 atIndex:1];
                        [e setBuffer:bHC offset:0 atIndex:2]; [e setBuffer:bYr offset:0 atIndex:3];
                        [e setBuffer:bFin offset:0 atIndex:4]; [e setBytes:&dnsSp length:4 atIndex:5];
                        [e setBytes:&one length:4 atIndex:6]; [e setBytes:&dnsSp length:4 atIndex:7];
                        [e setBytes:&sink length:4 atIndex:8];
                        [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_dense(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    // Exact FP64 dense check across all 4 heads
                    double err_dense = 0.0;
                    for (uint32_t h = 0; h < H; ++h) {
                        double m = (double)sink, l = 1.0, acc[128];
                        for (uint32_t d = 0; d < DH; ++d) acc[d] = (double)Yrp[h*DH+d];
                        for (uint32_t t = 0; t < N; ++t) {
                            double dot = 0.0;
                            for (uint32_t d = 0; d < DH; ++d) dot += (double)Qp[h*DH+d] * (double)k_f32_all[((size_t)h*N+t)*DH+d];
                            double s = (double)gk * dot + (double)Op[(size_t)h*N+t] + (double)Rp[(size_t)h*N+t];
                            double mn = std::max(m, s), al = std::exp(m - mn), wt = std::exp(s - mn);
                            l = l * al + wt; m = mn;
                            for (uint32_t d = 0; d < DH; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(Vp[((size_t)h*N+t)*DH+d]) * wt;
                        }
                        for (uint32_t d = 0; d < DH; ++d)
                            err_dense = std::max(err_dense, std::fabs((double)((const float *)bFin.contents)[h*DH+d] - acc[d] / l));
                    }
                    double bnd_dense = certify_output_bound_ftz(DH, 32u, N, C32, dnsSp, 1u, gk, q2m, q1m, 2.0*k_max2, 2.0*k_max_inf, v_stored_inf);
                    GpuBenchResult bd = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, enc_dense);
                    double egr_d = time_eager_single_cb_us(queue, enc_dense);
                    double dense_us = bd.med_us;
                    printf("  [XOVER] N=%5u dense_bf16_csot      | %7.1fus (egr=%7.1f, 1.00x) | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                           N, bd.med_us, egr_d, bd.gfx_dcs_rd_mb, bd.gpu_mj, bd.e2e_soc_mj, bd.gpuph_p6_locked);
                    fcsv << N << ",4,128,dense_bf16_csot,0," << (H*C32) << "," << (H*C32) << "," << (H*N) << "," << (H*N)
                         << ",0.00,0.00,0.00," << std::fixed << std::setprecision(2)
                         << bd.med_us << "," << bd.min_us << "," << bd.p95_us << "," << egr_d
                         << ",0.00,0.00," << bd.med_us << ",0.00," << bd.med_us << ",1.00,"
                         << std::setprecision(3) << bd.gfx_dcs_rd_mb << "," << std::setprecision(4) << bd.group13_slc_hit << ","
                         << bd.gpu_mj << "," << std::setprecision(1) << bd.gpu_tok_per_j << ","
                         << std::setprecision(4) << bd.e2e_soc_mj << "," << std::setprecision(1) << bd.e2e_soc_tpj << ","
                         << std::setprecision(2) << bd.smc_phpc_w << "," << bd.smc_pmvr_w << "," << bd.smc_soc_w << ","
                         << std::setprecision(1) << bd.gpuph_mhz << "," << bd.gpuph_p6_locked << "," << bd.smc_fallback << ",0,"
                         << std::scientific << std::setprecision(4) << err_dense << "," << bnd_dense << "\n";
                    fcsv.flush();

                    // Helper to benchmark a sparse v6 dh=128 arm
                    auto run_sparse_arm = [&](const char *arm_name, uint32_t C_arm, bool do_pca, float sink_arm, float occ_override) {
                        id<MTLBuffer> bK_s  = [dev newBufferWithLength:(size_t)H * N * DH * 2 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bV_s  = [dev newBufferWithLength:(size_t)H * N * DH * 2 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bOc_s = [dev newBufferWithLength:(size_t)H * N * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bRm_s = [dev newBufferWithLength:(size_t)H * N * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bSp   = [dev newBufferWithLength:(size_t)H * C_arm * 8 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bBM   = [dev newBufferWithLength:(size_t)H * C_arm * DH * 2 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bBS   = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bRM   = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bOM   = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bRDM  = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        uint32_t s_scr = (C_arm <= 64u) ? 4u : ((C_arm <= 512u) ? 16u : 32u);
                        uint32_t chkC  = (C_arm <= 256u) ? 4u : 8u;
                        uint32_t maxSp = std::min(64u, std::max(1u, (C_arm + chkC - 1u) / chkC));
                        id<MTLBuffer> bUB   = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bPM   = [dev newBufferWithLength:(size_t)H * s_scr * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bPMP  = [dev newBufferWithLength:(size_t)H * s_scr * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bPP   = [dev newBufferWithLength:(size_t)H * s_scr * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bHB   = [dev newBufferWithLength:(size_t)H * C_arm * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bPiv  = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bAnc  = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];

                        uint16_t *Ks_p = (uint16_t *)bK_s.contents, *Vs_p = (uint16_t *)bV_s.contents;
                        float *Os_p = (float *)bOc_s.contents, *Rs_p = (float *)bRm_s.contents;
                        uint32_t *Spp = (uint32_t *)bSp.contents;
                        uint16_t *BMp = (uint16_t *)bBM.contents;
                        float *BSp = (float *)bBS.contents, *RMp = (float *)bRM.contents, *OMp = (float *)bOM.contents, *RDMp = (float *)bRDM.contents;

                        uint64_t tb0 = m1max_read_cntvct();
                        double m_max2 = 0.0, m_max_inf = 0.0;
                        std::vector<float> k_perm_f32((size_t)N * DH);
                        for (uint32_t h = 0; h < H; ++h) {
                            std::vector<uint32_t> perm(N);
                            for (uint32_t i = 0; i < N; ++i) perm[i] = i;
                            std::vector<std::pair<uint32_t, uint32_t>> spans;
                            if (do_pca) {
                                // Deterministically shuffle token order first so PCA has ZERO order/key-ID hints!
                                uint64_t sh_st = seed ^ (0x51A7BEEFULL + (uint64_t)h);
                                for (uint32_t i = N - 1u; i > 0u; --i) {
                                    uint32_t j = (uint32_t)(splitmix64_next(sh_st) % (i + 1u));
                                    std::swap(perm[i], perm[j]);
                                }
                                pca_recursive_split(&k_f32_all[(size_t)h * N * DH], DH, perm, 0u, N, N / C_arm, spans);
                            } else {
                                uint32_t bc = N / C_arm;
                                for (uint32_t c = 0; c < C_arm; ++c) spans.push_back({c * bc, (c + 1u) * bc});
                            }
                            for (uint32_t i = 0; i < N; ++i) {
                                uint32_t src = perm[i];
                                std::memcpy(&k_perm_f32[(size_t)i * DH], &k_f32_all[((size_t)h * N + src) * DH], DH * 4);
                                std::memcpy(&Ks_p[((size_t)h * N + i) * DH], &Kp[((size_t)h * N + src) * DH], DH * 2);
                                std::memcpy(&Vs_p[((size_t)h * N + i) * DH], &Vp[((size_t)h * N + src) * DH], DH * 2);
                                float ov = Op[(size_t)h * N + src];
                                if (occ_override < 0.0f && ov == 0.0f && (src / 32u) != win_c_h[h] && ((src / 32u) % 20u != 0u)) ov = occ_override;
                                Os_p[(size_t)h * N + i] = ov;
                                Rs_p[(size_t)h * N + i] = Rp[(size_t)h * N + src];
                            }
                            for (uint32_t c = 0; c < C_arm; ++c) {
                                uint32_t s0 = spans[c].first, s1 = spans[c].second;
                                Spp[((size_t)h * C_arm + c) * 2u]     = s0;
                                Spp[((size_t)h * C_arm + c) * 2u + 1] = s1;
                                uint16_t *bmd = BMp + ((size_t)h * C_arm + c) * DH;
                                build_cluster_envelope(k_perm_f32.data(), Os_p + (size_t)h * N, Rs_p + (size_t)h * N,
                                                       DH, s0, s1, bmd, BSp[(size_t)h * C_arm + c],
                                                       RMp[(size_t)h * C_arm + c], OMp[(size_t)h * C_arm + c],
                                                       RDMp[(size_t)h * C_arm + c]);
                                double m2 = 0.0, bsc = (double)BSp[(size_t)h * C_arm + c];
                                for (uint32_t d = 0; d < DH; ++d) {
                                    int8_t lo = (int8_t)(bmd[d] & 0xFFu), hi8 = (int8_t)(bmd[d] >> 8);
                                    double mv = 0.5 * ((double)lo + (double)hi8) * bsc;
                                    m2 += mv * mv; m_max_inf = std::max(m_max_inf, std::fabs(mv));
                                }
                                m_max2 = std::max(m_max2, std::sqrt(m2));
                            }
                        }
                        uint64_t tb1 = m1max_read_cntvct();
                        double build_ms = do_pca ? ((double)(tb1 - tb0) * 1e3 / frq) : 0.0;

                        auto enc_scr = ^(id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:pScr128];
                            [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bBM offset:0 atIndex:1];
                            [e setBuffer:bBS offset:0 atIndex:2]; [e setBuffer:bRM offset:0 atIndex:3];
                            [e setBuffer:bOM offset:0 atIndex:4]; [e setBuffer:bRDM offset:0 atIndex:5];
                            [e setBuffer:bUB offset:0 atIndex:6]; [e setBuffer:bPM offset:0 atIndex:7];
                            [e setBuffer:bPMP offset:0 atIndex:8]; [e setBuffer:bPP offset:0 atIndex:9];
                            [e setBytes:&H length:4 atIndex:10]; [e setBytes:&C_arm length:4 atIndex:11];
                            [e setBytes:&s_scr length:4 atIndex:12]; [e setBytes:&gk length:4 atIndex:13];
                            [e dispatchThreadgroups:MTLSizeMake(s_scr, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto enc_cmp = ^(id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:pCmp128];
                            [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK_s offset:0 atIndex:1];
                            [e setBuffer:bOc_s offset:0 atIndex:2]; [e setBuffer:bRm_s offset:0 atIndex:3];
                            [e setBuffer:bSp offset:0 atIndex:4]; [e setBuffer:bUB offset:0 atIndex:5];
                            [e setBuffer:bPM offset:0 atIndex:6]; [e setBuffer:bPMP offset:0 atIndex:7];
                            [e setBuffer:bPP offset:0 atIndex:8]; [e setBuffer:bHB offset:0 atIndex:9];
                            [e setBuffer:bHC offset:0 atIndex:10]; [e setBuffer:bPiv offset:0 atIndex:11];
                            [e setBuffer:bAnc offset:0 atIndex:12]; [e setBytes:&N length:4 atIndex:13];
                            [e setBytes:&C_arm length:4 atIndex:14]; [e setBytes:&s_scr length:4 atIndex:15];
                            [e setBytes:&gk length:4 atIndex:16]; [e setBytes:&sink_arm length:4 atIndex:17];
                            [e setBytes:&margin length:4 atIndex:18];
                            [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto enc_gth = ^(id<MTLComputeCommandEncoder> e) {
                            [e setComputePipelineState:pGth128];
                            [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK_s offset:0 atIndex:1];
                            [e setBuffer:bV_s offset:0 atIndex:2]; [e setBuffer:bOc_s offset:0 atIndex:3];
                            [e setBuffer:bRm_s offset:0 atIndex:4]; [e setBuffer:bSp offset:0 atIndex:5];
                            [e setBuffer:bHB offset:0 atIndex:6]; [e setBuffer:bHC offset:0 atIndex:7];
                            [e setBuffer:bPO offset:0 atIndex:8]; [e setBuffer:bPML offset:0 atIndex:9];
                            [e setBytes:&N length:4 atIndex:10]; [e setBytes:&C_arm length:4 atIndex:11];
                            [e setBytes:&maxSp length:4 atIndex:12]; [e setBytes:&chkC length:4 atIndex:13];
                            [e setBytes:&gk length:4 atIndex:14];
                            [e dispatchThreadgroups:MTLSizeMake(H, maxSp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto enc_red = ^(id<MTLComputeCommandEncoder> e) {
                            uint32_t dyn = 0u;
                            [e setComputePipelineState:pRed128];
                            [e setBuffer:bPO offset:0 atIndex:0]; [e setBuffer:bPML offset:0 atIndex:1];
                            [e setBuffer:bHC offset:0 atIndex:2]; [e setBuffer:bYr offset:0 atIndex:3];
                            [e setBuffer:bFin offset:0 atIndex:4]; [e setBytes:&maxSp length:4 atIndex:5];
                            [e setBytes:&chkC length:4 atIndex:6]; [e setBytes:&dyn length:4 atIndex:7];
                            [e setBytes:&sink_arm length:4 atIndex:8];
                            [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto enc_full = ^(id<MTLComputeCommandEncoder> e) { enc_scr(e); enc_cmp(e); enc_gth(e); enc_red(e); };
                        {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            enc_full(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }

                        // 100% FP64 audit of all 4 heads + all clusters
                        const uint32_t *hcp = (const uint32_t *)bHC.contents, *hbp = (const uint32_t *)bHB.contents;
                        const float *ubp = (const float *)bUB.contents, *ancp = (const float *)bAnc.contents;
                        const uint32_t *pivp = (const uint32_t *)bPiv.contents;
                        const float *finp = (const float *)bFin.contents;
                        uint64_t viols = 0, kept_c_tot = 0, kept_e_tot = 0;
                        double err_k = 0.0;
                        for (uint32_t h = 0; h < H; ++h) {
                            if (hcp[h] == 0xFFFFFFFFu) { fprintf(stderr, "FATAL: poisoned head in crossover!\n"); std::exit(3); }
                            kept_c_tot += hcp[h];
                            double piv_mx = -1e300, glb_mx = -1e300;
                            for (uint32_t c = 0; c < C_arm; ++c) {
                                uint32_t s0 = Spp[((size_t)h*C_arm+c)*2u], s1 = Spp[((size_t)h*C_arm+c)*2u+1];
                                double ubv = (double)ubp[(size_t)h*C_arm+c], cmx = -1e300;
                                for (uint32_t t = s0; t < s1; ++t) {
                                    double dot = 0.0;
                                    for (uint32_t d = 0; d < DH; ++d) dot += (double)Qp[h*DH+d] * (double)bf16_to_f32(Ks_p[((size_t)h*N+t)*DH+d]);
                                    double s = (double)gk * dot + (double)Os_p[(size_t)h*N+t] + (double)Rs_p[(size_t)h*N+t];
                                    if (!std::isfinite(ubv) || s > ubv) viols++;
                                    cmx = std::max(cmx, s);
                                }
                                if (c == pivp[h]) piv_mx = cmx;
                                glb_mx = std::max(glb_mx, cmx);
                            }
                            if ((double)ancp[h] > std::max((double)sink_arm, piv_mx) || (double)ancp[h] > std::max((double)sink_arm, glb_mx)) viols++;

                            double m = (double)sink_arm, l = 1.0, acc[128];
                            for (uint32_t d = 0; d < DH; ++d) acc[d] = (double)Yrp[h*DH+d];
                            for (uint32_t bi = 0; bi < hcp[h]; ++bi) {
                                uint32_t c = hbp[(size_t)h*C_arm+bi];
                                uint32_t s0 = Spp[((size_t)h*C_arm+c)*2u], s1 = Spp[((size_t)h*C_arm+c)*2u+1];
                                kept_e_tot += (s1 - s0);
                                for (uint32_t t = s0; t < s1; ++t) {
                                    double dot = 0.0;
                                    for (uint32_t d = 0; d < DH; ++d) dot += (double)Qp[h*DH+d] * (double)bf16_to_f32(Ks_p[((size_t)h*N+t)*DH+d]);
                                    double s = (double)gk * dot + (double)Os_p[(size_t)h*N+t] + (double)Rs_p[(size_t)h*N+t];
                                    double mn = std::max(m, s), al = std::exp(m - mn), wt = std::exp(s - mn);
                                    l = l * al + wt; m = mn;
                                    for (uint32_t d = 0; d < DH; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(Vs_p[((size_t)h*N+t)*DH+d]) * wt;
                                }
                            }
                            for (uint32_t d = 0; d < DH; ++d) {
                                double rv = (hcp[h] == 0u) ? (double)Yrp[h*DH+d] : (acc[d] / l);
                                err_k = std::max(err_k, std::fabs((double)finp[h*DH+d] - rv));
                            }
                        }
                        double bnd_ftz = certify_output_bound_ftz(DH, N / C_arm, N, C_arm, maxSp, chkC, gk,
                                                                  q2m, q1m, k_max2 + m_max2, k_max_inf + m_max_inf, v_stored_inf);
                        if (viols > 0 || err_k > bnd_ftz) {
                            fprintf(stderr, "FATAL: crossover audit fail %s N=%u viols=%llu err=%.2e bnd=%.2e\n",
                                    arm_name, N, (unsigned long long)viols, err_k, bnd_ftz);
                            std::exit(3);
                        }

                        GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, enc_full);
                        double te = time_eager_single_cb_us(queue, enc_full);
                        double ts = time_single_stage_us(queue, enc_scr);
                        double tc = time_single_stage_us(queue, enc_cmp);
                        double tg = time_single_stage_us(queue, enc_gth);
                        double tr = time_single_stage_us(queue, enc_red);
                        double cl_prn = 100.0 * (1.0 - (double)kept_c_tot / (double)(H * C_arm));
                        double en_skp = 100.0 * (1.0 - (double)kept_e_tot / (double)(H * N));

                        printf("  [XOVER] N=%5u %-20s | %7.1fus (egr=%7.1f, %4.2fx d) skip=%5.1f%% [s=%.0f c=%.0f g=%.0f r=%.0f] | DCS=%5.1fMB GPU=%5.2fmJ SoC=%5.2fmJ P6=%d\n",
                               N, arm_name, bm.med_us, te, dense_us / bm.med_us, en_skp, ts, tc, tg, tr,
                               bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                        fcsv << N << ",4,128," << arm_name << ",272," << (H*C_arm) << "," << kept_c_tot << ","
                             << (H*N) << "," << kept_e_tot << "," << std::fixed << std::setprecision(2)
                             << cl_prn << "," << en_skp << "," << build_ms << ","
                             << bm.med_us << "," << bm.min_us << "," << bm.p95_us << "," << te << ","
                             << ts << "," << tc << "," << tg << "," << tr << "," << (ts+tc+tg+tr) << ","
                             << (dense_us / bm.med_us) << ","
                             << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                             << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                             << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                             << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                             << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << "," << bm.smc_fallback << ",0,"
                             << std::scientific << std::setprecision(4) << err_k << "," << bnd_ftz << "\n";
                        fcsv.flush();
                    };

                    run_sparse_arm("v6_keyid_bc32",      N / 32u, false, sink,   0.0f);
                    run_sparse_arm("v6_pca_bc16",        N / 16u, true,  sink,   0.0f);
                    run_sparse_arm("v6_highsparse_bc32", N / 32u, false, sink, (float)(-12.0 * kappa_n));
                    if (N == 16384u || N == 65536u) {
                        // Markov-null 100% archive bypass: strong recurrent sink absorbs all clusters -> 0 kept -> y_rec!
                        run_sparse_arm("v6_markov_null_bc32", N / 32u, false, (float)(40.0 * kappa_n), 0.0f);
                    }
                }
            }
            m1max_sense_destroy(sense);
            printf("[DONE] cdqi_v4_metal bench_crossover complete\n");
            return 0;
        }

        fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        return 1;
    }
}
