#ifndef SILISPHERE_V2_KERNELS_SM86_CU
#define SILISPHERE_V2_KERNELS_SM86_CU

#include "silisphere_v2_arena.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace silisphere_v2 {

__constant__ float c_wb_inv_6l[N_LAYERS][64];
__constant__ float c_dca_weights_6l[N_LAYERS][4];
__constant__ float c_layer_gamma_6l[N_LAYERS];
__constant__ uint32_t c_iris_meta[IRIS_META_WORDS];

__constant__ uint16_t c_sloane_neg_masks[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u,
    0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu,
    0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void mma_m16n8k32_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ uint32_t pack4_s8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xFFu)
         | ((static_cast<uint32_t>(b) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(c) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(d) & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t nib4_u16_to_packed_s8(uint32_t u) {
    const uint32_t p = (u & 0x000Fu)
                     | ((u & 0x00F0u) << 4)
                     | ((u & 0x0F00u) << 8)
                     | ((u & 0xF000u) << 12);
    return p | ((p & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ uint32_t blockh4_u16_to_packed_s8(uint32_t u) {
    const int32_t c0 = static_cast<int32_t>((u << 28)) >> 28;
    const int32_t c1 = static_cast<int32_t>((u << 24)) >> 28;
    const int32_t c2 = static_cast<int32_t>((u << 20)) >> 28;
    const int32_t c3 = static_cast<int32_t>((u << 16)) >> 28;
    const int32_t r0 = (c0 + c1) + (c2 + c3);
    const int32_t r1 = (c0 - c1) + (c2 - c3);
    const int32_t r2 = (c0 + c1) - (c2 + c3);
    const int32_t r3 = (c0 - c1) - (c2 - c3);
    return pack4_s8(r0, r1, r2, r3);
}

__device__ __forceinline__ float warp_sum_32(float v) {
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

__device__ __forceinline__ float warp_max_abs_32(float v) {
    float a = fabsf(v);
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, m));
    }
    return a;
}

__device__ __forceinline__ float4 cayley_su2(float3 w) {
    const float w2 = fmaf(w.x, w.x, fmaf(w.y, w.y, w.z * w.z));
    const float inv = 1.0f / (1.0f + w2);
    return make_float4((1.0f - w2) * inv, (2.0f * w.x) * inv, (2.0f * w.y) * inv, (2.0f * w.z) * inv);
}

__device__ __forceinline__ float4 quat_conj(float4 q) {
    return make_float4(q.x, -q.y, -q.z, -q.w);
}

__device__ __forceinline__ float4 quat_mul(float4 a, float4 b) {
    return make_float4(
        fmaf(a.x, b.x, -fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))),
        fmaf(a.x, b.y,  fmaf(a.y, b.x, fmaf(a.z, b.w, -a.w * b.z))),
        fmaf(a.x, b.z,  fmaf(-a.y, b.w, fmaf(a.z, b.x, a.w * b.y))),
        fmaf(a.x, b.w,  fmaf(a.y, b.z, fmaf(-a.z, b.y, a.w * b.x)))
    );
}

__device__ __forceinline__ float4 quat_unit_norm(float4 q) {
    const float n2 = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, q.w * q.w)));
    const float inv = rsqrtf(n2 + 1.0e-24f);
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

// 0-ULP deterministic reduction over 128 threads
__device__ __forceinline__ float tree_reduce_128_sm86(float val, float* smem) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (tid == 0) {
        const float s01 = smem[0] + smem[1];
        const float s23 = smem[2] + smem[3];
        smem[0] = s01 + s23;
    }
    __syncthreads();
    return smem[0];
}

// 0-ULP deterministic reduction over 512 threads
__device__ __forceinline__ float tree_reduce_512_sm86(float val, float* smem16) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem16[wid] = val;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float w = smem16[lane];
        w += __shfl_xor_sync(0x0000FFFFu, w, 1);
        w += __shfl_xor_sync(0x0000FFFFu, w, 2);
        w += __shfl_xor_sync(0x0000FFFFu, w, 4);
        w += __shfl_xor_sync(0x0000FFFFu, w, 8);
        if (lane == 0) smem16[0] = w;
    }
    __syncthreads();
    return smem16[0];
}

__device__ __forceinline__ int secded72_check32_heal_dev(uint32_t& w0, uint32_t& w1, uint32_t ecc8, uint32_t& out_syn) {
    const uint32_t p_in = ecc8 & 0x7Fu;
    uint32_t syn7 = 0u;
    syn7 |= ((__popc((w0 & 0x56AAAD5Bu) ^ (w1 & 0xAB555555u)) ^ ((p_in >> 0) & 1u)) & 1u) << 0;
    syn7 |= ((__popc((w0 & 0x9B33366Du) ^ (w1 & 0xCD999999u)) ^ ((p_in >> 1) & 1u)) & 1u) << 1;
    syn7 |= ((__popc((w0 & 0xE3C3C78Eu) ^ (w1 & 0xF1E1E1E1u)) ^ ((p_in >> 2) & 1u)) & 1u) << 2;
    syn7 |= ((__popc((w0 & 0x03FC07F0u) ^ (w1 & 0x01FE01FEu)) ^ ((p_in >> 3) & 1u)) & 1u) << 3;
    syn7 |= ((__popc((w0 & 0x03FFF800u) ^ (w1 & 0x01FFFE00u)) ^ ((p_in >> 4) & 1u)) & 1u) << 4;
    syn7 |= ((__popc((w0 & 0xFC000000u) ^ (w1 & 0x01FFFFFFu)) ^ ((p_in >> 5) & 1u)) & 1u) << 5;
    syn7 |= ((__popc(w1 & 0xFE000000u) ^ ((p_in >> 6) & 1u)) & 1u) << 6;
    const uint32_t p_all = (__popc(w0 ^ w1) ^ __popc(ecc8 & 0xFFu)) & 1u;
    out_syn = syn7 | (p_all << 7);
    if (syn7 == 0u && p_all == 0u) return 0;
    if (p_all == 1u) {
        if (syn7 > 71u) return 2;
        if (syn7 != 0u && (syn7 & (syn7 - 1u)) != 0u) {
            uint32_t data_idx = syn7 - 1u;
            if (syn7 > 64u) data_idx -= 7u;
            else if (syn7 > 32u) data_idx -= 6u;
            else if (syn7 > 16u) data_idx -= 5u;
            else if (syn7 > 8u) data_idx -= 4u;
            else if (syn7 > 4u) data_idx -= 3u;
            else if (syn7 > 2u) data_idx -= 2u;
            if (data_idx < 32u) w0 ^= (1u << data_idx);
            else if (data_idx < 64u) w1 ^= (1u << (data_idx - 32u));
        }
        return 1;
    }
    return 2;
}

__device__ __forceinline__ void record_u4_secded72(uint4& w128, uint32_t ecc16, HoloSphereRazorCanary64* can, bool count_sec = true) {
    uint32_t syn0 = 0u, syn1 = 0u;
    const int s0 = secded72_check32_heal_dev(w128.x, w128.y, ecc16 & 0xFFu, syn0);
    const int s1 = secded72_check32_heal_dev(w128.z, w128.w, (ecc16 >> 8) & 0xFFu, syn1);
    const int sec = ((s0 == 1) ? 1 : 0) + ((s1 == 1) ? 1 : 0);
    const int ded = ((s0 == 2) ? 1 : 0) + ((s1 == 2) ? 1 : 0);
    if (ded > 0) w128 = make_uint4(0u, 0u, 0u, 0u);
    if (can != nullptr) {
        if (count_sec && sec > 0) atomicAdd(&can->sec_cnt, static_cast<uint32_t>(sec));
        if (ded > 0) {
            atomicAdd(&can->ded_cnt, static_cast<uint32_t>(ded));
            atomicExch(&can->poisoned, 1u);
            can->last_syndrome_u32 = (s0 == 2) ? syn0 : syn1;
        }
    }
}

// Exact 16-nibble DP4A dot product for B=1 (had_mode=0 Block-H4 OR had_mode=1 direct nibbles)
__device__ __forceinline__ int32_t dot16_u32pair_dp4a_r14(
    uint32_t w0, uint32_t w1,
    const int32_t* xhi, const int32_t* xlo,
    int had_mode
) {
    int32_t ahi = 0, alo = 0;
    if (had_mode == 0) {
        const int32_t w0e = static_cast<int32_t>((w0 & 0x0F0F0F0Fu) | ((w0 & 0x08080808u) * 0x1Eu));
        const uint32_t u0o = w0 >> 4;
        const int32_t w0o = static_cast<int32_t>((u0o & 0x0F0F0F0Fu) | ((u0o & 0x08080808u) * 0x1Eu));
        const int32_t w1e = static_cast<int32_t>((w1 & 0x0F0F0F0Fu) | ((w1 & 0x08080808u) * 0x1Eu));
        const uint32_t u1o = w1 >> 4;
        const int32_t w1o = static_cast<int32_t>((u1o & 0x0F0F0F0Fu) | ((u1o & 0x08080808u) * 0x1Eu));
        ahi = dp4a_s32(w0e, xhi[0], 0);
        ahi = dp4a_s32(w0o, xhi[1], ahi);
        ahi = dp4a_s32(w1e, xhi[2], ahi);
        ahi = dp4a_s32(w1o, xhi[3], ahi);
        alo = dp4a_s32(w0e, xlo[0], 0);
        alo = dp4a_s32(w0o, xlo[1], alo);
        alo = dp4a_s32(w1e, xlo[2], alo);
        alo = dp4a_s32(w1o, xlo[3], alo);
    } else {
        const int32_t w00 = static_cast<int32_t>(nib4_u16_to_packed_s8(w0 & 0xFFFFu));
        const int32_t w01 = static_cast<int32_t>(nib4_u16_to_packed_s8(w0 >> 16));
        const int32_t w10 = static_cast<int32_t>(nib4_u16_to_packed_s8(w1 & 0xFFFFu));
        const int32_t w11 = static_cast<int32_t>(nib4_u16_to_packed_s8(w1 >> 16));
        ahi = dp4a_s32(w00, xhi[0], 0);
        ahi = dp4a_s32(w01, xhi[1], ahi);
        ahi = dp4a_s32(w10, xhi[2], ahi);
        ahi = dp4a_s32(w11, xhi[3], ahi);
        alo = dp4a_s32(w00, xlo[0], 0);
        alo = dp4a_s32(w01, xlo[1], alo);
        alo = dp4a_s32(w10, xlo[2], alo);
        alo = dp4a_s32(w11, xlo[3], alo);
    }
    return (ahi << 7) + alo;
}

// Compute rotated activation x_rot for a 32-element group (lane 0..31) in registers
__device__ __forceinline__ float rotate_32_group_elem(
    const float* smem_xf,
    int g,
    int lane,
    int had_mode,
    uint32_t d16_mask
) {
    const int idx = g * 32 + lane;
    if (had_mode == 0) {
        const int b4 = idx & ~3;
        const int r4 = idx & 3;
        const float x0 = smem_xf[b4 + 0];
        const float x1 = smem_xf[b4 + 1];
        const float x2 = smem_xf[b4 + 2];
        const float x3 = smem_xf[b4 + 3];
        const float s1 = (r4 & 1) ? -1.0f : 1.0f;
        const float s2 = (r4 & 2) ? -1.0f : 1.0f;
        return 0.5f * ((x0 + s1 * x1) + s2 * (x2 + s1 * x3));
    }
    // had_mode == 1: Q * x = 0.25 * H_{16,3} * D_16 * (0.25 * H_16 * x)
    const int l16 = lane & 15;
    float v = smem_xf[idx];
    #pragma unroll
    for (int m = 1; m <= 8; m <<= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        v = (l16 & m) ? (o - v) : (v + o);
    }
    v *= 0.25f;
    if ((d16_mask >> l16) & 1u) v = -v;
    const uint16_t mask = c_sloane_neg_masks[l16];
    const int half_base = lane & 16;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const float dv = __shfl_sync(0xFFFFFFFFu, v, half_base | c);
        acc += ((mask >> c) & 1u) ? -dv : dv;
    }
    return 0.25f * acc;
}

// Shared helper for B=1: rotate + 14-bit split radix-128 quantize x_in[0..in_dim-1]
// For had_mode==0 packs interleaved (even/odd) for Block-H4 dp4a; for had_mode==1 packs linear k=0..31!
__device__ __forceinline__ void cta128_prequant_hrot_r14_smem(
    const float* __restrict__ x_in,
    float* smem_xf,
    int8_t (*smem_qt_hi)[32],
    int8_t (*smem_qt_lo)[32],
    int32_t* smem_x_hi,
    int32_t* smem_x_lo,
    float* smem_x_sc,
    int in_dim,
    int had_mode,
    uint32_t d16_mask
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_f4 = in_dim >> 2;
    const float4* xf4 = reinterpret_cast<const float4*>(x_in);
    float4* sf4 = reinterpret_cast<float4*>(smem_xf);
    for (int i = tid; i < n_f4; i += 128) {
        sf4[i] = __ldg(&xf4[i]);
    }
    __syncthreads();

    const int n_grp32 = in_dim >> 5;
    const int n_iters = (n_grp32 + 3) >> 2;
    for (int it = 0; it < n_iters; ++it) {
        const int g = it * 4 + wid;
        if (g < n_grp32) {
            const float rot = rotate_32_group_elem(smem_xf, g, lane, had_mode, d16_mask);
            const float amax = warp_max_abs_32(rot);
            const float sc = (amax > 1.0e-12f) ? (amax * (1.0f / 16256.0f)) : 1.0e-12f;
            const int32_t q = __float2int_rn(fminf(16256.0f, fmaxf(-16256.0f, rot / sc)));
            const int32_t q_hi = (q >= 0) ? ((q + 64) >> 7) : -((-q + 64) >> 7);
            const int32_t q_lo = q - (q_hi * 128);
            smem_qt_hi[wid][lane] = static_cast<int8_t>(q_hi);
            smem_qt_lo[wid][lane] = static_cast<int8_t>(q_lo);
            __syncwarp();
            if (lane < 8) {
                if (had_mode == 0) {
                    const int p = (lane >> 1) << 3;
                    const int off = lane & 1;
                    smem_x_hi[g * 8 + lane] = static_cast<int32_t>(pack4_s8(
                        smem_qt_hi[wid][p + off + 0],
                        smem_qt_hi[wid][p + off + 2],
                        smem_qt_hi[wid][p + off + 4],
                        smem_qt_hi[wid][p + off + 6]
                    ));
                    smem_x_lo[g * 8 + lane] = static_cast<int32_t>(pack4_s8(
                        smem_qt_lo[wid][p + off + 0],
                        smem_qt_lo[wid][p + off + 2],
                        smem_qt_lo[wid][p + off + 4],
                        smem_qt_lo[wid][p + off + 6]
                    ));
                } else {
                    const int k0 = lane * 4;
                    smem_x_hi[g * 8 + lane] = static_cast<int32_t>(pack4_s8(
                        smem_qt_hi[wid][k0 + 0],
                        smem_qt_hi[wid][k0 + 1],
                        smem_qt_hi[wid][k0 + 2],
                        smem_qt_hi[wid][k0 + 3]
                    ));
                    smem_x_lo[g * 8 + lane] = static_cast<int32_t>(pack4_s8(
                        smem_qt_lo[wid][k0 + 0],
                        smem_qt_lo[wid][k0 + 1],
                        smem_qt_lo[wid][k0 + 2],
                        smem_qt_lo[wid][k0 + 3]
                    ));
                }
                if (lane == 0) smem_x_sc[g] = sc;
            }
            __syncwarp();
        }
    }
    __syncthreads();
}

// 1. Standalone 0-ULP tree_reduce probe kernel
__global__ __launch_bounds__(128, 11)
void tree_reduce_probe_sm86(const float* __restrict__ in128, float* __restrict__ out1) {
    __shared__ float smem[4];
    const float v = in128[threadIdx.x];
    const float s = tree_reduce_128_sm86(v, smem);
    if (threadIdx.x == 0) out1[0] = s;
}

// 2. Table-free H_2 x (H_256 x bent4) Byte Injection + CausalDepthwiseByteConv(k=4) + On-Device IRIS
__global__ __launch_bounds__(512, 3)
void inject_byteconv4_sm86(
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_ring,
    int32_t* __restrict__ step_pos_io,
    float* __restrict__ x_out,
    HoloSphereRazorCanary64* can,
    const uint32_t* __restrict__ m_b1_u32,
    const uint32_t* __restrict__ m_b2_u32,
    const uint32_t* __restrict__ m_b3_u32,
    const uint32_t* __restrict__ bias_u32,
    const IrisSegDesc* __restrict__ iris_segs,
    int n_iris_segs,
    uint32_t expected_iris_digest,
    int B,
    int advance_pos,
    int full_iris_mode
) {
    __shared__ float smem_red[16];
    __shared__ uint32_t smem_iris_sum[16];
    __shared__ uint32_t smem_iris_xor[16];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (b >= B || tid >= D_MODEL) return;

    const int32_t tok = tok_ids[b];
    const int pos = step_pos_io[b];
    const bool pos_oob = !validate_step_pos(pos, T_CAP_DEFAULT);
    const bool tok_oob = (tok < 0 || tok >= INPUT_VOCAB);
    const bool bos_bad = (pos == 0 && tok != BOS_TOKEN_ID);
    if (tid == 0 && can != nullptr && (pos_oob || tok_oob || bos_bad)) {
        atomicOr(&can->poisoned, 1u);
        can->last_syndrome_u32 = bos_bad ? 0xBAD00001u : 0xBAD00002u;
    }

    if (b == 0 && can != nullptr) {
        uint32_t lsum = 0u, lxor = 0u;
        if (tid < IRIS_META_WORDS) {
            iris_accum_word(static_cast<uint32_t>(tid), c_iris_meta[tid], lsum, lxor);
        }
        const uint32_t* cw_u32 = reinterpret_cast<const uint32_t*>(conv_w);
        for (int i = tid; i < D_MODEL * CONV_K; i += 512) {
            iris_accum_word(25u + static_cast<uint32_t>(i), __ldg(&cw_u32[i]), lsum, lxor);
        }
        if (m_b1_u32 != nullptr) {
            for (int i = tid; i < 4096; i += 512) {
                iris_accum_word(2073u + static_cast<uint32_t>(i), __ldg(&m_b1_u32[i]), lsum, lxor);
            }
        }
        if (m_b2_u32 != nullptr) {
            for (int i = tid; i < 2048; i += 512) {
                iris_accum_word(6169u + static_cast<uint32_t>(i), __ldg(&m_b2_u32[i]), lsum, lxor);
            }
        }
        if (m_b3_u32 != nullptr) {
            for (int i = tid; i < 2048; i += 512) {
                iris_accum_word(8217u + static_cast<uint32_t>(i), __ldg(&m_b3_u32[i]), lsum, lxor);
            }
        }
        if (bias_u32 != nullptr && tid < 128) {
            iris_accum_word(10265u + static_cast<uint32_t>(tid), __ldg(&bias_u32[tid]), lsum, lxor);
        }
        if (tid < N_LAYERS * 4) {
            const uint32_t w_dca = *reinterpret_cast<const uint32_t*>(&c_dca_weights_6l[tid >> 2][tid & 3]);
            iris_accum_word(10393u + static_cast<uint32_t>(tid), w_dca, lsum, lxor);
        }
        if (tid < N_LAYERS) {
            const uint32_t w_gam = *reinterpret_cast<const uint32_t*>(&c_layer_gamma_6l[tid]);
            iris_accum_word(10417u + static_cast<uint32_t>(tid), w_gam, lsum, lxor);
        }
        if (full_iris_mode != 0 && iris_segs != nullptr) {
            for (int s = 0; s < n_iris_segs; ++s) {
                const IrisSegDesc seg = iris_segs[s];
                for (uint32_t i = static_cast<uint32_t>(tid); i < seg.n_words; i += 512u) {
                    iris_accum_word(seg.base_offset + i, __ldg(&seg.ptr[i]), lsum, lxor);
                }
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            lxor ^= __shfl_xor_sync(0xFFFFFFFFu, lxor, m);
        }
        if (lane == 0) {
            smem_iris_sum[wid] = lsum;
            smem_iris_xor[wid] = lxor;
        }
        __syncthreads();
        if (wid == 0) {
            uint32_t ws = (lane < 16) ? smem_iris_sum[lane] : 0u;
            uint32_t wx = (lane < 16) ? smem_iris_xor[lane] : 0u;
            #pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
                ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
                wx ^= __shfl_xor_sync(0xFFFFFFFFu, wx, m);
            }
            if (lane == 0) {
                const uint32_t rt_dig = iris_finalize_fmix32(ws, wx);
                atomicExch(&can->iris_runtime_digest_u32, rt_dig);
                can->iris_state = (static_cast<uint64_t>(wx) << 32) | static_cast<uint64_t>(ws);
                if (rt_dig != expected_iris_digest) {
                    atomicAdd(&can->iris_mismatch_count_u32, 1u);
                    atomicOr(&can->poisoned, 1u);
                }
                can->step_ctr += 1u;
            }
        }
    }

    const int safe_tok = tok_oob ? 0 : tok;
    const int safe_pos = pos_oob ? 0 : pos;
    const int d_lo = tid & 255;
    const int l32 = d_lo & 31;
    const int db = d_lo ^ ((l32 & 7) << 5);
    const int b4 = __popc((l32 & 3) & ((l32 >> 2) & 3)) & 1;
    const int par_lo = (__popc((safe_tok & 0xFF) & db) ^ b4) & 1;
    const int par = (tid < 256) ? par_lo : (par_lo ^ (1 - ((safe_tok >> 8) & 1)));
    const float emb = (par ? -1.0f : 1.0f) * 0.17677669529663688f;

    float* ring_b = conv_ring + int64_t(b) * (CONV_K * D_MODEL);
    ring_b[(safe_pos & 3) * D_MODEL + tid] = emb;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < CONV_K; ++k) {
        const int age = 3 - k;
        if (safe_pos >= age) {
            acc = fmaf(__ldg(&conv_w[tid * CONV_K + k]), ring_b[((safe_pos - age) & 3) * D_MODEL + tid], acc);
        }
    }
    const float n2 = tree_reduce_512_sm86(acc * acc, smem_red);
    x_out[int64_t(b) * D_MODEL + tid] = acc * rsqrtf(n2 + 1.0e-12f);

    if (tid == 0 && advance_pos != 0) {
        step_pos_io[b] = safe_pos + 1;
    }
}

// 2b. 2-DCA k=2 Cross-Layer Residual Router (single CTA per batch token, <= 24 regs)
__global__ __launch_bounds__(128, 11)
void dca_route_layer_sm86(
    const float* __restrict__ anchor_in,
    const float* __restrict__ mid_sum_in,
    const float* __restrict__ prev1_in,
    const float* __restrict__ prev2_in,
    float* __restrict__ x_layer_out,
    int layer_idx,
    int B
) {
    __shared__ float smem_red[4];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    const int64_t off = int64_t(b) * D_MODEL;
    const float w0 = c_dca_weights_6l[layer_idx][0];
    const float w1 = c_dca_weights_6l[layer_idx][1];
    const float w2 = c_dca_weights_6l[layer_idx][2];
    const float w3 = c_dca_weights_6l[layer_idx][3];

    const float4 a = reinterpret_cast<const float4*>(anchor_in + off)[tid];
    const float4 m = reinterpret_cast<const float4*>(mid_sum_in + off)[tid];
    const float4 p1 = reinterpret_cast<const float4*>(prev1_in + off)[tid];
    const float4 p2 = reinterpret_cast<const float4*>(prev2_in + off)[tid];

    float4 s = make_float4(
        fmaf(w0, a.x, fmaf(w1, m.x, fmaf(w2, p1.x, w3 * p2.x))),
        fmaf(w0, a.y, fmaf(w1, m.y, fmaf(w2, p1.y, w3 * p2.y))),
        fmaf(w0, a.z, fmaf(w1, m.z, fmaf(w2, p1.z, w3 * p2.z))),
        fmaf(w0, a.w, fmaf(w1, m.w, fmaf(w2, p1.w, w3 * p2.w)))
    );
    const float n2 = tree_reduce_128_sm86(
        fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, s.w * s.w))),
        smem_red
    );
    const float inv = rsqrtf(n2 + 1.0e-12f);
    reinterpret_cast<float4*>(x_layer_out + off)[tid] = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
}

// 2c. 2-DCA k=2 History Slot Updater (mid_sum += prev_2 normalized; prev_2 = prev_1; prev_1 = y_l)
__global__ __launch_bounds__(128, 11)
void dca_update_slots_sm86(
    float* __restrict__ mid_sum_io,
    float* __restrict__ prev1_io,
    float* __restrict__ prev2_io,
    const float* __restrict__ y_layer_in,
    int update_mid,
    int B
) {
    __shared__ float smem_red[4];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    const int64_t off = int64_t(b) * D_MODEL;
    const float4 p1 = reinterpret_cast<const float4*>(prev1_io + off)[tid];
    const float4 p2 = reinterpret_cast<const float4*>(prev2_io + off)[tid];
    const float4 yl = reinterpret_cast<const float4*>(y_layer_in + off)[tid];

    if (update_mid != 0) {
        const float4 ms = reinterpret_cast<const float4*>(mid_sum_io + off)[tid];
        const float4 nm = make_float4(ms.x + p2.x, ms.y + p2.y, ms.z + p2.z, ms.w + p2.w);
        const float n2 = tree_reduce_128_sm86(
            fmaf(nm.x, nm.x, fmaf(nm.y, nm.y, fmaf(nm.z, nm.z, nm.w * nm.w))),
            smem_red
        );
        const float inv = rsqrtf(n2 + 1.0e-12f);
        reinterpret_cast<float4*>(mid_sum_io + off)[tid] = make_float4(nm.x * inv, nm.y * inv, nm.z * inv, nm.w * inv);
    }
    reinterpret_cast<float4*>(prev2_io + off)[tid] = p1;
    reinterpret_cast<float4*>(prev1_io + off)[tid] = yl;
}

// 3a. B=1 Generic A_16 DP4A-r14 GEMV with 64-bit SECDED72
__global__ __launch_bounds__(128, 11)
void a16_gemv_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ w_u4,
    const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_out,
    HoloSphereRazorCanary64* can,
    int out_dim,
    int in_dim,
    int had_mode,
    uint32_t d16_mask
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode, d16_mask);

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 8 + hw;
    const bool act = (row < out_dim);
    const int n_grp = in_dim >> 5;
    const int n_iters = (n_grp + 15) >> 4;

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int g = it * 16 + hlane;
        const bool vg = act && (g < n_grp);
        uint4 wv = vg ? __ldg(&w_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sce = vg ? __ldg(&w_sc_ecc[int64_t(row) * n_grp + g]) : 0u;
        record_u4_secded72(wv, sce >> 16, can);
        if (vg) {
            const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
            const __half sc_h = *reinterpret_cast<const __half*>(&sc_u16);
            const float sc = __half2float(sc_h) * smem_x_sc[g];
            const int32_t idot = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0], had_mode)
                               + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4], had_mode);
            acc = fmaf(static_cast<float>(idot), sc, acc);
        }
    }
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act && hlane == 0) y_out[row] = acc;
}

// 3b. B=1 Fused QKC GEMV
__global__ __launch_bounds__(128, 11)
void a16_qkc_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_sce, float* __restrict__ q_out, int out_q,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_sce, float* __restrict__ k_out, int out_k,
    const uint4* __restrict__ wc_u4, const uint32_t* __restrict__ wc_sce, float* __restrict__ c_out, int out_c,
    HoloSphereRazorCanary64* can,
    int in_dim,
    int had_mode,
    uint32_t d16_mask
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode, d16_mask);

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int grow = blockIdx.x * 8 + hw;
    int lrow = grow;
    const uint4* wu = wq_u4;
    const uint32_t* ws = wq_sce;
    float* yout = q_out;
    int ldim = out_q;
    if (grow >= out_q + out_k) {
        lrow = grow - (out_q + out_k);
        wu = wc_u4; ws = wc_sce; yout = c_out; ldim = out_c;
    } else if (grow >= out_q) {
        lrow = grow - out_q;
        wu = wk_u4; ws = wk_sce; yout = k_out; ldim = out_k;
    }
    const bool act = (lrow >= 0 && lrow < ldim);
    const int n_grp = in_dim >> 5;
    float acc = 0.0f;
    if (act && hlane < n_grp) {
        uint4 wv = __ldg(&wu[int64_t(lrow) * n_grp + hlane]);
        const uint32_t sce = __ldg(&ws[int64_t(lrow) * n_grp + hlane]);
        record_u4_secded72(wv, sce >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
        const __half sc_h = *reinterpret_cast<const __half*>(&sc_u16);
        const float sc = __half2float(sc_h) * smem_x_sc[hlane];
        const int32_t idot = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_x_hi[hlane * 8 + 0], &smem_x_lo[hlane * 8 + 0], had_mode)
                           + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_x_hi[hlane * 8 + 4], &smem_x_lo[hlane * 8 + 4], had_mode);
        acc = fmaf(static_cast<float>(idot), sc, acc);
    } else {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        record_u4_secded72(z4, 0u, can);
    }
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act && hlane == 0) yout[lrow] = acc;
}

// 3c. B=1 Fused SwiGLU Gate+Up GEMV
__global__ __launch_bounds__(128, 11)
void a16_swiglu_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wg_u4, const uint32_t* __restrict__ wg_sce,
    const uint4* __restrict__ wu_u4, const uint32_t* __restrict__ wu_sce,
    float* __restrict__ act_out,
    HoloSphereRazorCanary64* can,
    int d_ff,
    int in_dim,
    int had_mode,
    uint32_t d16_mask
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode, d16_mask);

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 8 + hw;
    const bool act = (row < d_ff);
    const int n_grp = in_dim >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int it = 0; it < ((n_grp + 15) >> 4); ++it) {
        const int g = it * 16 + hlane;
        const bool vg = act && (g < n_grp);
        const float xs = vg ? smem_x_sc[g] : 0.0f;
        {
            uint4 wg = vg ? __ldg(&wg_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sg = vg ? __ldg(&wg_sce[int64_t(row) * n_grp + g]) : 0u;
            record_u4_secded72(wg, sg >> 16, can);
            if (vg) {
                const uint16_t g_u16 = static_cast<uint16_t>(sg & 0xFFFFu);
                const float fsg = __half2float(*reinterpret_cast<const __half*>(&g_u16)) * xs;
                const int32_t ig = dot16_u32pair_dp4a_r14(wg.x, wg.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0], had_mode)
                                 + dot16_u32pair_dp4a_r14(wg.z, wg.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4], had_mode);
                acc_g = fmaf(static_cast<float>(ig), fsg, acc_g);
            }
        }
        {
            uint4 wu = vg ? __ldg(&wu_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t su = vg ? __ldg(&wu_sce[int64_t(row) * n_grp + g]) : 0u;
            record_u4_secded72(wu, su >> 16, can);
            if (vg) {
                const uint16_t u_u16 = static_cast<uint16_t>(su & 0xFFFFu);
                const float fsu = __half2float(*reinterpret_cast<const __half*>(&u_u16)) * xs;
                const int32_t iu = dot16_u32pair_dp4a_r14(wu.x, wu.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0], had_mode)
                                 + dot16_u32pair_dp4a_r14(wu.z, wu.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4], had_mode);
                acc_u = fmaf(static_cast<float>(iu), fsu, acc_u);
            }
        }
    }
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) {
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, m);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, m);
    }
    if (act && hlane == 0) {
        const float silu_g = acc_g * (1.0f / (1.0f + expf(-acc_g)));
        act_out[row] = silu_g * acc_u;
    }
}

// 4a. Batched Pre-Quantize for IMMA.16832 (x_hi, x_lo stored col-major per group [n_grp, B, 8])
__global__ __launch_bounds__(128, 11)
void prequant_hrot_batch_imma_sm86(
    const float* __restrict__ x_in,
    int32_t* __restrict__ x_hi_out,  // [n_grp, B, 8]
    int32_t* __restrict__ x_lo_out,  // [n_grp, B, 8]
    float* __restrict__ x_sc_out,    // [n_grp, B]
    int B,
    int in_dim,
    int had_mode,
    uint32_t d16_mask
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (b >= B) return;

    const float4* xf4 = reinterpret_cast<const float4*>(x_in + int64_t(b) * in_dim);
    float4* sf4 = reinterpret_cast<float4*>(smem_xf);
    const int n_f4 = in_dim >> 2;
    for (int i = tid; i < n_f4; i += 128) sf4[i] = __ldg(&xf4[i]);
    __syncthreads();

    const int n_grp = in_dim >> 5;
    const int n_iters = (n_grp + 3) >> 2;
    for (int it = 0; it < n_iters; ++it) {
        const int g = it * 4 + wid;
        if (g < n_grp) {
            const float rot = rotate_32_group_elem(smem_xf, g, lane, had_mode, d16_mask);
            const float amax = warp_max_abs_32(rot);
            const float sc = (amax > 1.0e-12f) ? (amax * (1.0f / 16256.0f)) : 1.0e-12f;
            const int32_t q = __float2int_rn(fminf(16256.0f, fmaxf(-16256.0f, rot / sc)));
            const int32_t q_hi = (q >= 0) ? ((q + 64) >> 7) : -((-q + 64) >> 7);
            const int32_t q_lo = q - (q_hi * 128);
            smem_qt_hi[wid][lane] = static_cast<int8_t>(q_hi);
            smem_qt_lo[wid][lane] = static_cast<int8_t>(q_lo);
            __syncwarp();
            if (lane < 8) {
                const int out_idx = (g * B + b) * 8 + lane;
                if (had_mode == 0) {
                    const int p = (lane >> 1) << 3;
                    const int off = lane & 1;
                    x_hi_out[out_idx] = static_cast<int32_t>(pack4_s8(
                        smem_qt_hi[wid][p + off + 0], smem_qt_hi[wid][p + off + 2],
                        smem_qt_hi[wid][p + off + 4], smem_qt_hi[wid][p + off + 6]
                    ));
                    x_lo_out[out_idx] = static_cast<int32_t>(pack4_s8(
                        smem_qt_lo[wid][p + off + 0], smem_qt_lo[wid][p + off + 2],
                        smem_qt_lo[wid][p + off + 4], smem_qt_lo[wid][p + off + 6]
                    ));
                } else {
                    const int k0 = lane * 4;
                    x_hi_out[out_idx] = static_cast<int32_t>(pack4_s8(
                        smem_qt_hi[wid][k0 + 0], smem_qt_hi[wid][k0 + 1],
                        smem_qt_hi[wid][k0 + 2], smem_qt_hi[wid][k0 + 3]
                    ));
                    x_lo_out[out_idx] = static_cast<int32_t>(pack4_s8(
                        smem_qt_lo[wid][k0 + 0], smem_qt_lo[wid][k0 + 1],
                        smem_qt_lo[wid][k0 + 2], smem_qt_lo[wid][k0 + 3]
                    ));
                }
                if (lane == 0) x_sc_out[g * B + b] = sc;
            }
        }
    }
}

// 4b. Transposed IMMA.16832 Weight-in-A Batched GEMM (B <= 16, 16 rows/CTA, 4-way split-K, <= 40 regs!)
__global__ __launch_bounds__(128, 12)
void a16_gemm_b16_imma_secded72_sm86(
    const int32_t* __restrict__ x_hi_in,   // [n_grp, B, 8]
    const int32_t* __restrict__ x_lo_in,   // [n_grp, B, 8]
    const float* __restrict__ x_sc_in,     // [n_grp, B]
    const uint4* __restrict__ w_u4,        // [out_dim, n_grp]
    const uint32_t* __restrict__ w_sc_ecc, // [out_dim, n_grp]
    float* __restrict__ y_out,             // [B, out_dim]
    HoloSphereRazorCanary64* can,
    int B,
    int out_dim,
    int in_dim,
    int had_mode
) {
    __shared__ alignas(16) uint4 sh_w[4][16];
    __shared__ float sh_wsc[4][16];
    __shared__ int32_t sh_xhi[4][16][8];
    __shared__ int32_t sh_xlo[4][16][8];
    __shared__ float sh_xsc[4][16];
    __shared__ float sh_acc[4][16][16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int row_base = blockIdx.x * 16;
    const int n_grp = in_dim >> 5;

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    for (int g = wid; g < n_grp; g += 4) {
        const int x_tot = B * 8;
        for (int t = lane; t < x_tot; t += 32) {
            const int b = t >> 3;
            const int k8 = t & 7;
            const int idx = (g * B + b) * 8 + k8;
            sh_xhi[wid][b][k8] = __ldg(&x_hi_in[idx]);
            sh_xlo[wid][b][k8] = __ldg(&x_lo_in[idx]);
        }
        if (lane < B) {
            sh_xsc[wid][lane] = __ldg(&x_sc_in[g * B + lane]);
        }
        if (lane < 16) {
            const int row = row_base + lane;
            const bool vr = (row < out_dim);
            uint4 wv = vr ? __ldg(&w_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sce = vr ? __ldg(&w_sc_ecc[int64_t(row) * n_grp + g]) : 0u;
            record_u4_secded72(wv, sce >> 16, can, true);
            sh_w[wid][lane] = wv;
            const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
            sh_wsc[wid][lane] = vr ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        }
        __syncwarp();

        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&sh_w[wid][0]);
        const uint32_t r0l = w16[group_id * 8 + tid_in_grp];
        const uint32_t r1l = w16[(group_id + 8) * 8 + tid_in_grp];
        const uint32_t r0h = w16[group_id * 8 + 4 + tid_in_grp];
        const uint32_t r1h = w16[(group_id + 8) * 8 + 4 + tid_in_grp];
        const uint32_t a0 = (had_mode == 0) ? blockh4_u16_to_packed_s8(r0l) : nib4_u16_to_packed_s8(r0l);
        const uint32_t a1 = (had_mode == 0) ? blockh4_u16_to_packed_s8(r1l) : nib4_u16_to_packed_s8(r1l);
        const uint32_t a2 = (had_mode == 0) ? blockh4_u16_to_packed_s8(r0h) : nib4_u16_to_packed_s8(r0h);
        const uint32_t a3 = (had_mode == 0) ? blockh4_u16_to_packed_s8(r1h) : nib4_u16_to_packed_s8(r1h);

        const float wsc0 = sh_wsc[wid][group_id];
        const float wsc1 = sh_wsc[wid][group_id + 8];
        const int col0 = tid_in_grp * 2;
        const int col1 = col0 + 1;

        {
            const uint32_t b0_hi = (group_id < B) ? static_cast<uint32_t>(sh_xhi[wid][group_id][tid_in_grp]) : 0u;
            const uint32_t b1_hi = (group_id < B) ? static_cast<uint32_t>(sh_xhi[wid][group_id][4 + tid_in_grp]) : 0u;
            const uint32_t b0_lo = (group_id < B) ? static_cast<uint32_t>(sh_xlo[wid][group_id][tid_in_grp]) : 0u;
            const uint32_t b1_lo = (group_id < B) ? static_cast<uint32_t>(sh_xlo[wid][group_id][4 + tid_in_grp]) : 0u;
            int32_t dh0, dh1, dh2, dh3, dl0, dl1, dl2, dl3;
            mma_m16n8k32_s8_s32(dh0, dh1, dh2, dh3, a0, a1, a2, a3, b0_hi, b1_hi, 0, 0, 0, 0);
            mma_m16n8k32_s8_s32(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0_lo, b1_lo, 0, 0, 0, 0);
            if (col0 < B) {
                acc0_0 = fmaf(static_cast<float>((dh0 << 7) + dl0), wsc0 * sh_xsc[wid][col0], acc0_0);
                acc0_2 = fmaf(static_cast<float>((dh2 << 7) + dl2), wsc1 * sh_xsc[wid][col0], acc0_2);
            }
            if (col1 < B) {
                acc0_1 = fmaf(static_cast<float>((dh1 << 7) + dl1), wsc0 * sh_xsc[wid][col1], acc0_1);
                acc0_3 = fmaf(static_cast<float>((dh3 << 7) + dl3), wsc1 * sh_xsc[wid][col1], acc0_3);
            }
        }
        if (B > 8) {
            const int b_hi = group_id + 8;
            const uint32_t b0_hi = (b_hi < B) ? static_cast<uint32_t>(sh_xhi[wid][b_hi][tid_in_grp]) : 0u;
            const uint32_t b1_hi = (b_hi < B) ? static_cast<uint32_t>(sh_xhi[wid][b_hi][4 + tid_in_grp]) : 0u;
            const uint32_t b0_lo = (b_hi < B) ? static_cast<uint32_t>(sh_xlo[wid][b_hi][tid_in_grp]) : 0u;
            const uint32_t b1_lo = (b_hi < B) ? static_cast<uint32_t>(sh_xlo[wid][b_hi][4 + tid_in_grp]) : 0u;
            int32_t dh0, dh1, dh2, dh3, dl0, dl1, dl2, dl3;
            mma_m16n8k32_s8_s32(dh0, dh1, dh2, dh3, a0, a1, a2, a3, b0_hi, b1_hi, 0, 0, 0, 0);
            mma_m16n8k32_s8_s32(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0_lo, b1_lo, 0, 0, 0, 0);
            if (8 + col0 < B) {
                acc1_0 = fmaf(static_cast<float>((dh0 << 7) + dl0), wsc0 * sh_xsc[wid][8 + col0], acc1_0);
                acc1_2 = fmaf(static_cast<float>((dh2 << 7) + dl2), wsc1 * sh_xsc[wid][8 + col0], acc1_2);
            }
            if (8 + col1 < B) {
                acc1_1 = fmaf(static_cast<float>((dh1 << 7) + dl1), wsc0 * sh_xsc[wid][8 + col1], acc1_1);
                acc1_3 = fmaf(static_cast<float>((dh3 << 7) + dl3), wsc1 * sh_xsc[wid][8 + col1], acc1_3);
            }
        }
        __syncwarp();
    }

    const int col0 = tid_in_grp * 2;
    const int col1 = col0 + 1;
    sh_acc[wid][group_id][col0] = acc0_0;
    sh_acc[wid][group_id][col1] = acc0_1;
    sh_acc[wid][group_id + 8][col0] = acc0_2;
    sh_acc[wid][group_id + 8][col1] = acc0_3;
    if (B > 8) {
        sh_acc[wid][group_id][8 + col0] = acc1_0;
        sh_acc[wid][group_id][8 + col1] = acc1_1;
        sh_acc[wid][group_id + 8][8 + col0] = acc1_2;
        sh_acc[wid][group_id + 8][8 + col1] = acc1_3;
    }
    __syncthreads();

    const int tot = 16 * B;
    for (int idx = tid; idx < tot; idx += 128) {
        const int b = idx >> 4;
        const int r_loc = idx & 15;
        const int r_gl = row_base + r_loc;
        if (r_gl < out_dim) {
            y_out[int64_t(b) * out_dim + r_gl] =
                (sh_acc[0][r_loc][b] + sh_acc[1][r_loc][b]) + (sh_acc[2][r_loc][b] + sh_acc[3][r_loc][b]);
        }
    }
}

// 4c. SwiGLU pointwise helper for B > 1
__global__ __launch_bounds__(128, 11)
void swiglu_act_batch_sm86(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    float* __restrict__ act_out,
    int total_elems
) {
    const int idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= total_elems) return;
    const float g = gate_in[idx];
    const float u = up_in[idx];
    act_out[idx] = (g * (1.0f / (1.0f + expf(-g)))) * u;
}

// 5. V_ring feature-space episodic key/value ring step + causal argmax
__global__ __launch_bounds__(512, 3)
void vring_step_sm86(
    const float* __restrict__ x_in,
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ ctrl_raw,
    float* __restrict__ k_ring_io,
    float* __restrict__ v_ring_io,
    float* __restrict__ y_mem_out,
    float* __restrict__ recall_gate_out,
    const int32_t* __restrict__ step_pos_ptr,
    int B
) {
    __shared__ float smem_q[D_MODEL];
    __shared__ float smem_v[D_MODEL];
    __shared__ float smem_wg[N_HEADS];
    __shared__ float smem_vg[N_HEADS];
    __shared__ int smem_win[N_HEADS];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int h = tid >> 5;
    const int lane = tid & 31;
    if (b >= B) return;

    const int pos_cur = step_pos_ptr[0] - 1;
    const int slot_cur = (pos_cur <= 0) ? 0 : ((1 + (pos_cur >> 5) < V_RING_SLOTS) ? (1 + (pos_cur >> 5)) : (V_RING_SLOTS - 1));

    const float xv = x_in[int64_t(b) * D_MODEL + tid];
    const float qv = q_raw[int64_t(b) * D_MODEL + tid];
    const float kv = k_raw[int64_t(b) * D_MODEL + tid];

    const float q_norm = qv * rsqrtf(warp_sum_32(qv * qv) + 1.0e-12f);
    const float k_norm = kv * rsqrtf(warp_sum_32(kv * kv) + 1.0e-12f);
    smem_q[tid] = q_norm;

    if (tid < N_HEADS * 3) {
        const int ch = tid / 3;
        const int cc = tid % 3;
        const float sig = 1.0f / (1.0f + expf(-ctrl_raw[int64_t(b) * 48 + tid]));
        if (cc == 0) smem_wg[ch] = sig;
        else if (cc == 1) smem_vg[ch] = sig;
        else recall_gate_out[int64_t(b) * N_HEADS + ch] = sig;
    }
    __syncthreads();

    const size_t ring_base = (static_cast<size_t>(b) * N_HEADS + h) * (V_RING_SLOTS * HEAD_DIM);
    k_ring_io[ring_base + slot_cur * HEAD_DIM + lane] = k_norm;

    const float v_prev = (pos_cur <= 0 || (pos_cur & 31) == 0)
        ? xv
        : v_ring_io[ring_base + slot_cur * HEAD_DIM + lane];
    const float gw = smem_wg[h] * smem_vg[h];
    const float v_mix = fmaf(1.0f - gw, v_prev, gw * xv);
    const float v_new = v_mix * rsqrtf(warp_sum_32(v_mix * v_mix) + 1.0e-12f);
    v_ring_io[ring_base + slot_cur * HEAD_DIM + lane] = v_new;
    __syncwarp();

    float best_sc = -1.0e30f;
    int best_m = 0;
    #pragma unroll
    for (int m = 0; m < V_RING_SLOTS; ++m) {
        const float km = k_ring_io[ring_base + m * HEAD_DIM + lane];
        const float sc = (m <= slot_cur) ? (warp_sum_32(smem_q[tid] * km) * 0.17677669529663688f) : -1.0e4f;
        if (sc > best_sc) {
            best_sc = sc;
            best_m = m;
        }
    }
    if (lane == 0) smem_win[h] = best_m;
    __syncwarp();

    const float vs = v_ring_io[ring_base + smem_win[h] * HEAD_DIM + lane];
    smem_v[tid] = vs * rsqrtf(warp_sum_32(vs * vs) + 1.0e-24f);
    y_mem_out[int64_t(b) * D_MODEL + tid] = smem_v[tid];
}

__global__ __launch_bounds__(512, 3)
void vring_mix_sm86(
    const float* __restrict__ x_in,
    const float* __restrict__ mem_proj,
    const float* __restrict__ recall_gate,
    const float* __restrict__ alpha_ring,
    float* __restrict__ h_gen_out,
    int B
) {
    __shared__ float smem_red[16];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int h = tid >> 5;
    if (b >= B) return;

    const int64_t boff = int64_t(b) * D_MODEL + tid;
    const float mf = mem_proj[boff] * recall_gate[int64_t(b) * N_HEADS + h];
    const float mf_n2 = tree_reduce_512_sm86(mf * mf, smem_red);
    const float mf_u = mf * rsqrtf(mf_n2 + 1.0e-12f);
    const float ga = fminf(0.95f, fabsf(__ldg(&alpha_ring[tid])));
    const float hg = fmaf(1.0f - ga, x_in[boff], ga * mf_u);
    const float hg_n2 = tree_reduce_512_sm86(hg * hg, smem_red);
    h_gen_out[boff] = hg * rsqrtf(hg_n2 + 1.0e-12f);
}

// 5b. Monarch-2 (512 -> 256) + T^2 -> S^3 Clifford Torus Lift for Right Rotor p_R
__global__ __launch_bounds__(256, 6)
void monarch2_clifford_rotor_sm86(
    const float* __restrict__ h_gen_in,    // [B, 512]
    const uint4* __restrict__ m2_b1_u4,    // [1024] uint4 = 16 KiB
    const uint4* __restrict__ m2_b2_u4,    // [512] uint4  = 8 KiB
    float4* __restrict__ pr_conj_out,      // [B, 128]
    int B
) {
    __shared__ alignas(16) unsigned char smem_w[16384];
    __shared__ float smem_x[512];
    __shared__ float smem_z2[256];
    __shared__ float smem_ang[256];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 1024; i += 256) {
        const uint4 v = __ldg(&m2_b1_u4[i]);
        std::memcpy(smem_w + i * 16, &v, 16);
    }
    __syncthreads();

    const int b = blockIdx.x;
    if (b >= B) return;
    {
        const float* xb = h_gen_in + int64_t(b) * D_MODEL;
        smem_x[tid] = xb[tid];
        smem_x[256 + tid] = xb[256 + tid];
        __syncthreads();

        for (int gi = 0; gi < 2; ++gi) {
            const int g = wid * 2 + gi;
            const int row = lane & 15;
            const int half_c = lane >> 4;
            const int c0 = half_c << 4;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h2_idx = ((g * 16 + row) * 16) + ((half_c << 3) + j);
                __half2 wh2;
                std::memcpy(&wh2, smem_w + h2_idx * 4, sizeof(__half2));
                const float2 w2 = __half22float2(wh2);
                const float x0 = smem_x[((c0 + (j << 1) + 0) << 4) + g];
                const float x1 = smem_x[((c0 + (j << 1) + 1) << 4) + g];
                acc = fmaf(w2.x, x0, fmaf(w2.y, x1, acc));
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            if (half_c == 0) smem_z2[(g << 4) + row] = acc;
        }
        __syncthreads();

        for (int gi = 0; gi < 2; ++gi) {
            const int g = wid * 2 + gi;
            const int row = lane & 15;
            const int half_c = lane >> 4;
            const int c0 = half_c << 3;
            float acc = 0.0f;
            const __half2* b2_h2 = reinterpret_cast<const __half2*>(m2_b2_u4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h2_idx = ((g * 16 + row) * 8) + ((half_c << 2) + j);
                const __half2 wh2 = __ldg(&b2_h2[h2_idx]);
                const float2 w2 = __half22float2(wh2);
                const float x0 = smem_z2[((c0 + (j << 1) + 0) << 4) + g];
                const float x1 = smem_z2[((c0 + (j << 1) + 1) << 4) + g];
                acc = fmaf(w2.x, x0, fmaf(w2.y, x1, acc));
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            if (half_c == 0) smem_ang[(g << 4) + row] = acc;
        }
        __syncthreads();

        if (tid < 128) {
            const float t1 = smem_ang[tid * 2 + 0];
            const float t2 = smem_ang[tid * 2 + 1];
            const float inv_s2 = 0.7071067811865475f;
            float s1, c1, s2, c2;
            __sincosf(t1, &s1, &c1);
            __sincosf(t2, &s2, &c2);
            pr_conj_out[int64_t(b) * N_SPINORS + tid] = make_float4(c1 * inv_s2, -s1 * inv_s2, -c2 * inv_s2, -s2 * inv_s2);
        }
        __syncthreads();
    }
}

// 6. Multi-CTA (16 heads x B) Two-Sided p_L * q * p_R + FP32 MesaNet-Capped 32x32 S_fast (<= 40 regs!)
__global__ __launch_bounds__(128, 11)
void cayley_sfast_step_v6_sm86(
    const float* __restrict__ h_gen_in,
    const float* __restrict__ w_raw_in,
    const float* __restrict__ omega_scale,
    const float4* __restrict__ pr_conj_in,  // [B, 128]
    const float* __restrict__ w_q_fast,
    float* __restrict__ s_fast_io,
    float4* __restrict__ u_state_io,
    float* __restrict__ y_cell_out,
    int layer_idx,
    float s_eta,
    int B
) {
    __shared__ float smem_xt[32];
    __shared__ float smem_xi[32];
    __shared__ float smem_z[32];
    __shared__ float smem_sp[32];
    __shared__ float smem_err[32];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= N_HEADS || b >= B) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (wid == 0) {
        const float xi = h_gen_in[int64_t(b) * D_MODEL + h * 32 + lane];
        smem_xi[lane] = xi;

        const int spin = lane >> 2;
        const int base = spin << 2;
        const int lm4 = lane & 3;
        const int gspin = h * 8 + spin;
        const float osc = omega_scale[gspin];
        const float* wr = w_raw_in + int64_t(b) * (N_SPINORS * 3) + gspin * 3;
        const float3 wf = make_float3(wr[0] * osc, wr[1] * osc, wr[2] * osc);
        const float wf2 = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, wf.z * wf.z));
        const float r_sc = 8.0f * rsqrtf(64.0f + wf2);
        const float4 dq = cayley_su2(make_float3(wf.x * r_sc, wf.y * r_sc, wf.z * r_sc));

        const int uoff = (b * N_HEADS + h) * 8 + spin;
        const float4 u_new = quat_unit_norm(quat_mul(dq, u_state_io[uoff]));
        if (lm4 == 0) u_state_io[uoff] = u_new;

        const float4 xq = make_float4(
            __shfl_sync(0xFFFFFFFFu, xi, base + 0),
            __shfl_sync(0xFFFFFFFFu, xi, base + 1),
            __shfl_sync(0xFFFFFFFFu, xi, base + 2),
            __shfl_sync(0xFFFFFFFFu, xi, base + 3)
        );
        const float4 prc = pr_conj_in[int64_t(b) * N_SPINORS + gspin];
        const float4 xt4 = quat_mul(quat_conj(u_new), quat_mul(xq, prc));
        const float x01 = (lm4 & 1) ? xt4.y : xt4.x;
        const float x23 = (lm4 & 1) ? xt4.w : xt4.z;
        smem_xt[lane] = (lm4 & 2) ? x23 : x01;
    }
    __syncthreads();

    float* s_hb = s_fast_io + (int64_t(b) * N_HEADS + h) * 1024;
    const float* wq_hb = w_q_fast + int64_t(h) * 1024;
    const float xt_lane = smem_xt[lane];

    float s_cache[8];
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = wid + (it << 2);
        const int idx = r * 32 + lane;
        const float s_val = s_hb[idx];
        s_cache[it] = s_val;
        const float w_val = __ldg(&wq_hb[idx]);
        const float sp_r = warp_sum_32(s_val * xt_lane);
        const float zs_r = warp_sum_32(w_val * xt_lane);
        if (lane == 0) {
            smem_sp[r] = sp_r;
            smem_z[r] = zs_r + sp_r;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float xi = smem_xi[lane];
        const float zt = smem_z[lane];
        const float proj = warp_sum_32(zt * xi);
        const float v = zt - proj * xi;
        const float v_inv = rsqrtf(warp_sum_32(v * v) + 1.0e-6f);
        const float c_st = 15.0f / 17.0f;
        const float s_st = 8.0f / 17.0f;
        const float yi = fmaf(c_st, xi, s_st * (v * v_inv));
        y_cell_out[int64_t(b) * D_MODEL + h * 32 + lane] = yi;
        smem_err[lane] = yi - smem_sp[lane];
    }
    __syncthreads();

    const float g_cap = mesanet_gamma_cap(s_eta);
    const float gamma_eff = fminf(c_layer_gamma_6l[layer_idx], g_cap);
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = wid + (it << 2);
        s_hb[r * 32 + lane] = fmaf(s_eta, smem_err[r] * xt_lane, gamma_eff * s_cache[it]);
    }
}

__device__ __forceinline__ float2 h2_u32_to_f2(uint32_t w) {
    __half2_raw hr;
    hr.x = static_cast<unsigned short>(w & 0xFFFFu);
    hr.y = static_cast<unsigned short>(w >> 16);
    return __half22float2(__half2(hr));
}

// 7. Single-Load L1-Cached Spherical Residual + Woodbury r=4 Epilogue (<= 40 regs, 0 spill!)
__global__ __launch_bounds__(128, 12)
void sphere_resid_wb_sm86(
    const float* __restrict__ base_in,
    const float* __restrict__ branch_in,
    const float* __restrict__ alpha_vec,
    const uint4* __restrict__ wb_a_h2u4,
    const uint4* __restrict__ wb_b_h2u4,
    float* __restrict__ out,
    float wb_alpha,
    int layer_idx,
    int wb_en,
    int B
) {
    __shared__ float smem_red[4];
    __shared__ float smem_p_w[4][8];
    __shared__ float smem_c[8];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    const float4* bp4 = reinterpret_cast<const float4*>(base_in + int64_t(b) * D_MODEL);
    const float4* br4 = reinterpret_cast<const float4*>(branch_in + int64_t(b) * D_MODEL);
    const float4* al4 = reinterpret_cast<const float4*>(alpha_vec);

    const float4 bv = bp4[tid];
    const float4 rv = br4[tid];
    const float4 av = __ldg(&al4[tid]);

    const float br_n2 = tree_reduce_128_sm86(
        fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, rv.w * rv.w))),
        smem_red
    );
    const float br_inv = rsqrtf(br_n2 + 1.0e-12f);
    float4 cur = make_float4(
        fmaf(fabsf(av.x), fmaf(rv.x, br_inv, -bv.x), bv.x),
        fmaf(fabsf(av.y), fmaf(rv.y, br_inv, -bv.y), bv.y),
        fmaf(fabsf(av.z), fmaf(rv.z, br_inv, -bv.z), bv.z),
        fmaf(fabsf(av.w), fmaf(rv.w, br_inv, -bv.w), bv.w)
    );

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float c_n2_w = warp_sum_32(fmaf(cur.x, cur.x, fmaf(cur.y, cur.y, fmaf(cur.z, cur.z, cur.w * cur.w))));
    if (lane == 0) smem_red[wid] = c_n2_w;

    const bool do_wb = (wb_en != 0 && wb_a_h2u4 != nullptr && wb_b_h2u4 != nullptr);
    if (do_wb) {
        const uint4 ua0 = __ldg(&wb_a_h2u4[tid * 2 + 0]);
        const uint4 ua1 = __ldg(&wb_a_h2u4[tid * 2 + 1]);
        const uint4 ub0 = __ldg(&wb_b_h2u4[tid * 2 + 0]);
        const uint4 ub1 = __ldg(&wb_b_h2u4[tid * 2 + 1]);
        auto col_proj = [&](const uint4& u0, const uint4& u1, float& r0, float& r1, float& r2, float& r3) {
            const float2 d0_01 = h2_u32_to_f2(u0.x); const float2 d0_23 = h2_u32_to_f2(u0.y);
            const float2 d1_01 = h2_u32_to_f2(u0.z); const float2 d1_23 = h2_u32_to_f2(u0.w);
            const float2 d2_01 = h2_u32_to_f2(u1.x); const float2 d2_23 = h2_u32_to_f2(u1.y);
            const float2 d3_01 = h2_u32_to_f2(u1.z); const float2 d3_23 = h2_u32_to_f2(u1.w);
            r0 = fmaf(d0_01.x, cur.x, fmaf(d1_01.x, cur.y, fmaf(d2_01.x, cur.z, d3_01.x * cur.w)));
            r1 = fmaf(d0_01.y, cur.x, fmaf(d1_01.y, cur.y, fmaf(d2_01.y, cur.z, d3_01.y * cur.w)));
            r2 = fmaf(d0_23.x, cur.x, fmaf(d1_23.x, cur.y, fmaf(d2_23.x, cur.z, d3_23.x * cur.w)));
            r3 = fmaf(d0_23.y, cur.x, fmaf(d1_23.y, cur.y, fmaf(d2_23.y, cur.z, d3_23.y * cur.w)));
        };
        float a0, a1, a2, a3, b0, b1, b2, b3;
        col_proj(ua0, ua1, a0, a1, a2, a3);
        col_proj(ub0, ub1, b0, b1, b2, b3);
        const float p0 = warp_sum_32(a0);
        const float p1 = warp_sum_32(a1);
        const float p2 = warp_sum_32(a2);
        const float p3 = warp_sum_32(a3);
        const float p4 = warp_sum_32(b0);
        const float p5 = warp_sum_32(b1);
        const float p6 = warp_sum_32(b2);
        const float p7 = warp_sum_32(b3);
        if (lane == 0) {
            smem_p_w[wid][0] = p0; smem_p_w[wid][1] = p1; smem_p_w[wid][2] = p2; smem_p_w[wid][3] = p3;
            smem_p_w[wid][4] = p4; smem_p_w[wid][5] = p5; smem_p_w[wid][6] = p6; smem_p_w[wid][7] = p7;
        }
    }
    __syncthreads();

    if (tid < 8) {
        const float c_n2 = (smem_red[0] + smem_red[1]) + (smem_red[2] + smem_red[3]);
        const float c_inv = rsqrtf(c_n2 + 1.0e-12f);
        if (tid == 0) smem_red[0] = c_inv;
        if (do_wb) {
            const float* inv_row = &c_wb_inv_6l[layer_idx][tid * 8];
            float acc_c = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float pk = (smem_p_w[0][k] + smem_p_w[1][k]) + (smem_p_w[2][k] + smem_p_w[3][k]);
                acc_c = fmaf(inv_row[k], pk, acc_c);
            }
            smem_c[tid] = wb_alpha * c_inv * acc_c;
        }
    }
    __syncthreads();

    const float c_inv = smem_red[0];
    cur = make_float4(cur.x * c_inv, cur.y * c_inv, cur.z * c_inv, cur.w * c_inv);

    if (do_wb) {
        auto row_dot = [&](uint32_t h_01, uint32_t h_23, float c0, float c1, float c2, float c3) -> float {
            const float2 f01 = h2_u32_to_f2(h_01);
            const float2 f23 = h2_u32_to_f2(h_23);
            return fmaf(f01.x, c0, fmaf(f01.y, c1, fmaf(f23.x, c2, f23.y * c3)));
        };
        const float c0 = smem_c[0], c1 = smem_c[1], c2 = smem_c[2], c3 = smem_c[3];
        const float c4 = smem_c[4], c5 = smem_c[5], c6 = smem_c[6], c7 = smem_c[7];
        const uint4 ub0 = __ldg(&wb_b_h2u4[tid * 2 + 0]);
        const uint4 ub1 = __ldg(&wb_b_h2u4[tid * 2 + 1]);
        const uint4 ua0 = __ldg(&wb_a_h2u4[tid * 2 + 0]);
        const uint4 ua1 = __ldg(&wb_a_h2u4[tid * 2 + 1]);
        cur.x += row_dot(ub0.x, ub0.y, c0, c1, c2, c3) - row_dot(ua0.x, ua0.y, c4, c5, c6, c7);
        cur.y += row_dot(ub0.z, ub0.w, c0, c1, c2, c3) - row_dot(ua0.z, ua0.w, c4, c5, c6, c7);
        cur.z += row_dot(ub1.x, ub1.y, c0, c1, c2, c3) - row_dot(ua1.x, ua1.y, c4, c5, c6, c7);
        cur.w += row_dot(ub1.z, ub1.w, c0, c1, c2, c3) - row_dot(ua1.z, ua1.w, c4, c5, c6, c7);
    }

    float4* out4 = reinterpret_cast<float4*>(out + int64_t(b) * D_MODEL);
    out4[tid] = cur;
}

// 8. Final-Block LoopCD-Hidden Extrapolator with Goodfire RMS Outlier Guard
__global__ __launch_bounds__(128, 11)
void loopcd_hidden_guard_sm86(
    const float* __restrict__ h_b,
    const float* __restrict__ h_r,
    float* __restrict__ h_out,
    float loopcd_w,
    float rms_thresh,
    int B
) {
    __shared__ float smem_red[4];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    const float4* hb4 = reinterpret_cast<const float4*>(h_b + int64_t(b) * D_MODEL);
    const float4* hr4 = reinterpret_cast<const float4*>(h_r + int64_t(b) * D_MODEL);
    float4* ho4 = reinterpret_cast<float4*>(h_out + int64_t(b) * D_MODEL);

    const float4 vb = hb4[tid];
    const float4 vr = hr4[tid];
    const float4 d = make_float4(vr.x - vb.x, vr.y - vb.y, vr.z - vb.z, vr.w - vb.w);
    const float d_n2 = tree_reduce_128_sm86(
        fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, d.w * d.w))),
        smem_red
    );
    const float cap = sqrtf(d_n2 / static_cast<float>(D_MODEL)) * rms_thresh;
    auto guard = [&](float r, float dv) -> float {
        return (cap > 1.0e-12f && fabsf(dv) > cap) ? r : fmaf(loopcd_w, dv, r);
    };
    float4 o = make_float4(guard(vr.x, d.x), guard(vr.y, d.y), guard(vr.z, d.z), guard(vr.w, d.w));
    const float o_n2 = tree_reduce_128_sm86(
        fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, o.w * o.w))),
        smem_red
    );
    const float o_inv = rsqrtf(o_n2 + 1.0e-12f);
    ho4[tid] = make_float4(o.x * o_inv, o.y * o_inv, o.z * o_inv, o.w * o_inv);
}

// 9. Monarch-3 (512 -> 256) CTA-SMEM Head + FWHT_256 x bent4 + byte_bias[256]
__device__ __forceinline__ void smem_put_f32(unsigned char* base, int idx, float val) {
    std::memcpy(base + idx * 4, &val, sizeof(float));
}
__device__ __forceinline__ float smem_get_f32(const unsigned char* base, int idx) {
    float val;
    std::memcpy(&val, base + idx * 4, sizeof(float));
    return val;
}

__device__ __forceinline__ float fwht256_dual_bank_sm86(float v, int wid, int lane, unsigned char* fbuf512_raw) {
    const int bank = wid >> 3;
    const int wb = wid & 7;
    unsigned char* fbuf = fbuf512_raw + bank * 1024;
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        v = (lane & m) ? (o - v) : (v + o);
    }
    smem_put_f32(fbuf, wb * 32 + lane, v);
    __syncthreads();
    {
        const float o = smem_get_f32(fbuf, (wb ^ 1) * 32 + lane);
        v = (wb & 1) ? (o - v) : (v + o);
    }
    __syncthreads();
    smem_put_f32(fbuf, wb * 32 + lane, v);
    __syncthreads();
    {
        const float o = smem_get_f32(fbuf, (wb ^ 2) * 32 + lane);
        v = (wb & 2) ? (o - v) : (v + o);
    }
    __syncthreads();
    smem_put_f32(fbuf, wb * 32 + lane, v);
    __syncthreads();
    {
        const float o = smem_get_f32(fbuf, (wb ^ 4) * 32 + lane);
        v = (wb & 4) ? (o - v) : (v + o);
    }
    return v * 0.0625f;
}

__device__ __forceinline__ float fwht256_bent4_8warp_sm86(const unsigned char* in_raw, int wid, int lane, unsigned char* fbuf_raw) {
    float v = 0.0f;
    if (wid < 8) {
        const int src_w = wid ^ (lane & 7);
        const float u_val = smem_get_f32(in_raw, (src_w << 5) | lane);
        const int b4 = __popc((lane & 3) & ((lane >> 2) & 3)) & 1;
        v = b4 ? -u_val : u_val;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, m);
            v = (lane & m) ? (o - v) : (v + o);
        }
        smem_put_f32(fbuf_raw, wid * 32 + lane, v);
    }
    __syncthreads();
    if (wid < 8) {
        const float o = smem_get_f32(fbuf_raw, (wid ^ 1) * 32 + lane);
        v = (wid & 1) ? (o - v) : (v + o);
        smem_put_f32(fbuf_raw, (8 + wid) * 32 + lane, v);
    }
    __syncthreads();
    if (wid < 8) {
        const float o = smem_get_f32(fbuf_raw, (8 + (wid ^ 2)) * 32 + lane);
        v = (wid & 2) ? (o - v) : (v + o);
        smem_put_f32(fbuf_raw, wid * 32 + lane, v);
    }
    __syncthreads();
    if (wid < 8) {
        const float o = smem_get_f32(fbuf_raw, (wid ^ 4) * 32 + lane);
        v = (wid & 4) ? (o - v) : (v + o);
        v *= 0.17677669529663688f;
    }
    return v;
}

__global__ __launch_bounds__(512, 3)
void monarch3_fwht_head_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ b1_u4,
    const uint4* __restrict__ b2_u4,
    const uint4* __restrict__ b3_u4,
    const __half* __restrict__ bias,
    const HoloSphereRazorCanary64* __restrict__ can,
    float* __restrict__ logits_out,
    int B
) {
    __shared__ alignas(16) unsigned char smem_w[16384];
    __shared__ alignas(16) unsigned char smem_z1[2048];
    __shared__ alignas(16) unsigned char smem_z2[1024];
    __shared__ alignas(16) unsigned char smem_z3[1024];
    __shared__ alignas(16) unsigned char smem_buf[2048];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B) return;

    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float xi = x_in[int64_t(b) * D_MODEL + tid];
    const uint4 v0 = __ldg(&b1_u4[tid]);
    const uint4 v1 = __ldg(&b1_u4[512 + tid]);
    std::memcpy(smem_w + tid * 16, &v0, 16);
    std::memcpy(smem_w + (512 + tid) * 16, &v1, 16);
    __syncthreads();

    const float z1 = fwht256_dual_bank_sm86(xi, wid, lane, smem_buf);
    smem_put_f32(smem_z1, tid, z1);
    __syncthreads();

    {
        const int g = wid;
        const int row = lane & 15;
        const int half_c = lane >> 4;
        const int c0 = half_c << 4;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h2_idx = ((g * 16 + row) * 16) + ((half_c << 3) + j);
            __half2 wh2;
            std::memcpy(&wh2, smem_w + h2_idx * 4, sizeof(__half2));
            const float2 w2 = __half22float2(wh2);
            const float x0 = smem_get_f32(smem_z1, ((c0 + (j << 1) + 0) << 4) + g);
            const float x1 = smem_get_f32(smem_z1, ((c0 + (j << 1) + 1) << 4) + g);
            acc = fmaf(w2.x, x0, fmaf(w2.y, x1, acc));
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (half_c == 0) smem_put_f32(smem_z2, (g << 4) + row, acc);
    }
    __syncthreads();

    {
        const uint4 w2v = __ldg(&b2_u4[tid]);
        const uint4 w3v = __ldg(&b3_u4[tid]);
        std::memcpy(smem_w + tid * 16, &w2v, 16);
        std::memcpy(smem_w + 8192 + tid * 16, &w3v, 16);
    }
    __syncthreads();

    {
        const int g = wid;
        const int row = lane & 15;
        const int half_c = lane >> 4;
        const int c0 = half_c << 3;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h2_idx = ((g * 16 + row) * 8) + ((half_c << 2) + j);
            __half2 wh2;
            std::memcpy(&wh2, smem_w + h2_idx * 4, sizeof(__half2));
            const float2 w2 = __half22float2(wh2);
            const float x0 = smem_get_f32(smem_z2, ((c0 + (j << 1) + 0) << 4) + g);
            const float x1 = smem_get_f32(smem_z2, ((c0 + (j << 1) + 1) << 4) + g);
            acc = fmaf(w2.x, x0, fmaf(w2.y, x1, acc));
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (half_c == 0) smem_put_f32(smem_z3, (g << 4) + row, acc);
    }
    __syncthreads();

    {
        const int g = wid;
        const int row = lane & 15;
        const int half_c = lane >> 4;
        const int c0 = half_c << 3;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h2_idx = ((g * 16 + row) * 8) + ((half_c << 2) + j);
            __half2 wh2;
            std::memcpy(&wh2, smem_w + 8192 + h2_idx * 4, sizeof(__half2));
            const float2 w2 = __half22float2(wh2);
            const float x0 = smem_get_f32(smem_z3, ((c0 + (j << 1) + 0) << 4) + g);
            const float x1 = smem_get_f32(smem_z3, ((c0 + (j << 1) + 1) << 4) + g);
            acc = fmaf(w2.x, x0, fmaf(w2.y, x1, acc));
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (half_c == 0) smem_put_f32(smem_z1, (g << 4) + row, acc);
    }
    __syncthreads();

    const float lg = fwht256_bent4_8warp_sm86(smem_z1, wid, lane, smem_buf);
    if (wid < 8) {
        const bool halted = (can != nullptr) && (can->ded_cnt > 0u || can->poisoned != 0u || can->iris_mismatch_count_u32 > 0u);
        logits_out[int64_t(b) * VOCAB_OUT + tid] = halted ? 0.0f : (lg + __half2float(__ldg(&bias[tid])));
    }
}

extern "C" int silisphere_v2_upload_constants(
    const float* h_wb_inv_6l,
    const float* h_dca_weights_6l,
    const float* h_layer_gamma_6l,
    const uint32_t* h_iris_meta
) {
    if (cudaMemcpyToSymbol(c_wb_inv_6l, h_wb_inv_6l, sizeof(float) * N_LAYERS * 64) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbol(c_dca_weights_6l, h_dca_weights_6l, sizeof(float) * N_LAYERS * 4) != cudaSuccess) return -2;
    if (cudaMemcpyToSymbol(c_layer_gamma_6l, h_layer_gamma_6l, sizeof(float) * N_LAYERS) != cudaSuccess) return -3;
    if (cudaMemcpyToSymbol(c_iris_meta, h_iris_meta, sizeof(uint32_t) * IRIS_META_WORDS) != cudaSuccess) return -4;
    return 0;
}

extern "C" int silisphere_v2_launch_monarch3_head(
    const float* d_x_in,
    const void* d_b1_u4,
    const void* d_b2_u4,
    const void* d_b3_u4,
    const void* d_bias_f16,
    float* d_logits_out,
    int B,
    cudaStream_t stream
) {
    monarch3_fwht_head_sm86<<<B, 512, 0, stream>>>(
        d_x_in,
        static_cast<const uint4*>(d_b1_u4),
        static_cast<const uint4*>(d_b2_u4),
        static_cast<const uint4*>(d_b3_u4),
        static_cast<const __half*>(d_bias_f16),
        nullptr,
        d_logits_out,
        B
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // namespace silisphere_v2

#endif  // SILISPHERE_V2_KERNELS_SM86_CU
