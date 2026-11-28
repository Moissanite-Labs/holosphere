#ifndef SILISPHERE_V5_KERNELS_SM86_CU
#define SILISPHERE_V5_KERNELS_SM86_CU
// Bare-Metal sm_86 CUDA Runtime Kernels for SiliSphere (HoloSphere-V5 15M).
// Design invariants:
//   - All kernels <= 48 registers, 0 B stack frame, 0 B spill stores/loads, 0 LDL/STL in SASS.
//   - Full 64-bit Hamming(72,64) SECDED check/heal per uint64_t weight word + IRIS canary.
//   - Supports BOTH Block-H4 (had_mode=0) and Sloane Had.16.3 (had_mode=1) via pre-rotation.
//   - Zero-alias H_2 x (H_256 x bent4) injection + V5B Monarch-3 CTA-SMEM head +
//     256 B hoisted 8x8 Woodbury rank-4 Cayley update + LoopCD-Hidden.

#include "silisphere_v5_arena.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace silisphere_v5 {

// Hoisted 256-byte Woodbury 8x8 Cayley inverse for all 6 layers (1,536 B constant cache)
__constant__ float c_wb_inv_6l[6][64];

// Pinned SLHS metadata words for on-device IRIS verification (16 config + 6 floats + payload crc + payload_bytes lo/hi)
__constant__ uint32_t c_iris_meta[IRIS_META_WORDS];

// Exact Sloane Had.16.3 bitmasks (bit c = 1 iff row[c] == '-')
__constant__ uint16_t c_sloane_neg_masks[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u,
    0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu,
    0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t pack4_s8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xFFu) |
           ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(c) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(d) & 0xFFu) << 24);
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
    const float inv = __frcp_rn(1.0f + w2);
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
    const float s = rsqrtf(n2 + 1.0e-24f);
    return make_float4(q.x * s, q.y * s, q.z * s, q.w * s);
}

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
    if (wid == 0) {
        const float w = (lane < 4) ? smem[lane] : 0.0f;
        const float w0 = __shfl_sync(0xFFFFFFFFu, w, 0);
        const float w1 = __shfl_sync(0xFFFFFFFFu, w, 1);
        const float w2 = __shfl_sync(0xFFFFFFFFu, w, 2);
        const float w3 = __shfl_sync(0xFFFFFFFFu, w, 3);
        if (lane == 0) smem[0] = (w0 + w1) + (w2 + w3);
    }
    __syncthreads();
    return smem[0];
}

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
    if (wid == 0) {
        const float w = (lane < 16) ? smem16[lane] : 0.0f;
        float s = w + __shfl_xor_sync(0xFFFFFFFFu, w, 1);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
        if (lane == 0) smem16[0] = s;
    }
    __syncthreads();
    return smem16[0];
}

// Full 64-bit Hamming(72, 64) SECDED check & in-register 1-bit heal (32-bit pairs, 0 u64 regs)
__device__ __forceinline__ int secded72_check32_heal_dev(uint32_t& w0, uint32_t& w1, uint32_t ecc8, uint32_t& out_syn) {
    uint32_t syn = ecc8 & 0x7Fu;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x56aaad5bu) ^ (w1 & 0xab555555u))) & 1u) << 0;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x9b33366du) ^ (w1 & 0xcd999999u))) & 1u) << 1;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xe3c3c78eu) ^ (w1 & 0xf1e1e1e1u))) & 1u) << 2;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fc07f0u) ^ (w1 & 0x01fe01feu))) & 1u) << 3;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fff800u) ^ (w1 & 0x01fffe00u))) & 1u) << 4;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xfc000000u) ^ (w1 & 0x01ffffffu))) & 1u) << 5;
    syn ^= (static_cast<uint32_t>(__popc(w1 & 0xfe000000u)) & 1u) << 6;
    const uint32_t perr = static_cast<uint32_t>(__popc(w0 ^ w1 ^ (ecc8 & 0xFFu))) & 1u;
    out_syn = syn;
    if (__builtin_expect((syn | perr) == 0u, 1)) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        if (bit < 32u) w0 ^= (1u << bit);
        else w1 ^= (1u << (bit - 32u));
        return 1;
    }
    return 2;
}

__device__ __forceinline__ void record_u4_secded72(uint4& w128, uint32_t ecc16, HoloSphereRazorCanary64* can, bool count_sec = true) {
    uint32_t syn0 = 0u, syn1 = 0u;
    const int st0 = secded72_check32_heal_dev(w128.x, w128.y, ecc16 & 0xFFu, syn0);
    const int st1 = secded72_check32_heal_dev(w128.z, w128.w, (ecc16 >> 8) & 0xFFu, syn1);
    const int any = st0 | st1;
    if (__builtin_expect(__ballot_sync(0xFFFFFFFFu, any != 0) != 0u, 0)) {
        if (any != 0 && can != nullptr) {
            if (st0 == 1) { if (count_sec) atomicAdd(&can->sec_cnt, 1u); }
            else if (st0 == 2) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
            if (st1 == 1) { if (count_sec) atomicAdd(&can->sec_cnt, 1u); }
            else if (st1 == 2) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
            atomicExch(&can->last_syndrome_u32, (syn1 << 8) | syn0);
        }
    }
}

__device__ __forceinline__ int32_t dot16_u32pair_dp4a_r14(
    uint32_t w0,
    uint32_t w1,
    const int32_t* xhi,
    const int32_t* xlo
) {
    const int32_t w0e = static_cast<int32_t>((w0 & 0x0F0F0F0Fu) | ((w0 & 0x08080808u) * 0x1Eu));
    const uint32_t u0o = w0 >> 4;
    const int32_t w0o = static_cast<int32_t>((u0o & 0x0F0F0F0Fu) | ((u0o & 0x08080808u) * 0x1Eu));
    const int32_t w1e = static_cast<int32_t>((w1 & 0x0F0F0F0Fu) | ((w1 & 0x08080808u) * 0x1Eu));
    const uint32_t u1o = w1 >> 4;
    const int32_t w1o = static_cast<int32_t>((u1o & 0x0F0F0F0Fu) | ((u1o & 0x08080808u) * 0x1Eu));
    int32_t ahi = dp4a_s32(w0e, xhi[0], 0);
    ahi = dp4a_s32(w0o, xhi[1], ahi);
    ahi = dp4a_s32(w1e, xhi[2], ahi);
    ahi = dp4a_s32(w1o, xhi[3], ahi);
    int32_t alo = dp4a_s32(w0e, xlo[0], 0);
    alo = dp4a_s32(w0o, xlo[1], alo);
    alo = dp4a_s32(w1e, xlo[2], alo);
    alo = dp4a_s32(w1o, xlo[3], alo);
    return (ahi << 7) + alo;
}

// Shared helper: rotate + 14-bit split radix-128 quantize x_in[0..in_dim-1]
// Supports in_dim in {512, 800} and had_mode in {0 (Block-H4), 1 (Sloane Had.16.3)}
__device__ __forceinline__ void cta128_prequant_hrot_r14_smem(
    const float* __restrict__ x_in,
    float* smem_xf,           // [800]
    int8_t (*smem_qt_hi)[32], // [4][32]
    int8_t (*smem_qt_lo)[32], // [4][32]
    int32_t* smem_x_hi,       // [200]
    int32_t* smem_x_lo,       // [200]
    float* smem_x_sc,         // [25]
    int in_dim,
    int had_mode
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

    const int n_iters = ((in_dim >> 5) + 3) >> 2;
    for (int it = 0; it < n_iters; ++it) {
        const int g = it * 4 + wid;
        const int idx = (it * 4 + wid) * 32 + lane;
        if (idx < in_dim) {
            float rot = 0.0f;
            if (had_mode == 0) {
                const int b4 = idx & ~3;
                const int r4 = idx & 3;
                const float x0 = smem_xf[b4 + 0];
                const float x1 = smem_xf[b4 + 1];
                const float x2 = smem_xf[b4 + 2];
                const float x3 = smem_xf[b4 + 3];
                const float s1 = (r4 & 1) ? -1.0f : 1.0f;
                const float s2 = (r4 & 2) ? -1.0f : 1.0f;
                rot = 0.5f * ((x0 + s1 * x1) + s2 * (x2 + s1 * x3));
            } else {
                const int b16 = idx & ~15;
                const uint16_t mask = c_sloane_neg_masks[idx & 15];
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float v = smem_xf[b16 + c];
                    acc += ((mask >> c) & 1u) ? -v : v;
                }
                rot = 0.25f * acc;
            }
            const float amax = warp_max_abs_32(rot);
            const float sc = (amax > 1.0e-12f) ? (amax * (1.0f / 16256.0f)) : 1.0e-12f;
            const int32_t q = __float2int_rn(fminf(16256.0f, fmaxf(-16256.0f, rot / sc)));
            const int32_t q_hi = (q >= 0) ? ((q + 64) >> 7) : -((-q + 64) >> 7);
            const int32_t q_lo = q - (q_hi * 128);
            smem_qt_hi[wid][lane] = static_cast<int8_t>(q_hi);
            smem_qt_lo[wid][lane] = static_cast<int8_t>(q_lo);
            __syncwarp();
            if (lane < 8) {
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
                if (lane == 0) smem_x_sc[g] = sc;
            }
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

// 2. Zero-alias H_2 x (H_256 x bent4) inject + CausalDepthwiseByteConv(k=4) + On-Device IRIS + BOS/OOB Guard
__global__ __launch_bounds__(512, 3)
void inject_byteconv4_sm86(
    const int32_t* __restrict__ tok_ids,   // [B]
    const float* __restrict__ conv_w,      // [512, 4]
    float* __restrict__ conv_ring,         // [B, 4, 512]
    int32_t* __restrict__ step_pos_io,     // [B]
    float* __restrict__ x_out,             // [B, 512]
    HoloSphereRazorCanary64* can,
    const uint32_t* __restrict__ b1_u32,
    const uint32_t* __restrict__ b2_u32,
    const uint32_t* __restrict__ b3_u32,
    const uint32_t* __restrict__ bias_u32,
    const IrisSegDesc* __restrict__ full_segs,
    int n_full_segs,
    uint32_t expected_iris_digest,
    int B,
    int advance_pos,
    int full_iris_mode
) {
    __shared__ float smem_red[16];
    __shared__ uint32_t smem_isum[16];
    __shared__ uint32_t smem_ixor[16];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B || tid >= D_MODEL) return;

    const int32_t tok = tok_ids[b];
    const int t_pos = step_pos_io[b];
    const bool tok_oob = (tok < 0 || tok >= INPUT_VOCAB);
    const bool bos_bad = (t_pos == 0 && tok != BOS_TOKEN_ID);
    if (tid == 0 && can != nullptr && (tok_oob || bos_bad)) {
        atomicOr(&can->poisoned, 1u);
    }

    // Real on-device Murmur3-fmix32 (sum, xor) IRIS digest computed over GPU constant metadata + device weight buffers (never echoing host arg)
    if (b == 0 && can != nullptr) {
        uint32_t isum = 0u;
        uint32_t ixor = 0u;
        if (tid < IRIS_META_WORDS) {
            iris_accum_word(static_cast<uint32_t>(tid), c_iris_meta[tid], isum, ixor);
        }
        const uint32_t* cw_u32 = reinterpret_cast<const uint32_t*>(conv_w);
        for (int i = tid; i < D_MODEL * CONV_K; i += 512) {
            iris_accum_word(25u + static_cast<uint32_t>(i), __ldg(&cw_u32[i]), isum, ixor);
        }
        if (b1_u32 != nullptr) {
            for (int i = tid; i < 4096; i += 512) {
                iris_accum_word(2073u + static_cast<uint32_t>(i), __ldg(&b1_u32[i]), isum, ixor);
            }
        }
        if (b2_u32 != nullptr) {
            for (int i = tid; i < 2048; i += 512) {
                iris_accum_word(6169u + static_cast<uint32_t>(i), __ldg(&b2_u32[i]), isum, ixor);
            }
        }
        if (b3_u32 != nullptr) {
            for (int i = tid; i < 2048; i += 512) {
                iris_accum_word(8217u + static_cast<uint32_t>(i), __ldg(&b3_u32[i]), isum, ixor);
            }
        }
        if (bias_u32 != nullptr && tid < 128) {
            iris_accum_word(10265u + static_cast<uint32_t>(tid), __ldg(&bias_u32[tid]), isum, ixor);
        }
        if (full_iris_mode != 0) {
            if (tid < 384) {
                const int ly = tid >> 6;
                const int idx64 = tid & 63;
                const uint32_t w_wb = *reinterpret_cast<const uint32_t*>(&c_wb_inv_6l[ly][idx64]);
                iris_accum_word(10393u + static_cast<uint32_t>(tid), w_wb, isum, ixor);
            }
            if (full_segs != nullptr) {
                for (int s = 0; s < n_full_segs; ++s) {
                    const IrisSegDesc seg = full_segs[s];
                    for (uint32_t i = static_cast<uint32_t>(tid); i < seg.n_words; i += 512u) {
                        iris_accum_word(seg.base_offset + i, __ldg(&seg.ptr[i]), isum, ixor);
                    }
                }
            }
        }

        const int wid = tid >> 5;
        const int lane = tid & 31;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, m);
            ixor ^= __shfl_xor_sync(0xFFFFFFFFu, ixor, m);
        }
        if (lane == 0) {
            smem_isum[wid] = isum;
            smem_ixor[wid] = ixor;
        }
        __syncthreads();
        if (wid == 0) {
            uint32_t ws = (lane < 16) ? smem_isum[lane] : 0u;
            uint32_t wx = (lane < 16) ? smem_ixor[lane] : 0u;
            #pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
                ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
                wx ^= __shfl_xor_sync(0xFFFFFFFFu, wx, m);
            }
            if (lane == 0) {
                const uint32_t rt_digest = iris_finalize_fmix32(ws, wx);
                atomicExch(&can->iris_runtime_digest_u32, rt_digest);
                can->iris_state = (static_cast<uint64_t>(wx) << 32) | static_cast<uint64_t>(ws);
                if (rt_digest != expected_iris_digest) {
                    atomicAdd(&can->iris_mismatch_count_u32, 1u);
                    atomicOr(&can->poisoned, 1u);
                }
            }
        }
    }

    const int safe_tok = tok_oob ? 0 : tok;
    const int bank = tid >> 8;
    const int d_lo = tid & 255;
    const int lane = d_lo & 31;
    const int db = d_lo ^ ((lane & 7) << 5);
    const int b4_raw = (lane & 3) & ((lane >> 2) & 3);
    const int bent4 = (b4_raw ^ (b4_raw >> 1)) & 1;
    const int b_u8 = safe_tok & 0xFF;
    const int sp_bit = (safe_tok >> 8) & 1;
    const int par_lo = (__popc(b_u8 & db) ^ bent4) & 1;
    const int par = par_lo ^ ((bank != 0 && sp_bit == 0) ? 1 : 0);
    const float emb = par ? -0.17677669529663688f : 0.17677669529663688f;

    float* ring_b = conv_ring + int64_t(b) * (CONV_K * D_MODEL);
    ring_b[(t_pos & 3) * D_MODEL + tid] = emb;

    float c_out = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int age = 3 - tap;
        if (t_pos >= age) {
            c_out = fmaf(conv_w[tid * 4 + tap], ring_b[((t_pos - age) & 3) * D_MODEL + tid], c_out);
        }
    }
    const float n2 = tree_reduce_512_sm86(c_out * c_out, smem_red);
    const float inv_n = rsqrtf(n2 + 1.0e-12f);
    x_out[int64_t(b) * D_MODEL + tid] = c_out * inv_n;

    if (tid == 0 && advance_pos != 0) {
        step_pos_io[b] = t_pos + 1;
    }
}

// 3a. Batched activation pre-quantizer + Hadamard rotation for B > 1 (14-bit radix-128)
__global__ __launch_bounds__(128, 11)
void prequant_hrot_batch_sm86(
    const float* __restrict__ x_in,   // [B, in_dim]
    int32_t* __restrict__ x_hi_out,   // [B, in_dim / 4]
    int32_t* __restrict__ x_lo_out,   // [B, in_dim / 4]
    float* __restrict__ x_sc_out,     // [B, in_dim / 32]
    int B,
    int in_dim,
    int had_mode
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_xhi[D_FF / 4];
    __shared__ int32_t smem_xlo[D_FF / 4];
    __shared__ float smem_sc[D_FF / 32];

    const int b = blockIdx.x;
    if (b >= B) return;
    cta128_prequant_hrot_r14_smem(
        x_in + int64_t(b) * in_dim,
        smem_xf, smem_qt_hi, smem_qt_lo, smem_xhi, smem_xlo, smem_sc,
        in_dim, had_mode
    );
    const int tid = threadIdx.x;
    const int n_q8 = in_dim >> 2;
    const int n_sc = in_dim >> 5;
    int32_t* dst_hi = x_hi_out + int64_t(b) * n_q8;
    int32_t* dst_lo = x_lo_out + int64_t(b) * n_q8;
    float* dst_sc = x_sc_out + int64_t(b) * n_sc;
    for (int i = tid; i < n_q8; i += 128) {
        dst_hi[i] = smem_xhi[i];
        dst_lo[i] = smem_xlo[i];
    }
    if (tid < n_sc) dst_sc[tid] = smem_sc[tid];
}

// 3b. Generic B=1 Inline-Quantized A_16 DP4A-r14 GEMV with full 64-bit SECDED
__global__ __launch_bounds__(128, 11)
void a16_gemv_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ w_u4,
    const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_out,
    HoloSphereRazorCanary64* can,
    int out_dim,
    int in_dim,
    int had_mode
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode);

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
            const int32_t idot = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0])
                               + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4]);
            acc = fmaf(static_cast<float>(idot), sc, acc);
        }
    }
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act && hlane == 0) y_out[row] = acc;
}

// 3c. Fused QKC GEMV (B=1) computing Q_ring, K_ring, Ring_ctrl simultaneously from x_in
__global__ __launch_bounds__(128, 11)
void a16_qkc_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_sce, float* __restrict__ q_out, int out_q,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_sce, float* __restrict__ k_out, int out_k,
    const uint4* __restrict__ wc_u4, const uint32_t* __restrict__ wc_sce, float* __restrict__ c_out, int out_c,
    HoloSphereRazorCanary64* can,
    int in_dim,
    int had_mode
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode);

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
        const int32_t idot = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_x_hi[hlane * 8 + 0], &smem_x_lo[hlane * 8 + 0])
                           + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_x_hi[hlane * 8 + 4], &smem_x_lo[hlane * 8 + 4]);
        acc = fmaf(static_cast<float>(idot), sc, acc);
    } else {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        record_u4_secded72(z4, 0u, can);
    }
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act && hlane == 0) yout[lrow] = acc;
}

// 3d. Fused SwiGLU Gate+Up GEMV (B=1)
__global__ __launch_bounds__(128, 11)
void a16_swiglu_b1_secded72_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wg_u4, const uint32_t* __restrict__ wg_sce,
    const uint4* __restrict__ wu_u4, const uint32_t* __restrict__ wu_sce,
    float* __restrict__ act_out,
    HoloSphereRazorCanary64* can,
    int d_ff,
    int in_dim,
    int had_mode
) {
    __shared__ float smem_xf[D_FF];
    __shared__ int8_t smem_qt_hi[4][32];
    __shared__ int8_t smem_qt_lo[4][32];
    __shared__ int32_t smem_x_hi[D_FF / 4];
    __shared__ int32_t smem_x_lo[D_FF / 4];
    __shared__ float smem_x_sc[D_FF / 32];

    cta128_prequant_hrot_r14_smem(x_in, smem_xf, smem_qt_hi, smem_qt_lo, smem_x_hi, smem_x_lo, smem_x_sc, in_dim, had_mode);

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
        uint4 wg = vg ? __ldg(&wg_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wu = vg ? __ldg(&wu_u4[int64_t(row) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sg = vg ? __ldg(&wg_sce[int64_t(row) * n_grp + g]) : 0u;
        const uint32_t su = vg ? __ldg(&wu_sce[int64_t(row) * n_grp + g]) : 0u;
        record_u4_secded72(wg, sg >> 16, can);
        record_u4_secded72(wu, su >> 16, can);
        if (vg) {
            const uint16_t g_u16 = static_cast<uint16_t>(sg & 0xFFFFu);
            const uint16_t u_u16 = static_cast<uint16_t>(su & 0xFFFFu);
            const float xs = smem_x_sc[g];
            const float fsg = __half2float(*reinterpret_cast<const __half*>(&g_u16)) * xs;
            const float fsu = __half2float(*reinterpret_cast<const __half*>(&u_u16)) * xs;
            const int32_t ig = dot16_u32pair_dp4a_r14(wg.x, wg.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0])
                             + dot16_u32pair_dp4a_r14(wg.z, wg.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4]);
            const int32_t iu = dot16_u32pair_dp4a_r14(wu.x, wu.y, &smem_x_hi[g * 8 + 0], &smem_x_lo[g * 8 + 0])
                             + dot16_u32pair_dp4a_r14(wu.z, wu.w, &smem_x_hi[g * 8 + 4], &smem_x_lo[g * 8 + 4]);
            acc_g = fmaf(static_cast<float>(ig), fsg, acc_g);
            acc_u = fmaf(static_cast<float>(iu), fsu, acc_u);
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

// 3e. Batched A_16 GEMM (B <= 16) reusing weights across 8-batch tiles (14-bit radix-128, <= 48 regs!)
__global__ __launch_bounds__(128, 11)
void a16_gemv_batch_secded72_sm86(
    const int32_t* __restrict__ x_hi_in,  // [B, in_dim / 4]
    const int32_t* __restrict__ x_lo_in,  // [B, in_dim / 4]
    const float* __restrict__ x_sc_in,    // [B, in_dim / 32]
    const uint4* __restrict__ w_u4,       // [out_dim, in_dim / 32]
    const uint32_t* __restrict__ w_sc_ecc,// [out_dim, in_dim / 32]
    float* __restrict__ y_out,            // [B, out_dim]
    HoloSphereRazorCanary64* can,
    int B,
    int out_dim,
    int in_dim
) {
    __shared__ int32_t smem_hi[8][D_FF / 4];
    __shared__ int32_t smem_lo[8][D_FF / 4];
    __shared__ float smem_sc[8][D_FF / 32];

    const int tid = threadIdx.x;
    const int n_q8 = in_dim >> 2;
    const int n_sc = in_dim >> 5;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int row = blockIdx.x * 8 + hw;
    const bool act = (row < out_dim);

    for (int bt = 0; bt < B; bt += 8) {
        const int b_chunk = (B - bt < 8) ? (B - bt) : 8;
        for (int b = 0; b < b_chunk; ++b) {
            const int32_t* shi = x_hi_in + int64_t(bt + b) * n_q8;
            const int32_t* slo = x_lo_in + int64_t(bt + b) * n_q8;
            const float* ss = x_sc_in + int64_t(bt + b) * n_sc;
            for (int i = tid; i < n_q8; i += 128) {
                smem_hi[b][i] = __ldg(&shi[i]);
                smem_lo[b][i] = __ldg(&slo[i]);
            }
            if (tid < n_sc) smem_sc[b][tid] = __ldg(&ss[tid]);
        }
        __syncthreads();

        for (int b0 = 0; b0 < b_chunk; b0 += 2) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const int rem_b = b_chunk - b0;
            const int n_iters = (n_sc + 15) >> 4;
            for (int it = 0; it < n_iters; ++it) {
                const int g = it * 16 + hlane;
                const bool vg = act && (g < n_sc);
                uint4 wv = vg ? __ldg(&w_u4[int64_t(row) * n_sc + g]) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t sce = vg ? __ldg(&w_sc_ecc[int64_t(row) * n_sc + g]) : 0u;
                record_u4_secded72(wv, sce >> 16, can, (bt == 0 && b0 == 0));
                if (vg) {
                    const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
                    const float wsc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
                    const int32_t id0 = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_hi[b0 + 0][g * 8 + 0], &smem_lo[b0 + 0][g * 8 + 0])
                                      + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_hi[b0 + 0][g * 8 + 4], &smem_lo[b0 + 0][g * 8 + 4]);
                    acc0 = fmaf(static_cast<float>(id0), wsc * smem_sc[b0 + 0][g], acc0);
                    if (rem_b > 1) {
                        const int32_t id1 = dot16_u32pair_dp4a_r14(wv.x, wv.y, &smem_hi[b0 + 1][g * 8 + 0], &smem_lo[b0 + 1][g * 8 + 0])
                                          + dot16_u32pair_dp4a_r14(wv.z, wv.w, &smem_hi[b0 + 1][g * 8 + 4], &smem_lo[b0 + 1][g * 8 + 4]);
                        acc1 = fmaf(static_cast<float>(id1), wsc * smem_sc[b0 + 1][g], acc1);
                    }
                }
            }
            #pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, m);
            }
            if (act && hlane == 0) {
                y_out[int64_t(bt + b0 + 0) * out_dim + row] = acc0;
                if (rem_b > 1) y_out[int64_t(bt + b0 + 1) * out_dim + row] = acc1;
            }
        }
        __syncthreads();
    }
}

// 3f. SwiGLU pointwise helper for B > 1
__global__ __launch_bounds__(128, 11)
void swiglu_act_batch_sm86(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    float* __restrict__ act_out,
    int total_elems
) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i < total_elems) {
        const float g = gate_in[i];
        const float u = up_in[i];
        act_out[i] = (g * (1.0f / (1.0f + expf(-g)))) * u;
    }
}

// 4. V_ring feature-space step (B batches, 16 warps/CTA = 512 threads)
__global__ __launch_bounds__(512, 3)
void vring_step_sm86(
    const float* __restrict__ x_in,         // [B, 512]
    const float* __restrict__ q_raw,        // [B, 512]
    const float* __restrict__ k_raw,        // [B, 512]
    const float* __restrict__ ctrl_raw,     // [B, 48]
    float* __restrict__ k_ring_buf,         // [B, 16, 8, 32]
    float* __restrict__ v_ring_buf,         // [B, 16, 8, 32]
    float* __restrict__ y_mem_out,          // [B, 512]
    float* __restrict__ recall_gate_out,    // [B, 16]
    const int32_t* __restrict__ step_pos_io,// [B] = t_pos + 1 after inject
    int B
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (b >= B || wid >= N_HEADS) return;

    int t_pos = step_pos_io[b] - 1;
    if (t_pos < 0) t_pos = 0;

    const int64_t boff = int64_t(b) * D_MODEL + tid;
    const float x_i = x_in[boff];
    float q_i = q_raw[boff];
    float k_i = k_raw[boff];
    q_i *= rsqrtf(warp_sum_32(q_i * q_i) + 1.0e-12f);
    k_i *= rsqrtf(warp_sum_32(k_i * k_i) + 1.0e-12f);

    const float* cb = ctrl_raw + int64_t(b) * (3 * N_HEADS) + wid * 3;
    const float w_gate = 1.0f / (1.0f + expf(-cb[0]));
    const float v_gate = 1.0f / (1.0f + expf(-cb[1]));
    const float r_gate = 1.0f / (1.0f + expf(-cb[2]));
    if (lane == 0) recall_gate_out[int64_t(b) * N_HEADS + wid] = r_gate;

    float* kr_h = k_ring_buf + (int64_t(b) * N_HEADS + wid) * (V_RING_SLOTS * HEAD_DIM);
    float* vr_h = v_ring_buf + (int64_t(b) * N_HEADS + wid) * (V_RING_SLOTS * HEAD_DIM);
    const int slot = (t_pos >> 5) & 7;
    if (t_pos == 0 || (t_pos & 31) == 0) {
        const int soff = slot * HEAD_DIM + lane;
        kr_h[soff] = k_i;
        const float prev_v = (t_pos == 0) ? x_i : vr_h[soff];
        const float gw = w_gate * v_gate;
        const float vn = fmaf(1.0f - gw, prev_v, gw * x_i);
        vr_h[soff] = vn * rsqrtf(warp_sum_32(vn * vn) + 1.0e-12f);
    }
    __syncwarp();

    int n_val = (t_pos >> 5) + 1;
    if (n_val > V_RING_SLOTS) n_val = V_RING_SLOTS;
    float best_sc = -1.0e30f;
    int best_slot = 0;
    for (int m = 0; m < n_val; ++m) {
        const float sc = warp_sum_32(q_i * kr_h[m * HEAD_DIM + lane]) * 0.17677669529663688f;
        if (sc > best_sc) {
            best_sc = sc;
            best_slot = m;
        }
    }
    y_mem_out[boff] = vr_h[best_slot * HEAD_DIM + lane];
}

// 5. Spherical V_ring mix (x + alpha_ring * r_gate * unit(mproj)) -> h_gen
__global__ __launch_bounds__(512, 3)
void vring_mix_sm86(
    const float* __restrict__ x_in,       // [B, 512]
    const float* __restrict__ mproj_in,   // [B, 512]
    const float* __restrict__ rgate_in,   // [B, 16]
    const float* __restrict__ alpha_ring, // [512]
    float* __restrict__ h_gen_out,        // [B, 512]
    int B
) {
    __shared__ float smem_red[16];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B || tid >= D_MODEL) return;

    const int wid = tid >> 5;
    const int64_t boff = int64_t(b) * D_MODEL + tid;
    const float rg = rgate_in[int64_t(b) * N_HEADS + wid];
    const float mf = mproj_in[boff] * rg;
    const float mf_n2 = tree_reduce_512_sm86(mf * mf, smem_red);
    const float mf_u = mf * rsqrtf(mf_n2 + 1.0e-12f);
    float ga = fabsf(alpha_ring[tid]);
    if (ga > 0.95f) ga = 0.95f;
    const float hg = fmaf(1.0f - ga, x_in[boff], ga * mf_u);
    const float hg_n2 = tree_reduce_512_sm86(hg * hg, smem_red);
    h_gen_out[boff] = hg * rsqrtf(hg_n2 + 1.0e-12f);
}

// 6. Multi-CTA (16 heads x B) Exact Cayley-SU(2) + FP32 32x32 S_fast step (<= 40 regs!)
__global__ __launch_bounds__(128, 11)
void cayley_sfast_step_sm86(
    const float* __restrict__ h_gen_in,    // [B, 512]
    const float* __restrict__ w_raw_in,    // [B, 384]
    const float* __restrict__ omega_scale, // [128]
    const float* __restrict__ w_q_fast,    // [16, 32, 32]
    float* __restrict__ s_fast_io,         // [B, 16, 32, 32]
    float4* __restrict__ u_state_io,       // [B, 16, 8]
    float* __restrict__ y_cell_out,        // [B, 512]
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

    // Warp 0 updates 8 SU(2) spinors -> computes xt[0..31] and loads xi[0..31]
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
        const float4 xt4 = quat_mul(quat_conj(u_new), xq);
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

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = wid + (it << 2);
        s_hb[r * 32 + lane] = fmaf(0.15f, smem_err[r] * xt_lane, 0.90f * s_cache[it]);
    }
}

__device__ __forceinline__ float2 h2_u32_to_f2(uint32_t w) {
    __half2_raw hr;
    hr.x = static_cast<unsigned short>(w & 0xFFFFu);
    hr.y = static_cast<unsigned short>(w >> 16);
    return __half22float2(__half2(hr));
}

// 7. Spherical Residual Step (128 threads, scoped FP16-packed float4 Woodbury r=4, 0-spill <=40 regs)
__global__ __launch_bounds__(128, 11)
void sphere_resid_wb_sm86(
    const float* __restrict__ base_in,   // [B, 512]
    const float* __restrict__ branch_in, // [B, 512]
    const float* __restrict__ alpha_vec, // [512]
    const uint4* __restrict__ wb_a_h2u4, // [128, 2] of uint4 (packed FP16 ranks 0..3)
    const uint4* __restrict__ wb_b_h2u4, // [128, 2] of uint4 (packed FP16 ranks 0..3)
    float* __restrict__ out,             // [B, 512]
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

    if (wb_en != 0 && wb_a_h2u4 != nullptr && wb_b_h2u4 != nullptr) {
        auto dot_pair = [&](uint32_t h_01, uint32_t h_23) -> float {
            const float2 f01 = h2_u32_to_f2(h_01);
            const float2 f23 = h2_u32_to_f2(h_23);
            return fmaf(f01.x, cur.x, fmaf(f01.y, cur.y, fmaf(f23.x, cur.z, f23.y * cur.w)));
        };
        {
            const uint4 ua0 = __ldg(&wb_a_h2u4[tid * 2 + 0]);
            const uint4 ua1 = __ldg(&wb_a_h2u4[tid * 2 + 1]);
            const float p0 = warp_sum_32(dot_pair(ua0.x, ua0.y));
            const float p1 = warp_sum_32(dot_pair(ua0.z, ua0.w));
            const float p2 = warp_sum_32(dot_pair(ua1.x, ua1.y));
            const float p3 = warp_sum_32(dot_pair(ua1.z, ua1.w));
            if (lane == 0) {
                smem_p_w[wid][0] = p0; smem_p_w[wid][1] = p1; smem_p_w[wid][2] = p2; smem_p_w[wid][3] = p3;
            }
        }
        {
            const uint4 ub0 = __ldg(&wb_b_h2u4[tid * 2 + 0]);
            const uint4 ub1 = __ldg(&wb_b_h2u4[tid * 2 + 1]);
            const float p4 = warp_sum_32(dot_pair(ub0.x, ub0.y));
            const float p5 = warp_sum_32(dot_pair(ub0.z, ub0.w));
            const float p6 = warp_sum_32(dot_pair(ub1.x, ub1.y));
            const float p7 = warp_sum_32(dot_pair(ub1.z, ub1.w));
            if (lane == 0) {
                smem_p_w[wid][4] = p4; smem_p_w[wid][5] = p5; smem_p_w[wid][6] = p6; smem_p_w[wid][7] = p7;
            }
        }
    }
    __syncthreads();

    if (tid < 8) {
        const float c_n2 = (smem_red[0] + smem_red[1]) + (smem_red[2] + smem_red[3]);
        const float c_inv = rsqrtf(c_n2 + 1.0e-12f);
        if (tid == 0) smem_red[0] = c_inv;
        if (wb_en != 0 && wb_a_h2u4 != nullptr && wb_b_h2u4 != nullptr) {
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

    if (wb_en != 0 && wb_a_h2u4 != nullptr && wb_b_h2u4 != nullptr) {
        auto add_rank = [&](uint32_t h_01, uint32_t h_23, float sc) {
            const float2 f01 = h2_u32_to_f2(h_01);
            const float2 f23 = h2_u32_to_f2(h_23);
            cur.x = fmaf(f01.x, sc, cur.x);
            cur.y = fmaf(f01.y, sc, cur.y);
            cur.z = fmaf(f23.x, sc, cur.z);
            cur.w = fmaf(f23.y, sc, cur.w);
        };
        {
            const uint4 ub0 = __ldg(&wb_b_h2u4[tid * 2 + 0]);
            const uint4 ub1 = __ldg(&wb_b_h2u4[tid * 2 + 1]);
            add_rank(ub0.x, ub0.y,  smem_c[0]);
            add_rank(ub0.z, ub0.w,  smem_c[1]);
            add_rank(ub1.x, ub1.y,  smem_c[2]);
            add_rank(ub1.z, ub1.w,  smem_c[3]);
        }
        {
            const uint4 ua0 = __ldg(&wb_a_h2u4[tid * 2 + 0]);
            const uint4 ua1 = __ldg(&wb_a_h2u4[tid * 2 + 1]);
            add_rank(ua0.x, ua0.y, -smem_c[4]);
            add_rank(ua0.z, ua0.w, -smem_c[5]);
            add_rank(ua1.x, ua1.y, -smem_c[6]);
            add_rank(ua1.z, ua1.w, -smem_c[7]);
        }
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

// 9. V5B Monarch-3 (512 -> 256) CTA-SMEM Head + FWHT_256 x bent4 + byte_bias[256]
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
    const float* __restrict__ x_in,   // [B, 512]
    const uint4* __restrict__ b1_u4,  // [1024] uint4 = 16,384 B (16, 16, 32)
    const uint4* __restrict__ b2_u4,  // [512] uint4  = 8,192 B  (16, 16, 16)
    const uint4* __restrict__ b3_u4,  // [512] uint4  = 8,192 B  (16, 16, 16)
    const __half* __restrict__ bias,  // [256]
    const HoloSphereRazorCanary64* __restrict__ can,
    float* __restrict__ logits_out,   // [B, 256]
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

    // Load x[512] + coalesced 16 KiB B1
    const float xi = x_in[int64_t(b) * D_MODEL + tid];
    const uint4 v0 = __ldg(&b1_u4[tid]);
    const uint4 v1 = __ldg(&b1_u4[512 + tid]);
    std::memcpy(smem_w + tid * 16, &v0, 16);
    std::memcpy(smem_w + (512 + tid) * 16, &v1, 16);
    __syncthreads();

    const float z1 = fwht256_dual_bank_sm86(xi, wid, lane, smem_buf);
    smem_put_f32(smem_z1, tid, z1);
    __syncthreads();

    // Stage 1: (16, 16, 32) -> 256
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

    // Overlay 8 KiB B2 + 8 KiB B3 into same 16 KiB SMEM
    {
        const uint4 w2v = __ldg(&b2_u4[tid]);
        const uint4 w3v = __ldg(&b3_u4[tid]);
        std::memcpy(smem_w + tid * 16, &w2v, 16);
        std::memcpy(smem_w + 8192 + tid * 16, &w3v, 16);
    }
    __syncthreads();

    // Stage 2: (16, 16, 16) -> 256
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

    // Stage 3: (16, 16, 16) -> 256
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

extern "C" int silisphere_v5_upload_woodbury_inv(const float* h_wb_inv_6l) {
    return (cudaMemcpyToSymbol(c_wb_inv_6l, h_wb_inv_6l, sizeof(float) * 6 * 64) == cudaSuccess) ? 0 : -1;
}

extern "C" int silisphere_v5_launch_monarch3_head(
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

}  // namespace silisphere_v5

#endif  // SILISPHERE_V5_KERNELS_SM86_CU
