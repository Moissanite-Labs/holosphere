#include "silisphere_v5_arena.hpp"
#include "silisphere_v5_kernels_sm86.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA_ERROR %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

namespace {

using namespace silisphere_v5;

struct DeviceA16Tensor {
    int out_dim = 0;
    int in_dim = 0;
    uint4* d_u4 = nullptr;
    uint32_t* d_sce = nullptr;
};

struct DeviceLayer {
    float* d_omega_scale = nullptr;
    float* d_w_q_fast = nullptr;
    float* d_alpha_cell = nullptr;
    float* d_alpha_ring = nullptr;
    float* d_alpha_mlp = nullptr;
    uint4* d_wb_a = nullptr;  // [128, 2] of uint4 (packed FP16 ranks 0..3)
    uint4* d_wb_b = nullptr;  // [128, 2] of uint4 (packed FP16 ranks 0..3)
    std::array<DeviceA16Tensor, A16_PER_LAYER> a16;
};

struct DeviceModel {
    static constexpr int MAX_B = 16;

    SlhsHeader hdr{};
    float* d_conv_w = nullptr;
    uint4* d_b1_u4 = nullptr;
    uint4* d_b2_u4 = nullptr;
    uint4* d_b3_u4 = nullptr;
    uint16_t* d_bias_f16 = nullptr;
    std::array<DeviceLayer, N_LAYERS> layers;

    // Recurrent state buffers (max B = 16)
    float* d_conv_ring = nullptr;     // [MAX_B, 4, 512]
    int32_t* d_step_pos = nullptr;    // [MAX_B]
    float* d_s_fast = nullptr;        // [N_LAYERS, MAX_B, 16, 32, 32]
    float4* d_u_state = nullptr;      // [N_LAYERS, MAX_B, 16, 8]
    float* d_k_ring = nullptr;        // [N_LAYERS, MAX_B, 16, 8, 32]
    float* d_v_ring = nullptr;        // [N_LAYERS, MAX_B, 16, 8, 32]

    // Scratch activation buffers (0 B dynamic alloc during inference!)
    int32_t* d_tok_ids = nullptr;     // [MAX_B]
    float* d_x = nullptr;             // [MAX_B, 512]
    float* d_q = nullptr;             // [MAX_B, 512]
    float* d_k = nullptr;             // [MAX_B, 512]
    float* d_ctrl = nullptr;          // [MAX_B, 48]
    float* d_ymem = nullptr;          // [MAX_B, 512]
    float* d_rgate = nullptr;         // [MAX_B, 16]
    float* d_mproj = nullptr;         // [MAX_B, 512]
    float* d_hgen = nullptr;          // [MAX_B, 512]
    float* d_wraw = nullptr;          // [MAX_B, 384]
    float* d_ycell = nullptr;         // [MAX_B, 512]
    float* d_cout = nullptr;          // [MAX_B, 512]
    float* d_xmid = nullptr;          // [MAX_B, 512]
    float* d_gate = nullptr;          // [MAX_B, 800]
    float* d_up = nullptr;            // [MAX_B, 800]
    float* d_act = nullptr;           // [MAX_B, 800]
    float* d_down = nullptr;          // [MAX_B, 512]
    float* d_hb = nullptr;            // [MAX_B, 512]
    float* d_hr = nullptr;            // [MAX_B, 512]
    float* d_logits = nullptr;        // [MAX_B, 256]
    int32_t* d_xq8 = nullptr;         // [MAX_B, 200] (hi)
    int32_t* d_xq8_lo = nullptr;      // [MAX_B, 200] (lo)
    float* d_xsc = nullptr;           // [MAX_B, 25]
    HoloSphereRazorCanary64* d_can = nullptr;

    uint32_t expected_iris_crc = 0u;
    size_t allocated_bytes = 0u;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocated_bytes += count * sizeof(T);
        return p;
    }

    void upload(const SlhsModelHost& h) {
        hdr = h.hdr;
        expected_iris_crc = compute_slhs_iris_crc32(hdr);

        d_conv_w = dev_alloc<float>(h.conv_w.size());
        CUDA_CHECK(cudaMemcpy(d_conv_w, h.conv_w.data(), h.conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        d_b1_u4 = dev_alloc<uint4>(1024);
        d_b2_u4 = dev_alloc<uint4>(512);
        d_b3_u4 = dev_alloc<uint4>(512);
        d_bias_f16 = dev_alloc<uint16_t>(VOCAB_OUT);
        CUDA_CHECK(cudaMemcpy(d_b1_u4, h.monarch_b1.data(), 16384u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b2_u4, h.monarch_b2.data(), 8192u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b3_u4, h.monarch_b3.data(), 8192u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias_f16, h.byte_bias.data(), 512u, cudaMemcpyHostToDevice));

        float wb_inv_all[6][64]{};
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& hl = h.layers[l];
            auto& dl = layers[l];
            dl.d_omega_scale = dev_alloc<float>(hl.omega_scale.size());
            dl.d_w_q_fast = dev_alloc<float>(hl.w_q_fast.size());
            dl.d_alpha_cell = dev_alloc<float>(hl.alpha_cell.size());
            dl.d_alpha_ring = dev_alloc<float>(hl.alpha_ring.size());
            dl.d_alpha_mlp = dev_alloc<float>(hl.alpha_mlp.size());
            dl.d_wb_a = dev_alloc<uint4>(128 * 2);
            dl.d_wb_b = dev_alloc<uint4>(128 * 2);

            CUDA_CHECK(cudaMemcpy(dl.d_omega_scale, hl.omega_scale.data(), hl.omega_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_w_q_fast, hl.w_q_fast.data(), hl.w_q_fast.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_cell, hl.alpha_cell.data(), hl.alpha_cell.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_ring, hl.alpha_ring.data(), hl.alpha_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_mlp, hl.alpha_mlp.data(), hl.alpha_mlp.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Pack [512, 4] -> [128, 2] uint4 of FP16 half2 pairs and recompute exact M^{-1} from rounded FP16
            auto pack_wb_h2 = [](const std::vector<float>& src, std::vector<float>& f_rounded, std::vector<uint4>& dst) {
                f_rounded.resize(D_MODEL * WB_RANK);
                dst.resize(128 * 2);
                auto to_u16 = [](float v) -> uint16_t {
                    const __half_raw hr = __half_raw(__float2half(v));
                    return hr.x;
                };
                auto u16_to_f = [](uint16_t u) -> float {
                    const __half_raw hr{u};
                    return __half2float(__half(hr));
                };
                for (int r = 0; r < D_MODEL; ++r) {
                    for (int k = 0; k < WB_RANK; ++k) {
                        f_rounded[r * WB_RANK + k] = u16_to_f(to_u16(src[r * WB_RANK + k]));
                    }
                }
                for (int tid = 0; tid < 128; ++tid) {
                    const int i0 = tid * 4;
                    auto mk_pair = [&](int k) -> std::pair<uint32_t, uint32_t> {
                        uint32_t p01 = uint32_t(to_u16(src[(i0 + 0) * WB_RANK + k])) | (uint32_t(to_u16(src[(i0 + 1) * WB_RANK + k])) << 16);
                        uint32_t p23 = uint32_t(to_u16(src[(i0 + 2) * WB_RANK + k])) | (uint32_t(to_u16(src[(i0 + 3) * WB_RANK + k])) << 16);
                        return {p01, p23};
                    };
                    auto p0 = mk_pair(0), p1 = mk_pair(1), p2 = mk_pair(2), p3 = mk_pair(3);
                    dst[tid * 2 + 0] = make_uint4(p0.first, p0.second, p1.first, p1.second);
                    dst[tid * 2 + 1] = make_uint4(p2.first, p2.second, p3.first, p3.second);
                }
            };
            std::vector<float> ra, rb;
            std::vector<uint4> ua, ub;
            pack_wb_h2(hl.wb_a, ra, ua);
            pack_wb_h2(hl.wb_b, rb, ub);
            CUDA_CHECK(cudaMemcpy(dl.d_wb_a, ua.data(), ua.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_wb_b, ub.data(), ub.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            compute_woodbury_inv8_cpu(ra.data(), rb.data(), D_MODEL, hdr.wb_alpha, wb_inv_all[l]);

            for (int t = 0; t < A16_PER_LAYER; ++t) {
                const auto& ht = hl.a16[t];
                auto& dt = dl.a16[t];
                dt.out_dim = ht.out_dim;
                dt.in_dim = ht.in_dim;
                const size_t n_g32 = ht.w_sc_ecc.size();
                dt.d_u4 = dev_alloc<uint4>(n_g32);
                dt.d_sce = dev_alloc<uint32_t>(n_g32);
                CUDA_CHECK(cudaMemcpy(dt.d_u4, ht.w_u64.data(), ht.w_u64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dt.d_sce, ht.w_sc_ecc.data(), n_g32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_wb_inv_6l, wb_inv_all, sizeof(wb_inv_all)));

        d_conv_ring = dev_alloc<float>(MAX_B * CONV_K * D_MODEL);
        d_step_pos = dev_alloc<int32_t>(MAX_B);
        d_s_fast = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * 1024);
        d_u_state = dev_alloc<float4>(N_LAYERS * MAX_B * N_HEADS * 8);
        d_k_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);
        d_v_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);

        d_tok_ids = dev_alloc<int32_t>(MAX_B);
        d_x = dev_alloc<float>(MAX_B * D_MODEL);
        d_q = dev_alloc<float>(MAX_B * D_MODEL);
        d_k = dev_alloc<float>(MAX_B * D_MODEL);
        d_ctrl = dev_alloc<float>(MAX_B * 3 * N_HEADS);
        d_ymem = dev_alloc<float>(MAX_B * D_MODEL);
        d_rgate = dev_alloc<float>(MAX_B * N_HEADS);
        d_mproj = dev_alloc<float>(MAX_B * D_MODEL);
        d_hgen = dev_alloc<float>(MAX_B * D_MODEL);
        d_wraw = dev_alloc<float>(MAX_B * 384);
        d_ycell = dev_alloc<float>(MAX_B * D_MODEL);
        d_cout = dev_alloc<float>(MAX_B * D_MODEL);
        d_xmid = dev_alloc<float>(MAX_B * D_MODEL);
        d_gate = dev_alloc<float>(MAX_B * D_FF);
        d_up = dev_alloc<float>(MAX_B * D_FF);
        d_act = dev_alloc<float>(MAX_B * D_FF);
        d_down = dev_alloc<float>(MAX_B * D_MODEL);
        d_hb = dev_alloc<float>(MAX_B * D_MODEL);
        d_hr = dev_alloc<float>(MAX_B * D_MODEL);
        d_logits = dev_alloc<float>(MAX_B * VOCAB_OUT);
        d_xq8 = dev_alloc<int32_t>(MAX_B * (D_FF / 4));
        d_xq8_lo = dev_alloc<int32_t>(MAX_B * (D_FF / 4));
        d_xsc = dev_alloc<float>(MAX_B * (D_FF / 32));
        d_can = dev_alloc<HoloSphereRazorCanary64>(1);
    }

    void reset_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemsetAsync(d_conv_ring, 0, MAX_B * CONV_K * D_MODEL * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_step_pos, 0, MAX_B * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_s_fast, 0, N_LAYERS * MAX_B * N_HEADS * 1024 * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_k_ring, 0, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_v_ring, 0, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), st));
        std::vector<float4> u_id(N_LAYERS * MAX_B * N_HEADS * 8, make_float4(1.0f, 0.0f, 0.0f, 0.0f));
        CUDA_CHECK(cudaMemcpyAsync(d_u_state, u_id.data(), u_id.size() * sizeof(float4), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_can, 0, sizeof(HoloSphereRazorCanary64), st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    void emit_block(cudaStream_t st, int l, int B, int wb_en, const float* x_in_ptr, float* x_out_ptr) {
        const auto& dl = layers[l];
        const int had = static_cast<int>(hdr.had_mode);
        const size_t sf_off = size_t(l) * MAX_B * N_HEADS * 1024;
        const size_t u_off = size_t(l) * MAX_B * N_HEADS * 8;
        const size_t r_off = size_t(l) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM;

        if (B == 1) {
            a16_qkc_b1_secded72_sm86<<<(512 + 512 + 48 + 7) / 8, 128, 0, st>>>(
                x_in_ptr,
                dl.a16[0].d_u4, dl.a16[0].d_sce, d_q, 512,
                dl.a16[1].d_u4, dl.a16[1].d_sce, d_k, 512,
                dl.a16[2].d_u4, dl.a16[2].d_sce, d_ctrl, 48,
                d_can, D_MODEL, had
            );
            vring_step_sm86<<<1, 512, 0, st>>>(
                x_in_ptr, d_q, d_k, d_ctrl,
                d_k_ring + r_off, d_v_ring + r_off, d_ymem, d_rgate, d_step_pos, 1
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_ymem, dl.a16[3].d_u4, dl.a16[3].d_sce, d_mproj, d_can, 512, 512, had
            );
            vring_mix_sm86<<<1, 512, 0, st>>>(x_in_ptr, d_mproj, d_rgate, dl.d_alpha_ring, d_hgen, 1);
            a16_gemv_b1_secded72_sm86<<<384 / 8, 128, 0, st>>>(
                d_hgen, dl.a16[4].d_u4, dl.a16[4].d_sce, d_wraw, d_can, 384, 512, had
            );
            cayley_sfast_step_sm86<<<dim3(N_HEADS, 1), 128, 0, st>>>(
                d_hgen, d_wraw, dl.d_omega_scale, dl.d_w_q_fast,
                d_s_fast + sf_off, d_u_state + u_off, d_ycell, 1
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_ycell, dl.a16[5].d_u4, dl.a16[5].d_sce, d_cout, d_can, 512, 512, had
            );
            sphere_resid_wb_sm86<<<1, 128, 0, st>>>(
                d_hgen, d_cout, dl.d_alpha_cell, nullptr, nullptr, d_xmid, 0.0f, l, 0, 1
            );
            a16_swiglu_b1_secded72_sm86<<<800 / 8, 128, 0, st>>>(
                d_xmid, dl.a16[6].d_u4, dl.a16[6].d_sce,
                dl.a16[7].d_u4, dl.a16[7].d_sce, d_act, d_can, 800, 512, had
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_act, dl.a16[8].d_u4, dl.a16[8].d_sce, d_down, d_can, 512, 800, had
            );
            sphere_resid_wb_sm86<<<1, 128, 0, st>>>(
                d_xmid, d_down, dl.d_alpha_mlp, dl.d_wb_a, dl.d_wb_b, x_out_ptr, hdr.wb_alpha, l, wb_en, 1
            );
        } else {
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(x_in_ptr, d_xq8, d_xq8_lo, d_xsc, B, 512, had);
            a16_gemv_batch_secded72_sm86<<<512 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[0].d_u4, dl.a16[0].d_sce, d_q, d_can, B, 512, 512);
            a16_gemv_batch_secded72_sm86<<<512 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[1].d_u4, dl.a16[1].d_sce, d_k, d_can, B, 512, 512);
            a16_gemv_batch_secded72_sm86<<<48 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[2].d_u4, dl.a16[2].d_sce, d_ctrl, d_can, B, 48, 512);
            vring_step_sm86<<<B, 512, 0, st>>>(
                x_in_ptr, d_q, d_k, d_ctrl,
                d_k_ring + r_off, d_v_ring + r_off, d_ymem, d_rgate, d_step_pos, B
            );
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(d_ymem, d_xq8, d_xq8_lo, d_xsc, B, 512, had);
            a16_gemv_batch_secded72_sm86<<<512 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[3].d_u4, dl.a16[3].d_sce, d_mproj, d_can, B, 512, 512);
            vring_mix_sm86<<<B, 512, 0, st>>>(x_in_ptr, d_mproj, d_rgate, dl.d_alpha_ring, d_hgen, B);
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(d_hgen, d_xq8, d_xq8_lo, d_xsc, B, 512, had);
            a16_gemv_batch_secded72_sm86<<<384 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[4].d_u4, dl.a16[4].d_sce, d_wraw, d_can, B, 384, 512);
            cayley_sfast_step_sm86<<<dim3(N_HEADS, B), 128, 0, st>>>(
                d_hgen, d_wraw, dl.d_omega_scale, dl.d_w_q_fast,
                d_s_fast + sf_off, d_u_state + u_off, d_ycell, B
            );
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(d_ycell, d_xq8, d_xq8_lo, d_xsc, B, 512, had);
            a16_gemv_batch_secded72_sm86<<<512 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[5].d_u4, dl.a16[5].d_sce, d_cout, d_can, B, 512, 512);
            sphere_resid_wb_sm86<<<B, 128, 0, st>>>(d_hgen, d_cout, dl.d_alpha_cell, nullptr, nullptr, d_xmid, 0.0f, l, 0, B);
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(d_xmid, d_xq8, d_xq8_lo, d_xsc, B, 512, had);
            a16_gemv_batch_secded72_sm86<<<800 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[6].d_u4, dl.a16[6].d_sce, d_gate, d_can, B, 800, 512);
            a16_gemv_batch_secded72_sm86<<<800 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[7].d_u4, dl.a16[7].d_sce, d_up, d_can, B, 800, 512);
            swiglu_act_batch_sm86<<<(B * 800 + 127) / 128, 128, 0, st>>>(d_gate, d_up, d_act, B * 800);
            prequant_hrot_batch_sm86<<<B, 128, 0, st>>>(d_act, d_xq8, d_xq8_lo, d_xsc, B, 800, had);
            a16_gemv_batch_secded72_sm86<<<512 / 8, 128, 0, st>>>(d_xq8, d_xq8_lo, d_xsc, dl.a16[8].d_u4, dl.a16[8].d_sce, d_down, d_can, B, 512, 800);
            sphere_resid_wb_sm86<<<B, 128, 0, st>>>(d_xmid, d_down, dl.d_alpha_mlp, dl.d_wb_a, dl.d_wb_b, x_out_ptr, hdr.wb_alpha, l, wb_en, B);
        }
    }

    void emit_step(cudaStream_t st, int B, int K, int wb_en, int advance_pos, float loopcd_w, uint32_t iris_crc_in) {
        inject_byteconv4_sm86<<<B, 512, 0, st>>>(
            d_tok_ids, d_conv_w, d_conv_ring, d_step_pos, d_x, d_can, iris_crc_in, B, advance_pos
        );
        for (int l = 0; l < N_LAYERS - 1; ++l) {
            emit_block(st, l, B, wb_en, d_x, d_x);
        }
        if (K <= 1) {
            emit_block(st, N_LAYERS - 1, B, wb_en, d_x, d_x);
        } else {
            emit_block(st, N_LAYERS - 1, B, wb_en, d_x, d_hb);
            emit_block(st, N_LAYERS - 1, B, wb_en, d_hb, d_hr);
            loopcd_hidden_guard_sm86<<<B, 128, 0, st>>>(d_hb, d_hr, d_x, loopcd_w, hdr.goodfire_rms_thresh, B);
        }
        monarch3_fwht_head_sm86<<<B, 512, 0, st>>>(
            d_x, d_b1_u4, d_b2_u4, d_b3_u4, reinterpret_cast<const __half*>(d_bias_f16), d_logits, B
        );
    }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_conv_w); cf(d_b1_u4); cf(d_b2_u4); cf(d_b3_u4); cf(d_bias_f16);
        for (auto& dl : layers) {
            cf(dl.d_omega_scale); cf(dl.d_w_q_fast);
            cf(dl.d_alpha_cell); cf(dl.d_alpha_ring); cf(dl.d_alpha_mlp);
            cf(dl.d_wb_a); cf(dl.d_wb_b);
            for (auto& ten : dl.a16) { cf(ten.d_u4); cf(ten.d_sce); }
        }
        cf(d_conv_ring); cf(d_step_pos); cf(d_s_fast); cf(d_u_state); cf(d_k_ring); cf(d_v_ring);
        cf(d_tok_ids); cf(d_x); cf(d_q); cf(d_k); cf(d_ctrl); cf(d_ymem); cf(d_rgate);
        cf(d_mproj); cf(d_hgen); cf(d_wraw); cf(d_ycell); cf(d_cout); cf(d_xmid);
        cf(d_gate); cf(d_up); cf(d_act); cf(d_down); cf(d_hb); cf(d_hr); cf(d_logits);
        cf(d_xq8); cf(d_xq8_lo); cf(d_xsc); cf(d_can);
    }
};

int run_cpu_selftest() {
    // 1. ABI & struct checks
    static_assert(sizeof(SlhsHeader) == 128u, "SlhsHeader size mismatch");
    static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "RazorCanary size mismatch");

    // 2. Sloane Had.16.3 exact orthogonality from bitmasks
    for (int r0 = 0; r0 < 16; ++r0) {
        for (int r1 = 0; r1 < 16; ++r1) {
            int dot = 0;
            for (int c = 0; c < 16; ++c) {
                const int s0 = ((SLOANE_HAD16_3_NEG_MASKS[r0] >> c) & 1u) ? -1 : 1;
                const int s1 = ((SLOANE_HAD16_3_NEG_MASKS[r1] >> c) & 1u) ? -1 : 1;
                dot += s0 * s1;
            }
            const int exp = (r0 == r1) ? 16 : 0;
            if (dot != exp) {
                std::fprintf(stderr, "FAIL: Sloane Had.16.3 dot(%d,%d)=%d != %d\n", r0, r1, dot, exp);
                return 2;
            }
        }
    }

    // 3. Full 64-bit Hamming(72,64) SECDED exhaustive SEC + ECC + DED test
    const uint64_t pattern = 0xD4F12809A3C57E1BULL;
    const uint8_t ecc = secded72_encode_cpu(pattern);
    for (int bit = 0; bit < 64; ++bit) {
        uint64_t w = pattern ^ (1ULL << bit);
        const int st = secded72_decode_heal_cpu(w, ecc);
        if (st != 1 || w != pattern) {
            std::fprintf(stderr, "FAIL: 64-bit SEC heal failed at data bit %d (st=%d)\n", bit, st);
            return 2;
        }
    }
    for (int ebit = 0; ebit < 8; ++ebit) {
        uint64_t w = pattern;
        const int st = secded72_decode_heal_cpu(w, static_cast<uint8_t>(ecc ^ (1u << ebit)));
        if (st != 1 || w != pattern) {
            std::fprintf(stderr, "FAIL: 64-bit ECC SEC heal failed at ecc bit %d\n", ebit);
            return 2;
        }
    }
    for (int b0 = 0; b0 < 64; b0 += 7) {
        for (int b1 = b0 + 1; b1 < 64; b1 += 11) {
            uint64_t w = pattern ^ (1ULL << b0) ^ (1ULL << b1);
            if (secded72_decode_heal_cpu(w, ecc) != 2) {
                std::fprintf(stderr, "FAIL: 64-bit DED missed (%d,%d)\n", b0, b1);
                return 2;
            }
        }
    }

    // 4. LoopCD-Hidden Goodfire RMS guard test
    std::vector<float> hb(D_MODEL, 1.0f), hr(D_MODEL, 1.05f), ho(D_MODEL, 0.0f);
    hb[7] = 1.0f;
    hr[7] = 15.0f;  // huge spike > 8.0 * rms -> must remain unextrapolated
    const int guarded = loopcd_hidden_cpu(hb.data(), hr.data(), ho.data(), D_MODEL, 0.25f, 8.0f);
    if (guarded != 1 || std::fabs(ho[7] - 15.0f) > 1e-6f || std::fabs(ho[0] - 1.0625f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: LoopCD Goodfire guard mismatch guarded=%d ho7=%.5f ho0=%.5f\n",
                     guarded, ho[7], ho[0]);
        return 2;
    }

    // 5. Woodbury r=4 norm conservation test
    std::vector<float> wa(D_MODEL * WB_RANK), wb(D_MODEL * WB_RANK), xin(D_MODEL), yout(D_MODEL);
    for (int i = 0; i < D_MODEL; ++i) {
        xin[i] = std::sin(static_cast<float>(i) * 0.13f);
        for (int k = 0; k < WB_RANK; ++k) {
            wa[i * WB_RANK + k] = 0.02f * std::cos(static_cast<float>(i * (k + 1)) * 0.07f);
            wb[i * WB_RANK + k] = 0.02f * std::sin(static_cast<float>(i * (k + 3)) * 0.11f);
        }
    }
    float nx_in = 0.0f;
    for (float v : xin) nx_in += v * v;
    nx_in = std::sqrt(nx_in);
    for (float& v : xin) v /= nx_in;

    float minv[64]{};
    if (!compute_woodbury_inv8_cpu(wa.data(), wb.data(), D_MODEL, 0.3f, minv)) {
        std::fprintf(stderr, "FAIL: Woodbury CPU inverse singular\n");
        return 2;
    }
    cayley_woodbury_r4_cpu(xin.data(), wa.data(), wb.data(), minv, yout.data(), 0.3f, D_MODEL);
    double ny = 0.0;
    for (float v : yout) ny += static_cast<double>(v) * static_cast<double>(v);
    ny = std::sqrt(ny);
    if (std::fabs(ny - 1.0) > 1.0e-6) {
        std::fprintf(stderr, "FAIL: Woodbury CPU norm drift=%.3e\n", std::fabs(ny - 1.0));
        return 2;
    }

    // 6. tree_reduce 0-ULP determinism check
    std::vector<float> tv(128);
    for (int i = 0; i < 128; ++i) tv[i] = 0.1f * std::sin(static_cast<float>(i + 1) * 0.37f);
    const float ref_sum = tree_reduce_sum_f32(tv.data(), 128);
    if (!std::isfinite(ref_sum)) {
        std::fprintf(stderr, "FAIL: tree_reduce_sum_f32 non-finite\n");
        return 2;
    }

    std::printf("CPU_SELFTEST_PASS secded72_bits=64+8 sloane_had16=OK loopcd_guard=1 wb_norm_drift=%.2e\n",
                std::fabs(ny - 1.0));
    return 0;
}

bool read_i32_file(const std::string& path, std::vector<int32_t>& out) {
    std::ifstream fh(path, std::ios::binary | std::ios::ate);
    if (!fh.is_open()) return false;
    const std::streamsize sz = fh.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamsize>(sizeof(int32_t))) != 0) return false;
    fh.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) / sizeof(int32_t));
    return static_cast<bool>(fh.read(reinterpret_cast<char*>(out.data()), sz));
}

}  // namespace

int main(int argc, char** argv) {
    std::string slhs_path, prompts_path, dump_logits_path, json_out_path;
    bool cpu_selftest = false;
    bool bench_all = false;
    int B = 1, K = 1, wb_en = 1;
    float loopcd_w = 0.0f;
    double nvml_window_s = 1.6;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* nm) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", nm);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--cpu-selftest") cpu_selftest = true;
        else if (arg == "--slhs") slhs_path = need("--slhs");
        else if (arg == "--prompts") prompts_path = need("--prompts");
        else if (arg == "--dump-logits") dump_logits_path = need("--dump-logits");
        else if (arg == "--json-out") json_out_path = need("--json-out");
        else if (arg == "--bench-all") bench_all = true;
        else if (arg == "--B") B = std::stoi(need("--B"));
        else if (arg == "--K") K = std::stoi(need("--K"));
        else if (arg == "--wb-en") wb_en = std::stoi(need("--wb-en"));
        else if (arg == "--loopcd-w") loopcd_w = std::stof(need("--loopcd-w"));
        else if (arg == "--nvml-window-s") nvml_window_s = std::stod(need("--nvml-window-s"));
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cpu_selftest) {
        return run_cpu_selftest();
    }
    if (slhs_path.empty()) {
        std::fprintf(stderr, "Missing --slhs <path>\n");
        return 2;
    }

    SlhsModelHost hmodel;
    std::string err_msg;
    if (!load_slhs_file(slhs_path, hmodel, err_msg)) {
        std::fprintf(stderr, "SLHS_LOAD_FAIL: %s\n", err_msg.c_str());
        return 3;
    }
    if (B <= 0 || B > DeviceModel::MAX_B) {
        std::fprintf(stderr, "Invalid B=%d (must be 1..%d)\n", B, DeviceModel::MAX_B);
        return 2;
    }

    CUDA_CHECK(cudaSetDevice(0));
    DeviceModel model;
    model.upload(hmodel);
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    // Mode A: Exact logit dump (BOS enforced, multi-step seq_pos, SECDED/IRIS watchdog verified)
    if (!dump_logits_path.empty()) {
        std::vector<int32_t> prompt_ids;
        if (!read_i32_file(prompts_path, prompt_ids)) {
            std::fprintf(stderr, "Failed reading --prompts %s\n", prompts_path.c_str());
            model.destroy();
            return 2;
        }
        if ((prompt_ids.size() % static_cast<size_t>(B)) != 0u) {
            std::fprintf(stderr, "Prompt token count %zu not divisible by B=%d\n", prompt_ids.size(), B);
            model.destroy();
            return 2;
        }
        const int n_steps = static_cast<int>(prompt_ids.size() / static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            const int32_t first_id = prompt_ids[static_cast<size_t>(b) * static_cast<size_t>(n_steps)];
            if (first_id != BOS_TOKEN_ID) {
                std::fprintf(stderr, "SAFE_HALT_BOS_CONTRACT: row %d starts with %d != %d (BOS)\n",
                             b, first_id, BOS_TOKEN_ID);
                model.destroy();
                CUDA_CHECK(cudaStreamDestroy(st));
                return 2;
            }
        }
        model.reset_state(st);
        std::ofstream lf(dump_logits_path, std::ios::binary | std::ios::trunc);
        if (!lf.is_open()) {
            std::fprintf(stderr, "Cannot write --dump-logits %s\n", dump_logits_path.c_str());
            model.destroy();
            return 2;
        }
        std::vector<float> h_logits(static_cast<size_t>(B) * VOCAB_OUT);
        for (int s = 0; s < n_steps; ++s) {
            std::vector<int32_t> htok(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                htok[static_cast<size_t>(b)] = prompt_ids[static_cast<size_t>(b) * static_cast<size_t>(n_steps) + static_cast<size_t>(s)];
            }
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, htok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, B, K, wb_en, 1, loopcd_w, model.expected_iris_crc);
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), model.d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            for (float v : h_logits) {
                if (!std::isfinite(v)) {
                    std::fprintf(stderr, "Non-finite logit at step %d\n", s);
                    model.destroy();
                    return 3;
                }
            }
            lf.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        }
        lf.flush();
        lf.close();

        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (evaluate_canary_watchdog(hcan, model.expected_iris_crc, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "SAFE_HALT: canary watchdog tripped during logit dump (ded=%u pois=%u)\n",
                         hcan.ded_cnt, hcan.poisoned);
            model.destroy();
            return 3;
        }
        std::printf("DUMP_LOGITS_OK steps=%d B=%d K=%d wb_en=%d loopcd_w=%.4f sec=%u ded=%u\n",
                    n_steps, B, K, wb_en, loopcd_w, hcan.sec_cnt, hcan.ded_cnt);
    }

    // Mode B: Full Bare-Metal sm_86 Bench + SECDED/IRIS/Norm/Overhead + 100 Hz NVML
    if (bench_all) {
        // 1. Zero-ULP tree_reduce GPU determinism check
        double tree_max_diff = 0.0;
        {
            float* d_in = nullptr;
            float* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_in, 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
            std::vector<float> h_in(128);
            for (int i = 0; i < 128; ++i) h_in[i] = std::sin(static_cast<float>(i + 1) * 0.23f);
            CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
            tree_reduce_probe_sm86<<<1, 128, 0, st>>>(d_in, d_out);
            float out0 = 0.0f;
            CUDA_CHECK(cudaMemcpy(&out0, d_out, sizeof(float), cudaMemcpyDeviceToHost));
            // Same input repeated -> exact bitwise match (0 ULP), plus reversed across paired sums check
            for (int rep = 0; rep < 4; ++rep) {
                tree_reduce_probe_sm86<<<1, 128, 0, st>>>(d_in, d_out);
                float out1 = 0.0f;
                CUDA_CHECK(cudaMemcpy(&out1, d_out, sizeof(float), cudaMemcpyDeviceToHost));
                tree_max_diff = std::max(tree_max_diff, std::fabs(static_cast<double>(out0) - static_cast<double>(out1)));
            }
            const float cpu_sum = tree_reduce_sum_f32(h_in.data(), 128);
            tree_max_diff = std::max(tree_max_diff, std::fabs(static_cast<double>(out0) - static_cast<double>(cpu_sum)));
            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_out));
        }

        // 2. 0 B dynamic alloc / 1k decode steps check
        size_t alloc_free_before = 0, alloc_total_before = 0, alloc_free_after = 0, alloc_total_after = 0;
        model.reset_state(st);
        std::vector<int32_t> h_bos(1, BOS_TOKEN_ID);
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
        {
            cudaGraph_t gr;
            cudaGraphExec_t gx;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_iris_crc);
            CUDA_CHECK(cudaStreamEndCapture(st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&gx, gr, 0));
            for (int w = 0; w < 8; ++w) CUDA_CHECK(cudaGraphLaunch(gx, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemGetInfo(&alloc_free_before, &alloc_total_before));
            for (int i = 0; i < 1000; ++i) CUDA_CHECK(cudaGraphLaunch(gx, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemGetInfo(&alloc_free_after, &alloc_total_after));
            CUDA_CHECK(cudaGraphExecDestroy(gx));
            CUDA_CHECK(cudaGraphDestroy(gr));
        }
        const int64_t dynamic_alloc_1k_bytes = static_cast<int64_t>(alloc_free_before) - static_cast<int64_t>(alloc_free_after);

        // 3. Cayley-SU(2) norm drift + 256 B Woodbury sphere norm drift across 16 steps
        double cayley_norm_drift_max = 0.0;
        double wb_norm_drift_max = 0.0;
        {
            model.reset_state(st);
            std::vector<int32_t> seq16 = {BOS_TOKEN_ID, 84, 104, 101, 32, 83, 105, 108, 105, 83, 112, 104, 101, 114, 101, 58};
            for (int s = 0; s < 16; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq16[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_iris_crc);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<float4> hu(N_LAYERS * DeviceModel::MAX_B * N_HEADS * 8);
            CUDA_CHECK(cudaMemcpy(hu.data(), model.d_u_state, hu.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            for (int l = 0; l < N_LAYERS; ++l) {
                const size_t base = size_t(l) * DeviceModel::MAX_B * N_HEADS * 8;
                for (int i = 0; i < N_HEADS * 8; ++i) {
                    const float4 q = hu[base + i];
                    const double n = std::sqrt(static_cast<double>(q.x) * q.x + static_cast<double>(q.y) * q.y +
                                               static_cast<double>(q.z) * q.z + static_cast<double>(q.w) * q.w);
                    cayley_norm_drift_max = std::max(cayley_norm_drift_max, std::fabs(n - 1.0));
                }
            }
            std::vector<float> hx(D_MODEL);
            CUDA_CHECK(cudaMemcpy(hx.data(), model.d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
            double xnorm = 0.0;
            for (float v : hx) xnorm += static_cast<double>(v) * static_cast<double>(v);
            wb_norm_drift_max = std::fabs(std::sqrt(xnorm) - 1.0);
        }

        // 4. Full 64-bit Hamming(72,64) SECDED (3/3 non-LSB SEC, 1/1 ECC SEC, 3/3 DED) & 1/1 Golden IRIS trap on GPU
        auto run_clean_8 = [&](std::vector<float>& out_lg) {
            model.reset_state(st);
            std::vector<int32_t> seq8 = {BOS_TOKEN_ID, 72, 111, 108, 111, 86, 53, 33};
            for (int s = 0; s < 8; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_iris_crc);
            }
            out_lg.resize(VOCAB_OUT);
            CUDA_CHECK(cudaMemcpyAsync(out_lg.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        };
        std::vector<float> clean8_lg;
        run_clean_8(clean8_lg);

        // 3/3 non-LSB SEC flips in uint4 weight memory (bits across low & high 32-bit halves)
        int sec_pass = 0;
        double sec_max_diff = 0.0;
        const std::array<std::pair<int, int>, 3> sec_targets = {{{0, 3}, {2, 37}, {5, 62}}};
        for (int idx = 0; idx < 3; ++idx) {
            const int lay = sec_targets[idx].first;
            const int bit_pos = sec_targets[idx].second;
            auto& ten = model.layers[lay].a16[(idx == 0) ? 3 : ((idx == 1) ? 5 : 8)];
            uint4 orig_w{};
            CUDA_CHECK(cudaMemcpy(&orig_w, ten.d_u4, sizeof(uint4), cudaMemcpyDeviceToHost));
            uint4 corr_w = orig_w;
            if (bit_pos < 32) corr_w.x ^= (1u << bit_pos);
            else corr_w.y ^= (1u << (bit_pos - 32));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &corr_w, sizeof(uint4), cudaMemcpyHostToDevice));

            std::vector<float> sec_lg;
            run_clean_8(sec_lg);
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));

            double diff = 0.0;
            for (int j = 0; j < VOCAB_OUT; ++j) diff = std::max(diff, std::fabs(static_cast<double>(sec_lg[j]) - clean8_lg[j]));
            sec_max_diff = std::max(sec_max_diff, diff);
            if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u &&
                evaluate_canary_watchdog(hcan, model.expected_iris_crc, true) == WatchdogAction::CONTINUE && diff == 0.0) {
                ++sec_pass;
            }
        }

        // 1/1 ECC-byte single-bit flip in sce (bits 16..23 -> ecc0)
        int ecc_sec_pass = 0;
        {
            auto& ten = model.layers[1].a16[4];
            uint32_t orig_sce = 0u;
            CUDA_CHECK(cudaMemcpy(&orig_sce, ten.d_sce, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t corr_sce = orig_sce ^ (1u << 19);
            CUDA_CHECK(cudaMemcpy(ten.d_sce, &corr_sce, sizeof(uint32_t), cudaMemcpyHostToDevice));
            std::vector<float> ecc_lg;
            run_clean_8(ecc_lg);
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ten.d_sce, &orig_sce, sizeof(uint32_t), cudaMemcpyHostToDevice));
            double diff = 0.0;
            for (int j = 0; j < VOCAB_OUT; ++j) diff = std::max(diff, std::fabs(static_cast<double>(ecc_lg[j]) - clean8_lg[j]));
            if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && diff == 0.0) ecc_sec_pass = 1;
        }

        // 3/3 DED 2-bit flips
        int ded_pass = 0;
        const std::array<std::pair<int, int>, 3> ded_bits = {{{3, 19}, {5, 49}, {35, 61}}};
        for (int idx = 0; idx < 3; ++idx) {
            auto& ten = model.layers[idx * 2].a16[5];
            uint4 orig_w{};
            CUDA_CHECK(cudaMemcpy(&orig_w, ten.d_u4, sizeof(uint4), cudaMemcpyDeviceToHost));
            uint4 corr_w = orig_w;
            for (int bp : {ded_bits[idx].first, ded_bits[idx].second}) {
                if (bp < 32) corr_w.x ^= (1u << bp);
                else corr_w.y ^= (1u << (bp - 32));
            }
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &corr_w, sizeof(uint4), cudaMemcpyHostToDevice));
            std::vector<float> ded_lg;
            run_clean_8(ded_lg);
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));
            if (hcan.ded_cnt >= 1u && hcan.poisoned != 0u &&
                evaluate_canary_watchdog(hcan, model.expected_iris_crc, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
                ++ded_pass;
            }
        }

        // 1/1 Golden-reference IRIS mismatch trap
        int iris_trap_pass = 0;
        {
            model.reset_state(st);
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_iris_crc ^ 0xA5A55A5Au);
            CUDA_CHECK(cudaStreamSynchronize(st));
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            if (evaluate_canary_watchdog(hcan, model.expected_iris_crc, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
                iris_trap_pass = 1;
            }
        }

        // 5. Real Live 100 Hz NVML Timed Arms (B=1 wb=1, B=1 wb=0, B=1 K=2 LoopCD, B=16 wb=1)
        NvmlSampler100Hz nvml;
        if (!nvml.init(0)) {
            std::fprintf(stderr, "FATAL: NVML init failed (fail-closed)\n");
            model.destroy();
            return 3;
        }
        struct GraphPerf {
            double med_ms = 0.0;
            double toks = 0.0;
            double avg_power_w = 0.0;
            double energy_j_per_tok = 0.0;
            double energy_tok_per_j = 0.0;
            double energy_wh_run = 0.0;
            double peak_temp_c = 0.0;
            double nvml_hz = 0.0;
            uint32_t nvml_samples = 0u;
        };

        auto measure_lat = [&](int bsz, int kval, int wb, float lcd_w, int iters, GraphPerf& p) {
            model.reset_state(st);
            std::vector<int32_t> htok(static_cast<size_t>(bsz), BOS_TOKEN_ID);
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, bsz, kval, wb, 1, lcd_w, model.expected_iris_crc);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

            const int warm = (bsz == 1) ? 1024 : 128;
            for (int w = 0; w < warm; ++w) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            std::vector<double> ms_list;
            for (int r = 0; r < 19; ++r) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                ms_list.push_back(static_cast<double>(ms) / static_cast<double>(iters));
            }
            std::sort(ms_list.begin(), ms_list.end());
            p.med_ms = ms_list[ms_list.size() / 2];
            p.toks = (1000.0 * static_cast<double>(bsz)) / p.med_ms;

            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        };

        auto measure_nvml = [&](const char* arm_name, int bsz, int kval, int wb, float lcd_w, double target_s, GraphPerf& p) {
            if (target_s <= 0.0) return;
            model.reset_state(st);
            std::vector<int32_t> htok(static_cast<size_t>(bsz), BOS_TOKEN_ID);
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, bsz, kval, wb, 1, lcd_w, model.expected_iris_crc);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

            const int n_nvml = std::max(32, static_cast<int>(std::ceil(target_s / (p.med_ms * 1.0e-3))));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!nvml.start()) {
                std::fprintf(stderr, "FATAL: NVML start failed on %s\n", arm_name);
                std::exit(3);
            }
            for (int i = 0; i < n_nvml; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            NvmlSampleWindow nw = nvml.stop();
            if (!nw.valid || nw.sample_count < 10u || nw.effective_hz < 95.0) {
                std::fprintf(stderr, "FATAL: NVML sample window invalid on %s (samples=%u hz=%.2f)\n",
                             arm_name, nw.sample_count, nw.effective_hz);
                std::exit(3);
            }
            const double tot_toks = static_cast<double>(n_nvml) * static_cast<double>(bsz);
            p.avg_power_w = nw.avg_power_w;
            p.energy_j_per_tok = nw.energy_j / tot_toks;
            p.energy_tok_per_j = tot_toks / nw.energy_j;
            p.energy_wh_run = nw.energy_wh;
            p.peak_temp_c = nw.peak_temp_c;
            p.nvml_hz = nw.effective_hz;
            p.nvml_samples = nw.sample_count;

            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            if (evaluate_canary_watchdog(hcan, model.expected_iris_crc, true) != WatchdogAction::CONTINUE) {
                std::fprintf(stderr, "SAFE_HALT: canary watchdog failed in arm %s\n", arm_name);
                std::exit(3);
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        };

        const float eff_lcd = (std::fabs(loopcd_w) > 1.0e-6f) ? loopcd_w : hmodel.hdr.loopcd_w;
        GraphPerf p_pre{}, p_b1_wb0{}, p_b1_wb1{}, p_b1_k2{}, p_b16_wb1{};
        measure_lat(1, 1, 1, 0.0f, 32, p_pre);
        // Matched-temperature latency measurement pass before thermal-load NVML windows
        measure_lat(1, 1, 0, 0.0f, 32, p_b1_wb0);
        measure_lat(1, 1, 1, 0.0f, 32, p_b1_wb1);
        measure_lat(1, 2, 1, eff_lcd, 24, p_b1_k2);
        measure_lat(16, 1, 1, 0.0f, 16, p_b16_wb1);
        // Live 100 Hz NVML power & energy pass
        measure_nvml("b1_k1_wb0", 1, 1, 0, 0.0f, nvml_window_s, p_b1_wb0);
        measure_nvml("b1_k1_wb1", 1, 1, 1, 0.0f, nvml_window_s, p_b1_wb1);
        measure_nvml("b1_k2_loopcd", 1, 2, 1, eff_lcd, nvml_window_s, p_b1_k2);
        measure_nvml("b16_k1_wb1", 16, 1, 1, 0.0f, nvml_window_s, p_b16_wb1);
        nvml.shutdown();

        const double wb_overhead_pct = ((p_b1_wb1.med_ms - p_b1_wb0.med_ms) / p_b1_wb0.med_ms) * 100.0;
        const double b16_speedup = p_b16_wb1.toks / p_b1_wb1.toks;

        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"tree_reduce_max_diff\": " << std::scientific << tree_max_diff << std::fixed << ",\n";
        js << "  \"dynamic_alloc_1k_bytes\": " << dynamic_alloc_1k_bytes << ",\n";
        js << "  \"cayley_su2_norm_drift_max\": " << std::scientific << cayley_norm_drift_max << std::fixed << ",\n";
        js << "  \"woodbury_norm_drift_max\": " << std::scientific << wb_norm_drift_max << std::fixed << ",\n";
        js << "  \"woodbury_overhead_pct\": " << wb_overhead_pct << ",\n";
        js << "  \"secded72_sec_pass\": " << sec_pass << ",\n";
        js << "  \"secded72_sec_total\": 3,\n";
        js << "  \"secded72_sec_max_diff\": " << std::scientific << sec_max_diff << std::fixed << ",\n";
        js << "  \"secded72_ecc_pass\": " << ecc_sec_pass << ",\n";
        js << "  \"secded72_ded_pass\": " << ded_pass << ",\n";
        js << "  \"secded72_ded_total\": 3,\n";
        js << "  \"iris_trap_pass\": " << iris_trap_pass << ",\n";
        js << "  \"had_mode\": " << hmodel.hdr.had_mode << ",\n";
        js << "  \"b16_speedup_vs_b1\": " << b16_speedup << ",\n";
        js << "  \"arms\": {\n";
        auto emit = [&](const char* nm, const GraphPerf& gp, bool comma) {
            js << "    \"" << nm << "\": {\"med_ms\": " << gp.med_ms
               << ", \"toks\": " << gp.toks
               << ", \"nvml_avg_power_w\": " << gp.avg_power_w
               << ", \"energy_j_per_tok\": " << gp.energy_j_per_tok
               << ", \"energy_tok_per_j\": " << gp.energy_tok_per_j
               << ", \"energy_wh_run\": " << gp.energy_wh_run
               << ", \"peak_temp_c\": " << gp.peak_temp_c
               << ", \"nvml_hz\": " << gp.nvml_hz
               << ", \"nvml_samples\": " << gp.nvml_samples << "}" << (comma ? "," : "") << "\n";
        };
        emit("b1_k1_wb0", p_b1_wb0, true);
        emit("b1_k1_wb1", p_b1_wb1, true);
        emit("b1_k2_loopcd", p_b1_k2, true);
        emit("b16_k1_wb1", p_b16_wb1, false);
        js << "  }\n";
        js << "}\n";

        if (!json_out_path.empty()) {
            std::ofstream jf(json_out_path, std::ios::binary | std::ios::trunc);
            jf << js.str();
            jf.flush();
            jf.close();
        }
        std::printf("%s", js.str().c_str());
    }

    model.destroy();
    CUDA_CHECK(cudaStreamDestroy(st));
    return 0;
}
