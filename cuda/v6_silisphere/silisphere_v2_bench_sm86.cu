#include "silisphere_v2_arena.hpp"
#include "silisphere_v2_kernels_sm86.cu"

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
#include <tuple>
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

using namespace silisphere_v2;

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
    uint4* d_wb_a = nullptr;
    uint4* d_wb_b = nullptr;
    uint4* d_m2_b1 = nullptr;
    uint4* d_m2_b2 = nullptr;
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

    // Recurrent state buffers
    float* d_conv_ring = nullptr;
    int32_t* d_step_pos = nullptr;
    float* d_s_fast = nullptr;
    float4* d_u_state = nullptr;
    float* d_k_ring = nullptr;
    float* d_v_ring = nullptr;

    // Pre-allocated state rollback snapshot buffers
    float* d_snap_conv_ring = nullptr;
    int32_t* d_snap_step_pos = nullptr;
    float* d_snap_s_fast = nullptr;
    float4* d_snap_u_state = nullptr;
    float* d_snap_k_ring = nullptr;
    float* d_snap_v_ring = nullptr;
    IrisSegDesc* d_iris_segs = nullptr;
    int n_iris_segs = 0;

    // Scratch buffers
    int32_t* d_tok_ids = nullptr;
    float* d_x = nullptr;
    float* d_anchor = nullptr;
    float* d_mid_sum = nullptr;
    float* d_prev1 = nullptr;
    float* d_prev2 = nullptr;
    float* d_xin_l = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_ctrl = nullptr;
    float* d_ymem = nullptr;
    float* d_rgate = nullptr;
    float* d_mproj = nullptr;
    float* d_hgen = nullptr;
    float* d_wraw = nullptr;
    float4* d_pr_conj = nullptr;
    float* d_ycell = nullptr;
    float* d_cout = nullptr;
    float* d_xmid = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_act = nullptr;
    float* d_down = nullptr;
    float* d_hb = nullptr;
    float* d_hr = nullptr;
    float* d_logits = nullptr;
    int32_t* d_xq8_hi = nullptr;
    int32_t* d_xq8_lo = nullptr;
    float* d_xsc = nullptr;
    HoloSphereRazorCanary64* d_can = nullptr;

    uint32_t expected_iris_crc = 0u;
    uint32_t expected_step_iris_fmix32 = 0u;
    uint32_t expected_full_iris_fmix32 = 0u;
    size_t allocated_bytes = 0u;
    size_t freed_bytes = 0u;
    size_t alloc_count = 0u;
    size_t freed_count = 0u;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocated_bytes += count * sizeof(T);
        ++alloc_count;
        return p;
    }

    void upload(
        const SlhsModelHost& h,
        bool has_pinned_step = false,
        uint32_t pinned_step_iris = 0u,
        bool has_pinned_full = false,
        uint32_t pinned_full_iris = 0u
    ) {
        hdr = h.hdr;
        expected_iris_crc = h.hdr.iris_golden_crc32;
        expected_step_iris_fmix32 = h.expected_step_iris_fmix32;
        expected_full_iris_fmix32 = h.expected_full_iris_fmix32;
        if (has_pinned_step && expected_step_iris_fmix32 != pinned_step_iris) {
            std::fprintf(stderr, "SAFE_HALT: step IRIS mismatch file=0x%08x pinned=0x%08x\n",
                         expected_step_iris_fmix32, pinned_step_iris);
            std::exit(3);
        }
        if (has_pinned_full && expected_full_iris_fmix32 != pinned_full_iris) {
            std::fprintf(stderr, "SAFE_HALT: full IRIS mismatch file=0x%08x pinned=0x%08x\n",
                         expected_full_iris_fmix32, pinned_full_iris);
            std::exit(3);
        }

        d_conv_w = dev_alloc<float>(h.conv_w.size());
        CUDA_CHECK(cudaMemcpy(d_conv_w, h.conv_w.data(), h.conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        d_b1_u4 = dev_alloc<uint4>(1024);
        d_b2_u4 = dev_alloc<uint4>(512);
        d_b3_u4 = dev_alloc<uint4>(512);
        d_bias_f16 = dev_alloc<uint16_t>(VOCAB_OUT);
        CUDA_CHECK(cudaMemcpy(d_b1_u4, h.monarch_b1_f16.data(), h.monarch_b1_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b2_u4, h.monarch_b2_f16.data(), h.monarch_b2_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b3_u4, h.monarch_b3_f16.data(), h.monarch_b3_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias_f16, h.byte_bias_f16.data(), h.byte_bias_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        float wb_inv_all[N_LAYERS][64]{};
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
            dl.d_m2_b1 = dev_alloc<uint4>(1024);
            dl.d_m2_b2 = dev_alloc<uint4>(512);

            CUDA_CHECK(cudaMemcpy(dl.d_omega_scale, hl.omega_scale.data(), hl.omega_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_w_q_fast, hl.w_q_fast.data(), hl.w_q_fast.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_cell, hl.alpha_cell.data(), hl.alpha_cell.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_ring, hl.alpha_ring.data(), hl.alpha_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_alpha_mlp, hl.alpha_mlp.data(), hl.alpha_mlp.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_wb_a, hl.wb_a_f16.data(), hl.wb_a_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_wb_b, hl.wb_b_f16.data(), hl.wb_b_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_m2_b1, hl.m2_b1_f16.data(), hl.m2_b1_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_m2_b2, hl.m2_b2_f16.data(), hl.m2_b2_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            compute_woodbury_inv8_cpu(hl.wb_a_f16.data(), hl.wb_b_f16.data(), D_MODEL, hdr.wb_alpha, wb_inv_all[l]);

            for (int k = 0; k < A16_PER_LAYER; ++k) {
                const auto& ht = hl.a16[k];
                auto& dt = dl.a16[k];
                dt.out_dim = ht.out_dim;
                dt.in_dim = ht.in_dim;
                dt.d_u4 = dev_alloc<uint4>(ht.w_u64.size() / 2u);
                dt.d_sce = dev_alloc<uint32_t>(ht.w_sc_ecc.size());
                CUDA_CHECK(cudaMemcpy(dt.d_u4, ht.w_u64.data(), ht.w_u64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dt.d_sce, ht.w_sc_ecc.data(), ht.w_sc_ecc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
        }

        uint32_t meta[IRIS_META_WORDS]{};
        fill_iris_meta_words(hdr, meta);
        if (sili_upload_constants(&wb_inv_all[0][0], h.dca_weights.data(), h.layer_gamma.data(), meta) != 0) {
            std::fprintf(stderr, "CONSTANT_UPLOAD_FAILED\n");
            std::exit(2);
        }

        // Build full-arena IRIS descriptors starting immediately after globals (word offset 10423)
        std::vector<IrisSegDesc> segs;
        uint32_t off = static_cast<uint32_t>(IRIS_META_WORDS)
                     + static_cast<uint32_t>(D_MODEL * CONV_K)
                     + 4096u + 2048u + 2048u + 128u + static_cast<uint32_t>(N_LAYERS * 4) + static_cast<uint32_t>(N_LAYERS);
        auto push_seg = [&](const void* ptr, uint32_t nw) {
            segs.push_back(IrisSegDesc{reinterpret_cast<const uint32_t*>(ptr), nw, off});
            off += nw;
        };
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& dl = layers[l];
            push_seg(dl.d_omega_scale, N_SPINORS);
            push_seg(dl.d_w_q_fast, N_HEADS * 32u * 32u);
            push_seg(dl.d_alpha_cell, D_MODEL);
            push_seg(dl.d_alpha_ring, D_MODEL);
            push_seg(dl.d_alpha_mlp, D_MODEL);
            push_seg(dl.d_wb_a, D_MODEL * WB_RANK / 2u);
            push_seg(dl.d_wb_b, D_MODEL * WB_RANK / 2u);
            push_seg(dl.d_m2_b1, (16u * 16u * 32u) / 2u);
            push_seg(dl.d_m2_b2, (16u * 16u * 16u) / 2u);
            for (int k = 0; k < A16_PER_LAYER; ++k) {
                const auto& dt = dl.a16[k];
                const uint32_t u32_w = static_cast<uint32_t>(dt.out_dim) * static_cast<uint32_t>(dt.in_dim / 16) * 2u;
                const uint32_t u32_s = static_cast<uint32_t>(dt.out_dim) * static_cast<uint32_t>(dt.in_dim / 32);
                push_seg(dt.d_u4, u32_w);
                push_seg(dt.d_sce, u32_s);
            }
        }
        n_iris_segs = static_cast<int>(segs.size());
        d_iris_segs = dev_alloc<IrisSegDesc>(segs.size());
        CUDA_CHECK(cudaMemcpy(d_iris_segs, segs.data(), segs.size() * sizeof(IrisSegDesc), cudaMemcpyHostToDevice));

        d_conv_ring = dev_alloc<float>(MAX_B * CONV_K * D_MODEL);
        d_step_pos = dev_alloc<int32_t>(MAX_B);
        d_s_fast = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * 1024);
        d_u_state = dev_alloc<float4>(N_LAYERS * MAX_B * N_HEADS * 8);
        d_k_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);
        d_v_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);

        d_snap_conv_ring = dev_alloc<float>(MAX_B * CONV_K * D_MODEL);
        d_snap_step_pos = dev_alloc<int32_t>(MAX_B);
        d_snap_s_fast = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * 1024);
        d_snap_u_state = dev_alloc<float4>(N_LAYERS * MAX_B * N_HEADS * 8);
        d_snap_k_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);
        d_snap_v_ring = dev_alloc<float>(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);

        d_tok_ids = dev_alloc<int32_t>(MAX_B);
        d_x = dev_alloc<float>(MAX_B * D_MODEL);
        d_anchor = dev_alloc<float>(MAX_B * D_MODEL);
        d_mid_sum = dev_alloc<float>(MAX_B * D_MODEL);
        d_prev1 = dev_alloc<float>(MAX_B * D_MODEL);
        d_prev2 = dev_alloc<float>(MAX_B * D_MODEL);
        d_xin_l = dev_alloc<float>(MAX_B * D_MODEL);
        d_q = dev_alloc<float>(MAX_B * D_MODEL);
        d_k = dev_alloc<float>(MAX_B * D_MODEL);
        d_ctrl = dev_alloc<float>(MAX_B * 48);
        d_ymem = dev_alloc<float>(MAX_B * D_MODEL);
        d_rgate = dev_alloc<float>(MAX_B * N_HEADS);
        d_mproj = dev_alloc<float>(MAX_B * D_MODEL);
        d_hgen = dev_alloc<float>(MAX_B * D_MODEL);
        d_wraw = dev_alloc<float>(MAX_B * 384);
        d_pr_conj = dev_alloc<float4>(MAX_B * N_SPINORS);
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
        d_xq8_hi = dev_alloc<int32_t>((D_FF / 32) * MAX_B * 8);
        d_xq8_lo = dev_alloc<int32_t>((D_FF / 32) * MAX_B * 8);
        d_xsc = dev_alloc<float>((D_FF / 32) * MAX_B);
        d_can = dev_alloc<HoloSphereRazorCanary64>(1);
    }

    static int sili_upload_constants(const float* wb_inv, const float* dca_w, const float* gam, const uint32_t* meta) {
        return silisphere_v2_upload_constants(wb_inv, dca_w, gam, meta);
    }

    void snapshot_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemcpyAsync(d_snap_conv_ring, d_conv_ring, size_t(MAX_B) * CONV_K * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_step_pos, d_step_pos, size_t(MAX_B) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_s_fast, d_s_fast, size_t(N_LAYERS) * MAX_B * N_HEADS * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_u_state, d_u_state, size_t(N_LAYERS) * MAX_B * N_HEADS * 8 * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_k_ring, d_k_ring, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_v_ring, d_v_ring, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }

    void rollback_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_ring, d_snap_conv_ring, size_t(MAX_B) * CONV_K * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_step_pos, d_snap_step_pos, size_t(MAX_B) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_s_fast, d_snap_s_fast, size_t(N_LAYERS) * MAX_B * N_HEADS * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_u_state, d_snap_u_state, size_t(N_LAYERS) * MAX_B * N_HEADS * 8 * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_k_ring, d_snap_k_ring, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_v_ring, d_snap_v_ring, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }

    void reset_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemsetAsync(d_conv_ring, 0, size_t(MAX_B) * CONV_K * D_MODEL * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_step_pos, 0, size_t(MAX_B) * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_s_fast, 0, size_t(N_LAYERS) * MAX_B * N_HEADS * 1024 * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_k_ring, 0, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(d_v_ring, 0, size_t(N_LAYERS) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), st));
        std::vector<float4> u_id(N_LAYERS * MAX_B * N_HEADS * 8, make_float4(1.0f, 0.0f, 0.0f, 0.0f));
        CUDA_CHECK(cudaMemcpyAsync(d_u_state, u_id.data(), u_id.size() * sizeof(float4), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_can, 0, sizeof(HoloSphereRazorCanary64), st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    void emit_block(cudaStream_t st, int l, int B, int wb_en, const float* x_in_ptr, float* x_out_ptr) {
        const auto& dl = layers[l];
        const int had = static_cast<int>(hdr.had_mode);
        const uint32_t dmask = hdr.d16_sign_mask;
        const size_t sf_off = size_t(l) * MAX_B * N_HEADS * 1024;
        const size_t u_off = size_t(l) * MAX_B * N_HEADS * 8;
        const size_t r_off = size_t(l) * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM;

        if (B == 1) {
            a16_qkc_b1_secded72_sm86<<<(512 + 512 + 48 + 7) / 8, 128, 0, st>>>(
                x_in_ptr,
                dl.a16[0].d_u4, dl.a16[0].d_sce, d_q, 512,
                dl.a16[1].d_u4, dl.a16[1].d_sce, d_k, 512,
                dl.a16[2].d_u4, dl.a16[2].d_sce, d_ctrl, 48,
                d_can, D_MODEL, had, dmask
            );
            vring_step_sm86<<<1, 512, 0, st>>>(
                x_in_ptr, d_q, d_k, d_ctrl,
                d_k_ring + r_off, d_v_ring + r_off, d_ymem, d_rgate, d_step_pos, 1
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_ymem, dl.a16[3].d_u4, dl.a16[3].d_sce, d_mproj, d_can, 512, 512, had, dmask
            );
            vring_mix_sm86<<<1, 512, 0, st>>>(x_in_ptr, d_mproj, d_rgate, dl.d_alpha_ring, d_hgen, 1);
            a16_gemv_b1_secded72_sm86<<<384 / 8, 128, 0, st>>>(
                d_hgen, dl.a16[4].d_u4, dl.a16[4].d_sce, d_wraw, d_can, 384, 512, had, dmask
            );
            monarch2_clifford_rotor_sm86<<<1, 256, 0, st>>>(
                d_hgen, dl.d_m2_b1, dl.d_m2_b2, d_pr_conj, 1
            );
            cayley_sfast_step_v6_sm86<<<dim3(N_HEADS, 1), 128, 0, st>>>(
                d_hgen, d_wraw, dl.d_omega_scale, d_pr_conj, dl.d_w_q_fast,
                d_s_fast + sf_off, d_u_state + u_off, d_ycell, l, hdr.s_eta, 1
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_ycell, dl.a16[5].d_u4, dl.a16[5].d_sce, d_cout, d_can, 512, 512, had, dmask
            );
            sphere_resid_wb_sm86<<<1, 128, 0, st>>>(
                d_hgen, d_cout, dl.d_alpha_cell, nullptr, nullptr, d_xmid, 0.0f, l, 0, 1
            );
            a16_swiglu_b1_secded72_sm86<<<800 / 8, 128, 0, st>>>(
                d_xmid, dl.a16[6].d_u4, dl.a16[6].d_sce,
                dl.a16[7].d_u4, dl.a16[7].d_sce, d_act, d_can, 800, 512, had, dmask
            );
            a16_gemv_b1_secded72_sm86<<<512 / 8, 128, 0, st>>>(
                d_act, dl.a16[8].d_u4, dl.a16[8].d_sce, d_down, d_can, 512, 800, had, dmask
            );
            sphere_resid_wb_sm86<<<1, 128, 0, st>>>(
                d_xmid, d_down, dl.d_alpha_mlp, dl.d_wb_a, dl.d_wb_b, x_out_ptr, hdr.wb_alpha, l, wb_en, 1
            );
        } else {
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(x_in_ptr, d_xq8_hi, d_xq8_lo, d_xsc, B, 512, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<512 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[0].d_u4, dl.a16[0].d_sce, d_q, d_can, B, 512, 512, had);
            a16_gemm_b16_imma_secded72_sm86<<<512 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[1].d_u4, dl.a16[1].d_sce, d_k, d_can, B, 512, 512, had);
            a16_gemm_b16_imma_secded72_sm86<<<48 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[2].d_u4, dl.a16[2].d_sce, d_ctrl, d_can, B, 48, 512, had);
            vring_step_sm86<<<B, 512, 0, st>>>(
                x_in_ptr, d_q, d_k, d_ctrl,
                d_k_ring + r_off, d_v_ring + r_off, d_ymem, d_rgate, d_step_pos, B
            );
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(d_ymem, d_xq8_hi, d_xq8_lo, d_xsc, B, 512, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<512 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[3].d_u4, dl.a16[3].d_sce, d_mproj, d_can, B, 512, 512, had);
            vring_mix_sm86<<<B, 512, 0, st>>>(x_in_ptr, d_mproj, d_rgate, dl.d_alpha_ring, d_hgen, B);
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(d_hgen, d_xq8_hi, d_xq8_lo, d_xsc, B, 512, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<384 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[4].d_u4, dl.a16[4].d_sce, d_wraw, d_can, B, 384, 512, had);
            monarch2_clifford_rotor_sm86<<<B, 256, 0, st>>>(
                d_hgen, dl.d_m2_b1, dl.d_m2_b2, d_pr_conj, B
            );
            cayley_sfast_step_v6_sm86<<<dim3(N_HEADS, B), 128, 0, st>>>(
                d_hgen, d_wraw, dl.d_omega_scale, d_pr_conj, dl.d_w_q_fast,
                d_s_fast + sf_off, d_u_state + u_off, d_ycell, l, hdr.s_eta, B
            );
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(d_ycell, d_xq8_hi, d_xq8_lo, d_xsc, B, 512, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<512 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[5].d_u4, dl.a16[5].d_sce, d_cout, d_can, B, 512, 512, had);
            sphere_resid_wb_sm86<<<B, 128, 0, st>>>(d_hgen, d_cout, dl.d_alpha_cell, nullptr, nullptr, d_xmid, 0.0f, l, 0, B);
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(d_xmid, d_xq8_hi, d_xq8_lo, d_xsc, B, 512, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<800 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[6].d_u4, dl.a16[6].d_sce, d_gate, d_can, B, 800, 512, had);
            a16_gemm_b16_imma_secded72_sm86<<<800 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[7].d_u4, dl.a16[7].d_sce, d_up, d_can, B, 800, 512, had);
            swiglu_act_batch_sm86<<<(B * 800 + 127) / 128, 128, 0, st>>>(d_gate, d_up, d_act, B * 800);
            prequant_hrot_batch_imma_sm86<<<B, 128, 0, st>>>(d_act, d_xq8_hi, d_xq8_lo, d_xsc, B, 800, had, dmask);
            a16_gemm_b16_imma_secded72_sm86<<<512 / 16, 128, 0, st>>>(d_xq8_hi, d_xq8_lo, d_xsc, dl.a16[8].d_u4, dl.a16[8].d_sce, d_down, d_can, B, 512, 800, had);
            sphere_resid_wb_sm86<<<B, 128, 0, st>>>(d_xmid, d_down, dl.d_alpha_mlp, dl.d_wb_a, dl.d_wb_b, x_out_ptr, hdr.wb_alpha, l, wb_en, B);
        }
    }

    void emit_step(cudaStream_t st, int B, int K, int wb_en, int advance_pos, float loopcd_w, uint32_t iris_digest_in, int full_iris_mode = 0) {
        inject_byteconv4_sm86<<<B, 512, 0, st>>>(
            d_tok_ids, d_conv_w, d_conv_ring, d_step_pos, d_x, d_can,
            reinterpret_cast<const uint32_t*>(d_b1_u4),
            reinterpret_cast<const uint32_t*>(d_b2_u4),
            reinterpret_cast<const uint32_t*>(d_b3_u4),
            reinterpret_cast<const uint32_t*>(d_bias_f16),
            d_iris_segs, n_iris_segs, iris_digest_in, B, advance_pos, full_iris_mode
        );
        // 2-DCA k=2 slot init: anchor = d_x, mid_sum = 0, prev1 = d_x, prev2 = d_x
        const size_t x_bytes = size_t(B) * D_MODEL * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, d_x, x_bytes, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_mid_sum, 0, x_bytes, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prev1, d_x, x_bytes, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prev2, d_x, x_bytes, cudaMemcpyDeviceToDevice, st));

        emit_block(st, 0, B, wb_en, d_x, d_x);
        dca_update_slots_sm86<<<B, 128, 0, st>>>(d_mid_sum, d_prev1, d_prev2, d_x, 0, B);

        for (int l = 1; l < N_LAYERS - 1; ++l) {
            dca_route_layer_sm86<<<B, 128, 0, st>>>(d_anchor, d_mid_sum, d_prev1, d_prev2, d_xin_l, l, B);
            emit_block(st, l, B, wb_en, d_xin_l, d_x);
            dca_update_slots_sm86<<<B, 128, 0, st>>>(d_mid_sum, d_prev1, d_prev2, d_x, (l >= 2) ? 1 : 0, B);
        }

        const int l_last = N_LAYERS - 1;
        dca_route_layer_sm86<<<B, 128, 0, st>>>(d_anchor, d_mid_sum, d_prev1, d_prev2, d_xin_l, l_last, B);
        if (K <= 1) {
            emit_block(st, l_last, B, wb_en, d_xin_l, d_x);
        } else {
            emit_block(st, l_last, B, wb_en, d_xin_l, d_hb);
            emit_block(st, l_last, B, wb_en, d_hb, d_hr);
            loopcd_hidden_guard_sm86<<<B, 128, 0, st>>>(d_hb, d_hr, d_x, loopcd_w, hdr.goodfire_rms_thresh, B);
        }
        monarch3_fwht_head_sm86<<<B, 512, 0, st>>>(
            d_x, d_b1_u4, d_b2_u4, d_b3_u4, reinterpret_cast<const __half*>(d_bias_f16), d_can, d_logits, B
        );
    }

    void destroy() {
        auto cf_b = [&](auto*& p, size_t nbytes) { if (p) { cudaFree(p); p = nullptr; freed_bytes += nbytes; ++freed_count; } };
        cf_b(d_conv_w, size_t(D_MODEL * CONV_K) * sizeof(float));
        cf_b(d_b1_u4, 1024u * sizeof(uint4));
        cf_b(d_b2_u4, 512u * sizeof(uint4));
        cf_b(d_b3_u4, 512u * sizeof(uint4));
        cf_b(d_bias_f16, size_t(VOCAB_OUT) * sizeof(uint16_t));
        for (auto& dl : layers) {
            cf_b(dl.d_omega_scale, size_t(N_SPINORS) * sizeof(float));
            cf_b(dl.d_w_q_fast, size_t(N_HEADS * 32 * 32) * sizeof(float));
            cf_b(dl.d_alpha_cell, size_t(D_MODEL) * sizeof(float));
            cf_b(dl.d_alpha_ring, size_t(D_MODEL) * sizeof(float));
            cf_b(dl.d_alpha_mlp, size_t(D_MODEL) * sizeof(float));
            cf_b(dl.d_wb_a, 256u * sizeof(uint4));
            cf_b(dl.d_wb_b, 256u * sizeof(uint4));
            cf_b(dl.d_m2_b1, 1024u * sizeof(uint4));
            cf_b(dl.d_m2_b2, 512u * sizeof(uint4));
            for (auto& ten : dl.a16) {
                const size_t n_u4 = size_t(ten.out_dim) * size_t(ten.in_dim / 16) / 2u;
                const size_t n_sce = size_t(ten.out_dim) * size_t(ten.in_dim / 32);
                cf_b(ten.d_u4, n_u4 * sizeof(uint4));
                cf_b(ten.d_sce, n_sce * sizeof(uint32_t));
            }
        }
        cf_b(d_conv_ring, size_t(MAX_B * CONV_K * D_MODEL) * sizeof(float));
        cf_b(d_step_pos, size_t(MAX_B) * sizeof(int32_t));
        cf_b(d_s_fast, size_t(N_LAYERS * MAX_B * N_HEADS * 1024) * sizeof(float));
        cf_b(d_u_state, size_t(N_LAYERS * MAX_B * N_HEADS * 8) * sizeof(float4));
        cf_b(d_k_ring, size_t(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM) * sizeof(float));
        cf_b(d_v_ring, size_t(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM) * sizeof(float));
        cf_b(d_snap_conv_ring, size_t(MAX_B * CONV_K * D_MODEL) * sizeof(float));
        cf_b(d_snap_step_pos, size_t(MAX_B) * sizeof(int32_t));
        cf_b(d_snap_s_fast, size_t(N_LAYERS * MAX_B * N_HEADS * 1024) * sizeof(float));
        cf_b(d_snap_u_state, size_t(N_LAYERS * MAX_B * N_HEADS * 8) * sizeof(float4));
        cf_b(d_snap_k_ring, size_t(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM) * sizeof(float));
        cf_b(d_snap_v_ring, size_t(N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM) * sizeof(float));
        cf_b(d_iris_segs, size_t(n_iris_segs) * sizeof(IrisSegDesc));
        cf_b(d_tok_ids, size_t(MAX_B) * sizeof(int32_t));
        cf_b(d_x, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_anchor, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_mid_sum, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_prev1, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_prev2, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_xin_l, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_q, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_k, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_ctrl, size_t(MAX_B * 48) * sizeof(float));
        cf_b(d_ymem, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_rgate, size_t(MAX_B * N_HEADS) * sizeof(float));
        cf_b(d_mproj, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_hgen, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_wraw, size_t(MAX_B * 384) * sizeof(float));
        cf_b(d_pr_conj, size_t(MAX_B * N_SPINORS) * sizeof(float4));
        cf_b(d_ycell, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_cout, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_xmid, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_gate, size_t(MAX_B * D_FF) * sizeof(float));
        cf_b(d_up, size_t(MAX_B * D_FF) * sizeof(float));
        cf_b(d_act, size_t(MAX_B * D_FF) * sizeof(float));
        cf_b(d_down, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_hb, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_hr, size_t(MAX_B * D_MODEL) * sizeof(float));
        cf_b(d_logits, size_t(MAX_B * VOCAB_OUT) * sizeof(float));
        cf_b(d_xq8_hi, size_t((D_FF / 32) * MAX_B * 8) * sizeof(int32_t));
        cf_b(d_xq8_lo, size_t((D_FF / 32) * MAX_B * 8) * sizeof(int32_t));
        cf_b(d_xsc, size_t((D_FF / 32) * MAX_B) * sizeof(float));
        cf_b(d_can, sizeof(HoloSphereRazorCanary64));
    }
};

struct GraphPerf {
    double med_ms = 0.0;
    double std_ms = 0.0;
    double iqr_ms = 0.0;
    double toks = 0.0;
    double avg_power_w = 0.0;
    double min_power_w = 0.0;
    double peak_power_w = 0.0;
    double energy_j_per_tok = 0.0;
    double energy_tok_per_j = 0.0;
    double energy_wh_run = 0.0;
    double temp_mean_c = 0.0;
    double peak_temp_c = 0.0;
    double nvml_hz = 0.0;
    uint32_t nvml_samples = 0u;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    bool telemetry_complete = false;
};

void summarize_ms(std::vector<double> vals, int B, GraphPerf& out) {
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    out.med_ms = (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
    const double q25 = vals[n / 4u];
    const double q75 = vals[(3u * n) / 4u];
    out.iqr_ms = q75 - q25;
    double mean = 0.0;
    for (double v : vals) mean += v;
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (double v : vals) var += (v - mean) * (v - mean);
    out.std_ms = (n > 1u) ? std::sqrt(var / static_cast<double>(n - 1u)) : 0.0;
    out.toks = (static_cast<double>(B) * 1000.0) / out.med_ms;
}

bool parse_hex_u32(const std::string& s, uint32_t& out) {
    try {
        size_t pos = 0;
        unsigned long v = std::stoul(s, &pos, 0);
        if (pos != s.size() || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_int_range(const std::string& s, int lo, int hi, int& out) {
    try {
        size_t pos = 0;
        const long v = std::stol(s, &pos, 10);
        if (pos != s.size() || v < static_cast<long>(lo) || v > static_cast<long>(hi)) return false;
        out = static_cast<int>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_float_finite(const std::string& s, float& out) {
    try {
        size_t pos = 0;
        const float v = std::stof(s, &pos);
        if (pos != s.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double_range(const std::string& s, double lo, double hi, double& out) {
    try {
        size_t pos = 0;
        const double v = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(v) || v < lo || v > hi) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string slhs_path;
    std::string prompts_path;
    std::string dump_logits_path;
    std::string json_out_path;
    int B = 1, K = 1, wb_en = 1;
    float loopcd_w = 0.0f;
    double nvml_window_s = 1.6;
    bool bench_all = false;
    bool cpu_selftest = false;
    bool has_pinned_step = false;
    uint32_t pinned_step_iris = 0u;
    bool has_pinned_full = false;
    uint32_t pinned_full_iris = 0u;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", f);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--cpu-selftest") cpu_selftest = true;
        else if (arg == "--slhs") slhs_path = need("--slhs");
        else if (arg == "--prompts") prompts_path = need("--prompts");
        else if (arg == "--dump-logits") dump_logits_path = need("--dump-logits");
        else if (arg == "--out-json") json_out_path = need("--out-json");
        else if (arg == "--B") {
            if (!parse_int_range(need("--B"), 1, DeviceModel::MAX_B, B)) {
                std::fprintf(stderr, "INVALID_ARG_B: must be in [1, %d]\n", DeviceModel::MAX_B);
                return 2;
            }
        } else if (arg == "--K") {
            if (!parse_int_range(need("--K"), 1, 2, K)) {
                std::fprintf(stderr, "INVALID_ARG_K: must be 1 or 2\n");
                return 2;
            }
        } else if (arg == "--wb-en") {
            if (!parse_int_range(need("--wb-en"), 0, 1, wb_en)) {
                std::fprintf(stderr, "INVALID_ARG_WB_EN: must be 0 or 1\n");
                return 2;
            }
        } else if (arg == "--loopcd-w") {
            if (!parse_float_finite(need("--loopcd-w"), loopcd_w)) {
                std::fprintf(stderr, "INVALID_ARG_LOOPCD_W: must be finite\n");
                return 2;
            }
        } else if (arg == "--nvml-window-s") {
            if (!parse_double_range(need("--nvml-window-s"), 0.2, 60.0, nvml_window_s)) {
                std::fprintf(stderr, "INVALID_ARG_NVML_WINDOW_S: must be in [0.2, 60.0]\n");
                return 2;
            }
        }
        else if (arg == "--bench-all") bench_all = true;
        else if (arg == "--golden-step-iris") {
            has_pinned_step = parse_hex_u32(need("--golden-step-iris"), pinned_step_iris);
            if (!has_pinned_step) return 2;
        } else if (arg == "--golden-full-iris") {
            has_pinned_full = parse_hex_u32(need("--golden-full-iris"), pinned_full_iris);
            if (!has_pinned_full) return 2;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cpu_selftest) {
        return run_arena_cpu_selftest();
    }

    if (slhs_path.empty()) {
        std::fprintf(stderr, "Usage: %s --slhs <file> [--prompts <bin> --dump-logits <bin>] [--bench-all] [--cpu-selftest]\n", argv[0]);
        return 2;
    }

    SlhsModelHost hmodel;
    std::string err;
    if (!load_slhs_file(slhs_path, hmodel, err)) {
        std::fprintf(stderr, "SAFE_HALT_LOAD_SLHS: %s\n", err.c_str());
        return 2;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t st{};
    CUDA_CHECK(cudaStreamCreate(&st));
    size_t free_pre_upload = 0u, tot_pre_upload = 0u;
    CUDA_CHECK(cudaMemGetInfo(&free_pre_upload, &tot_pre_upload));
    DeviceModel model;
    model.upload(hmodel, has_pinned_step, pinned_step_iris, has_pinned_full, pinned_full_iris);

    if (!prompts_path.empty() && !dump_logits_path.empty()) {
        std::vector<uint8_t> pbytes;
        if (!read_regular_file_safe(prompts_path, pbytes, 16ULL * 1024ULL * 1024ULL) ||
            pbytes.empty() || (pbytes.size() % (size_t(B) * sizeof(int32_t))) != 0u) {
            std::fprintf(stderr, "BAD_PROMPTS_FILE\n");
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 2;
        }
        const int n_steps = static_cast<int>(pbytes.size() / (size_t(B) * sizeof(int32_t)));
        std::vector<int32_t> tok_ids(size_t(B) * n_steps);
        std::memcpy(tok_ids.data(), pbytes.data(), pbytes.size());
        int bad_b = 0, bad_s = 0;
        int32_t bad_tok = 0;
        const int vc = validate_batch_prompt_contract(tok_ids.data(), B, n_steps, bad_b, bad_s, bad_tok);
        if (vc == 1) {
            std::fprintf(stderr, "BOS_CONTRACT_VIOLATION b=%d s=%d tok=%d\n", bad_b, bad_s, bad_tok);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 2;
        }
        if (vc == 2) {
            std::fprintf(stderr, "TOKEN_OOB_VIOLATION b=%d s=%d tok=%d\n", bad_b, bad_s, bad_tok);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 2;
        }

        model.reset_state(st);
        std::vector<float> all_logits(size_t(n_steps) * size_t(B) * VOCAB_OUT);
        std::vector<int32_t> step_toks(B);
        for (int s = 0; s < n_steps; ++s) {
            for (int b = 0; b < B; ++b) step_toks[b] = tok_ids[size_t(b) * n_steps + s];
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, step_toks.data(), size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, B, K, wb_en, 1, loopcd_w, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaMemcpyAsync(
                all_logits.data() + size_t(s) * size_t(B) * VOCAB_OUT,
                model.d_logits,
                size_t(B) * VOCAB_OUT * sizeof(float),
                cudaMemcpyDeviceToHost,
                st
            ));
        }
        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpyAsync(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "SAFE_HALT_WATCHDOG ded=%u poisoned=%u iris=0x%08x\n",
                         hcan.ded_cnt, hcan.poisoned, hcan.iris_runtime_digest_u32);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 3;
        }
        std::ofstream of(dump_logits_path, std::ios::binary | std::ios::trunc);
        of.write(reinterpret_cast<const char*>(all_logits.data()), static_cast<std::streamsize>(all_logits.size() * sizeof(float)));
        of.flush();
        of.close();
        std::printf("DUMP_LOGITS_OK steps=%d B=%d K=%d wb_en=%d loopcd_w=%.4f sec=%u ded=%u\n",
                    n_steps, B, K, wb_en, loopcd_w, hcan.sec_cnt, hcan.ded_cnt);
    }

    if (bench_all) {
        // 1. 0-ULP tree_reduce parity
        std::vector<float> h_red(128);
        for (int i = 0; i < 128; ++i) h_red[i] = std::sin(0.17f * (i + 1)) * 0.5f;
        float* d_in128 = nullptr;
        float* d_out1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in128, 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out1, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in128, h_red.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        double tree_max_diff = 0.0;
        float prev_s = 0.0f;
        for (int r = 0; r < 10; ++r) {
            tree_reduce_probe_sm86<<<1, 128, 0, st>>>(d_in128, d_out1);
            float out_s = 0.0f;
            CUDA_CHECK(cudaMemcpy(&out_s, d_out1, sizeof(float), cudaMemcpyDeviceToHost));
            if (r == 0) prev_s = out_s;
            else tree_max_diff = std::max(tree_max_diff, std::fabs(static_cast<double>(out_s) - prev_s));
        }
        CUDA_CHECK(cudaFree(d_in128));
        CUDA_CHECK(cudaFree(d_out1));

        // 2. Cayley & Woodbury norm drift + 0 B dynamic alloc over 1k graph launches
        model.reset_state(st);
        std::vector<int32_t> h_bos(1, BOS_TOKEN_ID);
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaGraph_t gr_1k;
        cudaGraphExec_t gx_1k;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
        CUDA_CHECK(cudaStreamEndCapture(st, &gr_1k));
        CUDA_CHECK(cudaGraphInstantiate(&gx_1k, gr_1k, 0));

        for (int w = 0; w < 16; ++w) CUDA_CHECK(cudaGraphLaunch(gx_1k, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0, &tot0));
        double cayley_norm_drift_max = 0.0;
        double wb_norm_drift_max = 0.0;
        for (int s = 0; s < 1000; ++s) {
            CUDA_CHECK(cudaGraphLaunch(gx_1k, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemGetInfo(&free1, &tot1));
        const int64_t dynamic_alloc_1k_bytes = std::max<int64_t>(0, static_cast<int64_t>(free0) - static_cast<int64_t>(free1));

        std::vector<float4> h_u(N_LAYERS * DeviceModel::MAX_B * N_HEADS * 8);
        CUDA_CHECK(cudaMemcpy(h_u.data(), model.d_u_state, h_u.size() * sizeof(float4), cudaMemcpyDeviceToHost));
        for (const auto& q : h_u) {
            const double n = std::sqrt(double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z + double(q.w) * q.w);
            cayley_norm_drift_max = std::max(cayley_norm_drift_max, std::fabs(n - 1.0));
        }
        std::vector<float> h_xout(D_MODEL);
        CUDA_CHECK(cudaMemcpy(h_xout.data(), model.d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
        double x_n2 = 0.0;
        for (float v : h_xout) x_n2 += double(v) * v;
        wb_norm_drift_max = std::fabs(std::sqrt(x_n2) - 1.0);
        CUDA_CHECK(cudaGraphExecDestroy(gx_1k));
        CUDA_CHECK(cudaGraphDestroy(gr_1k));

        // 3. SECDED72 B=1 (3/3), B=16 (4/4), ECC (1/1), DED (3/3), IRIS (3/3), BOS/OOB
        const std::array<int32_t, 8> seq8 = {BOS_TOKEN_ID, 84, 104, 101, 32, 83, 105, 108};
        auto run_clean_8 = [&](std::vector<float>& out_lg) {
            model.reset_state(st);
            for (int s = 0; s < 8; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            }
            out_lg.resize(VOCAB_OUT);
            CUDA_CHECK(cudaMemcpyAsync(out_lg.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        };
        std::vector<float> clean8_lg;
        run_clean_8(clean8_lg);

        int sec_pass = 0;
        double sec_max_diff = 0.0;
        const std::array<std::tuple<int, int, int>, 3> b1_targets = {
            std::make_tuple(0, 0, 5),
            std::make_tuple(2, 4, 37),
            std::make_tuple(4, 7, 58)
        };
        for (int idx = 0; idx < 3; ++idx) {
            auto& ten = model.layers[std::get<0>(b1_targets[idx])].a16[std::get<1>(b1_targets[idx])];
            const int bit_pos = std::get<2>(b1_targets[idx]);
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
            if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u && diff == 0.0) ++sec_pass;
        }

        auto run_clean_b16_8 = [&](std::vector<float>& out_lg) {
            model.reset_state(st);
            std::vector<int32_t> htok(16);
            for (int s = 0; s < 8; ++s) {
                for (int b = 0; b < 16; ++b) htok[b] = (s == 0) ? BOS_TOKEN_ID : ((seq8[s] + b * 7) & 0xFF);
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, htok.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            }
            out_lg.resize(16 * VOCAB_OUT);
            CUDA_CHECK(cudaMemcpyAsync(out_lg.data(), model.d_logits, 16 * VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        };
        std::vector<float> clean_b16_lg;
        run_clean_b16_8(clean_b16_lg);

        int b16_sec_pass = 0;
        double b16_sec_max_diff = 0.0;
        const std::array<std::tuple<int, int, int>, 4> b16_targets = {
            std::make_tuple(0, 3, 5),
            std::make_tuple(1, 5, 37),
            std::make_tuple(3, 8, 61),
            std::make_tuple(5, 0, 19)
        };
        for (int idx = 0; idx < 4; ++idx) {
            auto& ten = model.layers[std::get<0>(b16_targets[idx])].a16[std::get<1>(b16_targets[idx])];
            const int bit_pos = std::get<2>(b16_targets[idx]);
            uint4 orig_w{};
            CUDA_CHECK(cudaMemcpy(&orig_w, ten.d_u4, sizeof(uint4), cudaMemcpyDeviceToHost));
            uint4 corr_w = orig_w;
            if (bit_pos < 32) corr_w.x ^= (1u << bit_pos);
            else corr_w.y ^= (1u << (bit_pos - 32));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &corr_w, sizeof(uint4), cudaMemcpyHostToDevice));
            std::vector<float> b16_sec_lg;
            run_clean_b16_8(b16_sec_lg);
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));
            double diff = 0.0;
            for (size_t j = 0; j < clean_b16_lg.size(); ++j) diff = std::max(diff, std::fabs(static_cast<double>(b16_sec_lg[j]) - clean_b16_lg[j]));
            b16_sec_max_diff = std::max(b16_sec_max_diff, diff);
            if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u && diff == 0.0) ++b16_sec_pass;
        }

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

        int ded_pass = 0;
        bool ded_rollback_ok = true;
        const std::array<std::pair<int, int>, 3> ded_bits = {{{3, 19}, {5, 49}, {35, 61}}};
        for (int idx = 0; idx < 3; ++idx) {
            model.reset_state(st);
            for (int s = 0; s < 4; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            model.snapshot_state(st);

            std::vector<float> ref_conv(DeviceModel::MAX_B * CONV_K * D_MODEL);
            std::vector<int32_t> ref_pos(DeviceModel::MAX_B);
            std::vector<float> ref_sf(N_LAYERS * DeviceModel::MAX_B * N_HEADS * 1024);
            std::vector<float4> ref_u(N_LAYERS * DeviceModel::MAX_B * N_HEADS * 8);
            std::vector<float> ref_kr(N_LAYERS * DeviceModel::MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);
            std::vector<float> ref_vr(N_LAYERS * DeviceModel::MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM);
            CUDA_CHECK(cudaMemcpy(ref_conv.data(), model.d_conv_ring, ref_conv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_pos.data(), model.d_step_pos, ref_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_sf.data(), model.d_s_fast, ref_sf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_u.data(), model.d_u_state, ref_u.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_kr.data(), model.d_k_ring, ref_kr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_vr.data(), model.d_v_ring, ref_vr.size() * sizeof(float), cudaMemcpyDeviceToHost));

            auto& ten = model.layers[idx * 2].a16[5];
            uint4 orig_w{};
            CUDA_CHECK(cudaMemcpy(&orig_w, ten.d_u4, sizeof(uint4), cudaMemcpyDeviceToHost));
            uint4 corr_w = orig_w;
            for (int bp : {ded_bits[idx].first, ded_bits[idx].second}) {
                if (bp < 32) corr_w.x ^= (1u << bp);
                else corr_w.y ^= (1u << (bp - 32));
            }
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &corr_w, sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[4], sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hcan{};
            std::vector<float> ded_lg(VOCAB_OUT, -1.0f);
            CUDA_CHECK(cudaMemcpyAsync(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(ded_lg.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(ten.d_u4, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));

            double max_ded_lg = 0.0;
            for (float v : ded_lg) max_ded_lg = std::max(max_ded_lg, std::fabs(static_cast<double>(v)));

            model.rollback_state(st);
            CUDA_CHECK(cudaMemsetAsync(model.d_can, 0, sizeof(HoloSphereRazorCanary64), st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<float> rb_conv(ref_conv.size());
            std::vector<int32_t> rb_pos(ref_pos.size());
            std::vector<float> rb_sf(ref_sf.size());
            std::vector<float4> rb_u(ref_u.size());
            std::vector<float> rb_kr(ref_kr.size());
            std::vector<float> rb_vr(ref_vr.size());
            CUDA_CHECK(cudaMemcpy(rb_conv.data(), model.d_conv_ring, rb_conv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb_pos.data(), model.d_step_pos, rb_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb_sf.data(), model.d_s_fast, rb_sf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb_u.data(), model.d_u_state, rb_u.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb_kr.data(), model.d_k_ring, rb_kr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rb_vr.data(), model.d_v_ring, rb_vr.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const bool bit_exact_rb =
                (std::memcmp(ref_conv.data(), rb_conv.data(), ref_conv.size() * sizeof(float)) == 0) &&
                (std::memcmp(ref_pos.data(), rb_pos.data(), ref_pos.size() * sizeof(int32_t)) == 0) &&
                (std::memcmp(ref_sf.data(), rb_sf.data(), ref_sf.size() * sizeof(float)) == 0) &&
                (std::memcmp(ref_u.data(), rb_u.data(), ref_u.size() * sizeof(float4)) == 0) &&
                (std::memcmp(ref_kr.data(), rb_kr.data(), ref_kr.size() * sizeof(float)) == 0) &&
                (std::memcmp(ref_vr.data(), rb_vr.data(), ref_vr.size() * sizeof(float)) == 0);

            for (int s = 4; s < 8; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            }
            std::vector<float> cont_lg(VOCAB_OUT);
            CUDA_CHECK(cudaMemcpyAsync(cont_lg.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double cont_diff = 0.0;
            for (int j = 0; j < VOCAB_OUT; ++j) cont_diff = std::max(cont_diff, std::fabs(static_cast<double>(cont_lg[j]) - clean8_lg[j]));

            const bool this_ok = (hcan.ded_cnt >= 1u && hcan.poisoned != 0u &&
                evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK &&
                max_ded_lg == 0.0 && bit_exact_rb && cont_diff == 0.0);
            if (this_ok) ++ded_pass;
            else ded_rollback_ok = false;
        }

        int odd_mbe_pass = 0;
        {
            model.reset_state(st);
            for (int s = 0; s < 4; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[s], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            model.snapshot_state(st);
            auto& ten = model.layers[1].a16[5];
            uint32_t orig_sce = 0u;
            CUDA_CHECK(cudaMemcpy(&orig_sce, ten.d_sce, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            // Flip 3 parity bits (0, 3, 6) in ecc0 -> p_all == 1 && syn7 == 73 > 71 (must DED, never SEC-heal)
            const uint32_t corr_sce = orig_sce ^ (0x49u << 16);
            CUDA_CHECK(cudaMemcpy(ten.d_sce, &corr_sce, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &seq8[4], sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hcan{};
            std::vector<float> mbe_lg(VOCAB_OUT, -1.0f);
            CUDA_CHECK(cudaMemcpyAsync(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(mbe_lg.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(ten.d_sce, &orig_sce, sizeof(uint32_t), cudaMemcpyHostToDevice));
            double max_mbe_lg = 0.0;
            for (float v : mbe_lg) max_mbe_lg = std::max(max_mbe_lg, std::fabs(static_cast<double>(v)));
            model.rollback_state(st);
            CUDA_CHECK(cudaMemsetAsync(model.d_can, 0, sizeof(HoloSphereRazorCanary64), st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (hcan.ded_cnt >= 1u && hcan.poisoned != 0u &&
                (hcan.last_syndrome_u32 & 0x7Fu) > 71u && (hcan.last_syndrome_u32 >> 7u) == 1u &&
                evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK &&
                max_mbe_lg == 0.0) {
                odd_mbe_pass = 1;
            }
        }

        int iris_trap_pass = 0;
        {
            model.reset_state(st);
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32 ^ 0xA5A55A5Au, 0);
            HoloSphereRazorCanary64 hcan1{};
            std::vector<float> iris_lg1(VOCAB_OUT, -1.0f);
            CUDA_CHECK(cudaMemcpyAsync(&hcan1, model.d_can, sizeof(hcan1), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(iris_lg1.data(), model.d_logits, VOCAB_OUT * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double max_lg1 = 0.0;
            for (float v : iris_lg1) max_lg1 = std::max(max_lg1, std::fabs(static_cast<double>(v)));
            const bool trap_a = (hcan1.iris_runtime_digest_u32 == model.expected_step_iris_fmix32 &&
                                 hcan1.iris_mismatch_count_u32 >= 1u && hcan1.poisoned != 0u && max_lg1 == 0.0);

            model.reset_state(st);
            uint32_t orig_cw = 0u;
            CUDA_CHECK(cudaMemcpy(&orig_cw, model.d_conv_w, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t bad_cw = orig_cw ^ 0x00010000u;
            CUDA_CHECK(cudaMemcpy(model.d_conv_w, &bad_cw, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hcan2{};
            CUDA_CHECK(cudaMemcpyAsync(&hcan2, model.d_can, sizeof(hcan2), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(model.d_conv_w, &orig_cw, sizeof(uint32_t), cudaMemcpyHostToDevice));
            const bool trap_b = (hcan2.iris_runtime_digest_u32 != model.expected_step_iris_fmix32 &&
                                 hcan2.iris_mismatch_count_u32 >= 1u && hcan2.poisoned != 0u);

            model.reset_state(st);
            uint32_t orig_a16_w = 0u;
            CUDA_CHECK(cudaMemcpy(&orig_a16_w, model.layers[4].a16[6].d_u4, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t bad_a16_w = orig_a16_w ^ 0x1u;
            CUDA_CHECK(cudaMemcpy(model.layers[4].a16[6].d_u4, &bad_a16_w, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_full_iris_fmix32, 1);
            HoloSphereRazorCanary64 hcan3{};
            CUDA_CHECK(cudaMemcpyAsync(&hcan3, model.d_can, sizeof(hcan3), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(model.layers[4].a16[6].d_u4, &orig_a16_w, sizeof(uint32_t), cudaMemcpyHostToDevice));
            const bool trap_c = (hcan3.iris_runtime_digest_u32 != model.expected_full_iris_fmix32 &&
                                 hcan3.iris_mismatch_count_u32 >= 1u && hcan3.poisoned != 0u);

            if (trap_a && trap_b && trap_c) iris_trap_pass = 1;
        }

        int bos_oob_batch_trap_pass = 0;
        {
            model.reset_state(st);
            std::vector<int32_t> bad_bos(16, BOS_TOKEN_ID);
            bad_bos[11] = 65;
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, bad_bos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hc_bos{};
            CUDA_CHECK(cudaMemcpyAsync(&hc_bos, model.d_can, sizeof(hc_bos), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            model.reset_state(st);
            std::vector<int32_t> ok_bos(16, BOS_TOKEN_ID);
            std::vector<int32_t> bad_oob(16, 65);
            bad_oob[13] = 999;
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, ok_bos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, bad_oob.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hc_oob{};
            CUDA_CHECK(cudaMemcpyAsync(&hc_oob, model.d_can, sizeof(hc_oob), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (hc_bos.poisoned != 0u && hc_oob.poisoned != 0u) bos_oob_batch_trap_pass = 1;
        }

        // 4. Interleaved A/B/B/A Latency & Matched 100 Hz NVML Trials
        NvmlSampler100Hz nvml;
        if (!nvml.init(0)) {
            std::fprintf(stderr, "FATAL: NVML init failed\n");
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 3;
        }

        auto measure_lat_interleaved_wb = [&](GraphPerf& p0, GraphPerf& p1, double& paired_ov_pct, double& paired_std_pct) {
            auto mk_graph = [&](int wb, cudaGraph_t& g, cudaGraphExec_t& gx) {
                model.reset_state(st);
                std::vector<int32_t> htok(1, BOS_TOKEN_ID);
                CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                model.emit_step(st, 1, 1, wb, 1, 0.0f, model.expected_step_iris_fmix32, 0);
                CUDA_CHECK(cudaStreamEndCapture(st, &g));
                CUDA_CHECK(cudaGraphInstantiate(&gx, g, 0));
            };
            cudaGraph_t g0, g1;
            cudaGraphExec_t gx0, gx1;
            mk_graph(0, g0, gx0);
            mk_graph(1, g1, gx1);
            for (int w = 0; w < 512; ++w) {
                CUDA_CHECK(cudaGraphLaunch(gx0, st));
                CUDA_CHECK(cudaGraphLaunch(gx1, st));
            }
            CUDA_CHECK(cudaStreamSynchronize(st));

            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            auto run_blk = [&](cudaGraphExec_t gx) -> double {
                CUDA_CHECK(cudaEventRecord(e0, st));
                for (int i = 0; i < 32; ++i) CUDA_CHECK(cudaGraphLaunch(gx, st));
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return static_cast<double>(ms) / 32.0;
            };
            std::vector<double> ms0, ms1, block_ov;
            for (int r = 0; r < 11; ++r) {
                const double a0 = run_blk(gx0);
                const double b0 = run_blk(gx1);
                const double b1 = run_blk(gx1);
                const double a1 = run_blk(gx0);
                const double m0 = 0.5 * (a0 + a1);
                const double m1 = 0.5 * (b0 + b1);
                ms0.push_back(m0);
                ms1.push_back(m1);
                block_ov.push_back(((m1 - m0) / m0) * 100.0);
            }
            summarize_ms(ms0, 1, p0);
            summarize_ms(ms1, 1, p1);
            std::vector<double> bs = block_ov;
            std::sort(bs.begin(), bs.end());
            paired_ov_pct = bs[bs.size() / 2];
            double bm = 0.0;
            for (double v : block_ov) bm += v;
            bm /= static_cast<double>(block_ov.size());
            double bv = 0.0;
            for (double v : block_ov) bv += (v - bm) * (v - bm);
            paired_std_pct = std::sqrt(bv / static_cast<double>(block_ov.size() - 1u));

            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(gx0));
            CUDA_CHECK(cudaGraphDestroy(g0));
            CUDA_CHECK(cudaGraphExecDestroy(gx1));
            CUDA_CHECK(cudaGraphDestroy(g1));
        };

        auto measure_lat = [&](int bsz, int kval, int wb, float lcd_w, int iters, GraphPerf& p) {
            model.reset_state(st);
            std::vector<int32_t> htok(static_cast<size_t>(bsz), BOS_TOKEN_ID);
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, bsz, kval, wb, 1, lcd_w, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

            const int warm = (bsz == 1) ? 512 : 128;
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
            summarize_ms(ms_list, bsz, p);

            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        };

        auto store_nw = [&](const NvmlSampleWindow& nw, double tot_toks, GraphPerf& p) {
            p.avg_power_w = nw.avg_power_w;
            p.min_power_w = nw.min_power_w;
            p.peak_power_w = nw.peak_power_w;
            p.energy_j_per_tok = nw.energy_j / tot_toks;
            p.energy_tok_per_j = tot_toks / nw.energy_j;
            p.energy_wh_run = nw.energy_wh;
            p.temp_mean_c = nw.temp_mean_c;
            p.peak_temp_c = nw.temp_max_c;
            p.nvml_hz = nw.effective_hz;
            p.nvml_samples = nw.sample_count;
            p.throttle_mask = nw.throttle_mask;
            p.unknown_bits = nw.unknown_bits;
            p.telemetry_complete = nw.telemetry_complete;
        };

        auto measure_nvml_interleaved_wb = [&](double total_target_s, GraphPerf& p0, GraphPerf& p1) {
            auto mk_graph = [&](int wb, cudaGraph_t& g, cudaGraphExec_t& gx) {
                model.reset_state(st);
                std::vector<int32_t> htok(1, BOS_TOKEN_ID);
                CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                model.emit_step(st, 1, 1, wb, 1, 0.0f, model.expected_step_iris_fmix32, 0);
                CUDA_CHECK(cudaStreamEndCapture(st, &g));
                CUDA_CHECK(cudaGraphInstantiate(&gx, g, 0));
            };
            cudaGraph_t g0, g1;
            cudaGraphExec_t gx0, gx1;
            mk_graph(0, g0, gx0);
            mk_graph(1, g1, gx1);

            struct Acc {
                double tot_toks = 0.0, tot_e_j = 0.0, tot_dur_s = 0.0, temp_wsum = 0.0, peak_c = 0.0;
                double min_w = 1.0e9, peak_w = 0.0;
                uint32_t samples = 0u;
                uint64_t thr = 0ULL, unk = 0ULL;
                bool ok = true;
            } acc0, acc1;

            const double half_s = 0.5 * total_target_s;
            const std::array<int, 4> order = {0, 1, 1, 0};
            for (int arm : order) {
                cudaGraphExec_t gx = (arm == 0) ? gx0 : gx1;
                const GraphPerf& gp = (arm == 0) ? p0 : p1;
                Acc& acc = (arm == 0) ? acc0 : acc1;
                const int n_nvml = std::max(32, static_cast<int>(std::ceil(half_s / (gp.med_ms * 1.0e-3))));
                CUDA_CHECK(cudaStreamSynchronize(st));
                if (!nvml.start()) std::exit(3);
                for (int i = 0; i < n_nvml; ++i) CUDA_CHECK(cudaGraphLaunch(gx, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                NvmlSampleWindow nw = nvml.stop();
                if (!nw.valid || !nw.telemetry_complete) {
                    std::fprintf(stderr, "FATAL: NVML sample window invalid on wb=%d (samples=%u hz=%.2f tmean=%.2f tmax=%.2f pw=%.2f thr=0x%llx unk=0x%llx dur=%.3f)\n",
                                 arm, nw.sample_count, nw.effective_hz, nw.temp_mean_c, nw.temp_max_c, nw.avg_power_w,
                                 static_cast<unsigned long long>(nw.throttle_mask), static_cast<unsigned long long>(nw.unknown_bits), nw.duration_s);
                    std::exit(3);
                }
                acc.tot_toks += static_cast<double>(n_nvml);
                acc.tot_e_j += nw.energy_j;
                acc.tot_dur_s += nw.duration_s;
                acc.temp_wsum += nw.temp_mean_c * static_cast<double>(nw.sample_count);
                acc.peak_c = std::max(acc.peak_c, nw.temp_max_c);
                acc.min_w = std::min(acc.min_w, nw.min_power_w);
                acc.peak_w = std::max(acc.peak_w, nw.peak_power_w);
                acc.samples += nw.sample_count;
                acc.thr |= nw.throttle_mask;
                acc.unk |= nw.unknown_bits;
                acc.ok = acc.ok && nw.telemetry_complete;
            }
            auto store_acc = [](const Acc& acc, GraphPerf& p) {
                p.avg_power_w = acc.tot_e_j / acc.tot_dur_s;
                p.min_power_w = acc.min_w;
                p.peak_power_w = acc.peak_w;
                p.energy_j_per_tok = acc.tot_e_j / acc.tot_toks;
                p.energy_tok_per_j = acc.tot_toks / acc.tot_e_j;
                p.energy_wh_run = acc.tot_e_j / 3600.0;
                p.temp_mean_c = acc.temp_wsum / static_cast<double>(acc.samples);
                p.peak_temp_c = acc.peak_c;
                p.nvml_hz = static_cast<double>(acc.samples) / acc.tot_dur_s;
                p.nvml_samples = acc.samples;
                p.throttle_mask = acc.thr;
                p.unknown_bits = acc.unk;
                p.telemetry_complete = acc.ok;
            };
            store_acc(acc0, p0);
            store_acc(acc1, p1);
            CUDA_CHECK(cudaGraphExecDestroy(gx0));
            CUDA_CHECK(cudaGraphDestroy(g0));
            CUDA_CHECK(cudaGraphExecDestroy(gx1));
            CUDA_CHECK(cudaGraphDestroy(g1));
        };

        auto measure_nvml = [&](const char* arm_name, int bsz, int kval, int wb, float lcd_w, double target_s, GraphPerf& p) {
            model.reset_state(st);
            std::vector<int32_t> htok(static_cast<size_t>(bsz), BOS_TOKEN_ID);
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, bsz, kval, wb, 1, lcd_w, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

            const int n_nvml = std::max(32, static_cast<int>(std::ceil(target_s / (p.med_ms * 1.0e-3))));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!nvml.start()) std::exit(3);
            for (int i = 0; i < n_nvml; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            NvmlSampleWindow nw = nvml.stop();
            if (!nw.valid || !nw.telemetry_complete) {
                std::fprintf(stderr, "FATAL: NVML sample window invalid on %s (samples=%u hz=%.2f)\n",
                             arm_name, nw.sample_count, nw.effective_hz);
                std::exit(3);
            }
            store_nw(nw, static_cast<double>(n_nvml) * static_cast<double>(bsz), p);
            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            if (evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) != WatchdogAction::CONTINUE) {
                std::fprintf(stderr, "SAFE_HALT: canary watchdog failed in arm %s\n", arm_name);
                std::exit(3);
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        };

        const float eff_lcd = (std::fabs(loopcd_w) > 1.0e-6f) ? loopcd_w : hmodel.hdr.loopcd_w;
        GraphPerf p_pre{}, p_b1_wb0{}, p_b1_wb1{}, p_b1_k2{}, p_b16_wb1{};
        double paired_wb_ov_pct = 0.0, paired_wb_std_pct = 0.0;
        measure_lat(1, 1, 1, 0.0f, 32, p_pre);
        measure_lat_interleaved_wb(p_b1_wb0, p_b1_wb1, paired_wb_ov_pct, paired_wb_std_pct);
        measure_lat(1, 2, 1, eff_lcd, 24, p_b1_k2);
        measure_lat(16, 1, 1, 0.0f, 32, p_b16_wb1);
        measure_nvml_interleaved_wb(nvml_window_s, p_b1_wb0, p_b1_wb1);
        measure_nvml("b1_k2_loopcd", 1, 2, 1, eff_lcd, nvml_window_s, p_b1_k2);
        measure_nvml("b16_k1_wb1", 16, 1, 1, 0.0f, nvml_window_s, p_b16_wb1);
        nvml.shutdown();

        const double wb_overhead_pct = ((p_b1_wb1.med_ms - p_b1_wb0.med_ms) / p_b1_wb0.med_ms) * 100.0;
        const double b16_speedup = p_b16_wb1.toks / p_b1_wb1.toks;
        const double infer_alloc_mib = static_cast<double>(model.allocated_bytes) / (1024.0 * 1024.0);
        model.destroy();
        CUDA_CHECK(cudaStreamSynchronize(st));
        size_t free_post_destroy = 0u, tot_post_destroy = 0u;
        CUDA_CHECK(cudaMemGetInfo(&free_post_destroy, &tot_post_destroy));
        const int64_t bench_cuda_context_delta_bytes = std::max<int64_t>(0, static_cast<int64_t>(free_pre_upload) - static_cast<int64_t>(free_post_destroy));
        const size_t bench_unfreed_bytes = (model.allocated_bytes >= model.freed_bytes) ? (model.allocated_bytes - model.freed_bytes) : 1u;
        const bool bench_freed_all_allocs = (model.alloc_count > 0u && model.freed_count == model.alloc_count && bench_unfreed_bytes == 0u);

        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"tree_reduce_max_diff\": " << std::scientific << tree_max_diff << std::fixed << ",\n";
        js << "  \"dynamic_alloc_1k_bytes\": " << dynamic_alloc_1k_bytes << ",\n";
        js << "  \"infer_allocated_mib\": " << infer_alloc_mib << ",\n";
        js << "  \"bench_freed_all_allocs\": " << (bench_freed_all_allocs ? "true" : "false") << ",\n";
        js << "  \"bench_unfreed_bytes\": " << bench_unfreed_bytes << ",\n";
        js << "  \"bench_cuda_context_delta_bytes\": " << bench_cuda_context_delta_bytes << ",\n";
        js << "  \"cayley_su2_norm_drift_max\": " << std::scientific << cayley_norm_drift_max << std::fixed << ",\n";
        js << "  \"woodbury_norm_drift_max\": " << std::scientific << wb_norm_drift_max << std::fixed << ",\n";
        js << "  \"woodbury_overhead_pct\": " << wb_overhead_pct << ",\n";
        js << "  \"woodbury_paired_overhead_pct\": " << paired_wb_ov_pct << ",\n";
        js << "  \"woodbury_paired_std_pct\": " << paired_wb_std_pct << ",\n";
        js << "  \"secded72_sec_pass\": " << sec_pass << ",\n";
        js << "  \"secded72_sec_total\": 3,\n";
        js << "  \"secded72_sec_max_diff\": " << std::scientific << sec_max_diff << std::fixed << ",\n";
        js << "  \"secded72_b16_sec_pass\": " << b16_sec_pass << ",\n";
        js << "  \"secded72_b16_sec_total\": 4,\n";
        js << "  \"secded72_b16_sec_max_diff\": " << std::scientific << b16_sec_max_diff << std::fixed << ",\n";
        js << "  \"secded72_ecc_pass\": " << ecc_sec_pass << ",\n";
        js << "  \"secded72_ded_pass\": " << ded_pass << ",\n";
        js << "  \"secded72_ded_total\": 3,\n";
        js << "  \"secded72_odd_mbe_pass\": " << odd_mbe_pass << ",\n";
        js << "  \"ded_zero_logits_and_rollback_verified\": " << (ded_rollback_ok ? "true" : "false") << ",\n";
        js << "  \"iris_trap_pass\": " << iris_trap_pass << ",\n";
        js << "  \"bos_oob_batch_trap_pass\": " << bos_oob_batch_trap_pass << ",\n";
        js << "  \"had_mode\": " << hmodel.hdr.had_mode << ",\n";
        js << "  \"b16_speedup_vs_b1\": " << b16_speedup << ",\n";
        js << "  \"arms\": {\n";
        auto emit = [&](const char* nm, const GraphPerf& gp, bool comma) {
            js << "    \"" << nm << "\": {\"med_ms\": " << gp.med_ms
               << ", \"std_ms\": " << gp.std_ms
               << ", \"iqr_ms\": " << gp.iqr_ms
               << ", \"toks\": " << gp.toks
               << ", \"nvml_avg_power_w\": " << gp.avg_power_w
               << ", \"min_power_w\": " << gp.min_power_w
               << ", \"peak_power_w\": " << gp.peak_power_w
               << ", \"energy_j_per_tok\": " << gp.energy_j_per_tok
               << ", \"energy_tok_per_j\": " << gp.energy_tok_per_j
               << ", \"energy_wh_run\": " << gp.energy_wh_run
               << ", \"temp_mean_c\": " << gp.temp_mean_c
               << ", \"peak_temp_c\": " << gp.peak_temp_c
               << ", \"nvml_hz\": " << gp.nvml_hz
               << ", \"nvml_samples\": " << gp.nvml_samples
               << ", \"throttle_mask\": " << gp.throttle_mask
               << ", \"unknown_bits\": " << gp.unknown_bits
               << ", \"telemetry_complete\": " << (gp.telemetry_complete ? "true" : "false")
               << "}" << (comma ? "," : "") << "\n";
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
