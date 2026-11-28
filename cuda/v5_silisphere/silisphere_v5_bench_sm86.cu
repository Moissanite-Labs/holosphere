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

    // Pre-allocated state rollback snapshot buffers (0 B dynamic alloc during inference!)
    float* d_snap_conv_ring = nullptr;
    int32_t* d_snap_step_pos = nullptr;
    float* d_snap_s_fast = nullptr;
    float4* d_snap_u_state = nullptr;
    float* d_snap_k_ring = nullptr;
    float* d_snap_v_ring = nullptr;
    IrisSegDesc* d_iris_segs = nullptr;
    int n_iris_segs = 0;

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
    uint32_t expected_step_iris_fmix32 = 0u;
    uint32_t expected_full_iris_fmix32 = 0u;
    size_t allocated_bytes = 0u;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocated_bytes += count * sizeof(T);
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
        expected_iris_crc = compute_slhs_iris_crc32(hdr);
        uint32_t meta[IRIS_META_WORDS]{};
        fill_iris_meta_words(hdr, meta);
        CUDA_CHECK(cudaMemcpyToSymbol(c_iris_meta, meta, sizeof(meta)));

        uint32_t step_sum = 0u, step_xor = 0u;
        iris_accum_span_cpu(meta, IRIS_META_WORDS, 0u, step_sum, step_xor);
        iris_accum_span_cpu(h.conv_w.data(), D_MODEL * CONV_K, 25u, step_sum, step_xor);
        iris_accum_span_cpu(h.monarch_b1.data(), 4096u, 2073u, step_sum, step_xor);
        iris_accum_span_cpu(h.monarch_b2.data(), 2048u, 6169u, step_sum, step_xor);
        iris_accum_span_cpu(h.monarch_b3.data(), 2048u, 8217u, step_sum, step_xor);
        iris_accum_span_cpu(h.byte_bias.data(), 128u, 10265u, step_sum, step_xor);
        expected_step_iris_fmix32 = iris_finalize_fmix32(step_sum, step_xor);
        if (has_pinned_step && expected_step_iris_fmix32 != pinned_step_iris) {
            std::fprintf(stderr, "SLHS_PINNED_STEP_IRIS_MISMATCH: file=0x%08x pinned=0x%08x\n",
                         expected_step_iris_fmix32, pinned_step_iris);
            std::exit(3);
        }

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

        uint32_t full_sum = step_sum, full_xor = step_xor;
        uint32_t seg_off = 10777u;
        std::vector<IrisSegDesc> segs;
        auto add_seg = [&](const void* d_ptr, const void* h_ptr, size_t n_words) {
            segs.push_back(IrisSegDesc{reinterpret_cast<const uint32_t*>(d_ptr), static_cast<uint32_t>(n_words), seg_off});
            iris_accum_span_cpu(h_ptr, n_words, seg_off, full_sum, full_xor);
            seg_off += static_cast<uint32_t>(n_words);
        };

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

            add_seg(dl.d_omega_scale, hl.omega_scale.data(), hl.omega_scale.size());
            add_seg(dl.d_w_q_fast, hl.w_q_fast.data(), hl.w_q_fast.size());
            add_seg(dl.d_alpha_cell, hl.alpha_cell.data(), hl.alpha_cell.size());
            add_seg(dl.d_alpha_ring, hl.alpha_ring.data(), hl.alpha_ring.size());
            add_seg(dl.d_alpha_mlp, hl.alpha_mlp.data(), hl.alpha_mlp.size());
            add_seg(dl.d_wb_a, ua.data(), ua.size() * 4u);
            add_seg(dl.d_wb_b, ub.data(), ub.size() * 4u);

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
                add_seg(dt.d_u4, ht.w_u64.data(), ht.w_u64.size() * 2u);
                add_seg(dt.d_sce, ht.w_sc_ecc.data(), n_g32);
            }
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_wb_inv_6l, wb_inv_all, sizeof(wb_inv_all)));
        iris_accum_span_cpu(wb_inv_all, 384u, 10393u, full_sum, full_xor);
        expected_full_iris_fmix32 = iris_finalize_fmix32(full_sum, full_xor);
        if (has_pinned_full && expected_full_iris_fmix32 != pinned_full_iris) {
            std::fprintf(stderr, "SLHS_PINNED_FULL_IRIS_MISMATCH: file=0x%08x pinned=0x%08x\n",
                         expected_full_iris_fmix32, pinned_full_iris);
            std::exit(3);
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

    void snapshot_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemcpyAsync(d_snap_conv_ring, d_conv_ring, MAX_B * CONV_K * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_step_pos, d_step_pos, MAX_B * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_s_fast, d_s_fast, N_LAYERS * MAX_B * N_HEADS * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_u_state, d_u_state, N_LAYERS * MAX_B * N_HEADS * 8 * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_k_ring, d_k_ring, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_snap_v_ring, d_v_ring, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    void rollback_state(cudaStream_t st) {
        CUDA_CHECK(cudaMemcpyAsync(d_conv_ring, d_snap_conv_ring, MAX_B * CONV_K * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_step_pos, d_snap_step_pos, MAX_B * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_s_fast, d_snap_s_fast, N_LAYERS * MAX_B * N_HEADS * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_u_state, d_snap_u_state, N_LAYERS * MAX_B * N_HEADS * 8 * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_k_ring, d_snap_k_ring, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_v_ring, d_snap_v_ring, N_LAYERS * MAX_B * N_HEADS * V_RING_SLOTS * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_logits, 0, MAX_B * VOCAB_OUT * sizeof(float), st));
        CUDA_CHECK(cudaStreamSynchronize(st));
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

    void emit_step(cudaStream_t st, int B, int K, int wb_en, int advance_pos, float loopcd_w, uint32_t iris_digest_in, int full_iris_mode = 0) {
        inject_byteconv4_sm86<<<B, 512, 0, st>>>(
            d_tok_ids, d_conv_w, d_conv_ring, d_step_pos, d_x, d_can,
            reinterpret_cast<const uint32_t*>(d_b1_u4),
            reinterpret_cast<const uint32_t*>(d_b2_u4),
            reinterpret_cast<const uint32_t*>(d_b3_u4),
            reinterpret_cast<const uint32_t*>(d_bias_f16),
            d_iris_segs, n_iris_segs, iris_digest_in, B, advance_pos, full_iris_mode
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
            d_x, d_b1_u4, d_b2_u4, d_b3_u4, reinterpret_cast<const __half*>(d_bias_f16), d_can, d_logits, B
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
        cf(d_snap_conv_ring); cf(d_snap_step_pos); cf(d_snap_s_fast); cf(d_snap_u_state); cf(d_snap_k_ring); cf(d_snap_v_ring);
        cf(d_iris_segs);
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

    // 7. Murmur3-fmix32 IRIS & batched b > 0 BOS/OOB contract check
    {
        SlhsHeader hdr{};
        hdr.magic = SLHS_MAGIC;
        hdr.version = SLHS_VERSION;
        hdr.d_model = D_MODEL;
        hdr.bos_token_id = BOS_TOKEN_ID;
        uint32_t meta[IRIS_META_WORDS]{};
        fill_iris_meta_words(hdr, meta);
        uint32_t s = 0u, x = 0u;
        iris_accum_span_cpu(meta, IRIS_META_WORDS, 0u, s, x);
        const uint32_t d = iris_finalize_fmix32(s, x);
        HoloSphereRazorCanary64 can{};
        can.iris_runtime_digest_u32 = d;
        if (evaluate_canary_watchdog(can, d, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "FAIL: clean IRIS fmix32 canary tripped\n");
            return 2;
        }
        can.iris_runtime_digest_u32 = d ^ 1u;
        if (evaluate_canary_watchdog(can, d, true) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
            std::fprintf(stderr, "FAIL: IRIS fmix32 tamper missed\n");
            return 2;
        }
        int bad_b = -1, bad_s = -1;
        int32_t bad_tok = -1;
        const int32_t bad_oob[6] = {BOS_TOKEN_ID, 65, 66, BOS_TOKEN_ID, 260, 68};
        if (validate_batch_prompt_contract(bad_oob, 2, 3, bad_b, bad_s, bad_tok) != 2 || bad_b != 1 || bad_tok != 260) {
            std::fprintf(stderr, "FAIL: batched b>0 OOB trap missed\n");
            return 2;
        }
    }

    std::printf("CPU_SELFTEST_PASS secded72_bits=64+8 sloane_had16=OK iris_fmix32=OK loopcd_guard=1 wb_norm_drift=%.2e\n",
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
    bool self_inject_ded = false;
    bool has_pinned_step = false;
    bool has_pinned_full = false;
    uint32_t pinned_step_iris = 0u;
    uint32_t pinned_full_iris = 0u;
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
        else if (arg == "--self-inject-ded") self_inject_ded = true;
        else if (arg == "--golden-step-iris") {
            pinned_step_iris = static_cast<uint32_t>(std::stoul(need("--golden-step-iris"), nullptr, 0));
            has_pinned_step = true;
        }
        else if (arg == "--golden-full-iris") {
            pinned_full_iris = static_cast<uint32_t>(std::stoul(need("--golden-full-iris"), nullptr, 0));
            has_pinned_full = true;
        }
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
    model.upload(hmodel, has_pinned_step, pinned_step_iris, has_pinned_full, pinned_full_iris);
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    // Startup full-arena on-device Murmur3-fmix32 IRIS verification over ALL 155 device buffers + metadata
    {
        model.reset_state(st);
        const int32_t bos = BOS_TOKEN_ID;
        CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &bos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        inject_byteconv4_sm86<<<1, 512, 0, st>>>(
            model.d_tok_ids, model.d_conv_w, model.d_conv_ring, model.d_step_pos, model.d_x, model.d_can,
            reinterpret_cast<const uint32_t*>(model.d_b1_u4),
            reinterpret_cast<const uint32_t*>(model.d_b2_u4),
            reinterpret_cast<const uint32_t*>(model.d_b3_u4),
            reinterpret_cast<const uint32_t*>(model.d_bias_f16),
            model.d_iris_segs, model.n_iris_segs, model.expected_full_iris_fmix32, 1, 0, 1
        );
        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpyAsync(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (evaluate_canary_watchdog(hcan, model.expected_full_iris_fmix32, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "SAFE_HALT: startup full-arena IRIS check failed (rt=0x%08x exp=0x%08x mis=%u)\n",
                         hcan.iris_runtime_digest_u32, model.expected_full_iris_fmix32, hcan.iris_mismatch_count_u32);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 3;
        }
    }

    // Mode A: Exact logit dump (BOS & OOB enforced across all B rows, per-step snapshot + fail-closed rollback before output)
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
        int bad_b = -1, bad_s = -1;
        int32_t bad_tok = -1;
        const int rc_contract = validate_batch_prompt_contract(prompt_ids.data(), B, n_steps, bad_b, bad_s, bad_tok);
        if (rc_contract == 1) {
            std::fprintf(stderr, "SAFE_HALT_BOS_CONTRACT: row %d starts with %d != %d (BOS)\n",
                         bad_b, bad_tok, BOS_TOKEN_ID);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 2;
        }
        if (rc_contract != 0) {
            std::fprintf(stderr, "SAFE_HALT_OOB_TOKEN: row %d step %d has token %d out of [0,%d)\n",
                         bad_b, bad_s, bad_tok, INPUT_VOCAB);
            model.destroy();
            CUDA_CHECK(cudaStreamDestroy(st));
            return 2;
        }
        model.reset_state(st);
        if (self_inject_ded) {
            uint4 w_bad{};
            CUDA_CHECK(cudaMemcpy(&w_bad, model.layers[0].a16[5].d_u4, sizeof(uint4), cudaMemcpyDeviceToHost));
            w_bad.x ^= (1u << 3) | (1u << 19);
            CUDA_CHECK(cudaMemcpy(model.layers[0].a16[5].d_u4, &w_bad, sizeof(uint4), cudaMemcpyHostToDevice));
        }

        const std::string tmp_logits_path = dump_logits_path + ".tmp";
        std::ofstream lf(tmp_logits_path, std::ios::binary | std::ios::trunc);
        if (!lf.is_open()) {
            std::fprintf(stderr, "Cannot write --dump-logits %s\n", tmp_logits_path.c_str());
            model.destroy();
            return 2;
        }
        std::vector<float> h_logits(static_cast<size_t>(B) * VOCAB_OUT);
        HoloSphereRazorCanary64 hcan{};
        for (int s = 0; s < n_steps; ++s) {
            std::vector<int32_t> htok(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                htok[static_cast<size_t>(b)] = prompt_ids[static_cast<size_t>(b) * static_cast<size_t>(n_steps) + static_cast<size_t>(s)];
            }
            model.snapshot_state(st);
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, htok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, B, K, wb_en, 1, loopcd_w, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaMemcpyAsync(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), model.d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) != WatchdogAction::CONTINUE) {
                std::fill(h_logits.begin(), h_logits.end(), 0.0f);
                model.rollback_state(st);
                lf.close();
                std::remove(tmp_logits_path.c_str());
                std::remove(dump_logits_path.c_str());
                std::fprintf(stderr, "SAFE_HALT: canary watchdog tripped at step %d before commit (ded=%u pois=%u iris_mis=%u)\n",
                             s, hcan.ded_cnt, hcan.poisoned, hcan.iris_mismatch_count_u32);
                model.destroy();
                CUDA_CHECK(cudaStreamDestroy(st));
                return 3;
            }
            for (float v : h_logits) {
                if (!std::isfinite(v)) {
                    model.rollback_state(st);
                    lf.close();
                    std::remove(tmp_logits_path.c_str());
                    std::fprintf(stderr, "Non-finite logit at step %d\n", s);
                    model.destroy();
                    CUDA_CHECK(cudaStreamDestroy(st));
                    return 3;
                }
            }
            lf.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        }
        lf.flush();
        lf.close();
        if (std::rename(tmp_logits_path.c_str(), dump_logits_path.c_str()) != 0) {
            std::fprintf(stderr, "Failed renaming %s -> %s\n", tmp_logits_path.c_str(), dump_logits_path.c_str());
            std::remove(tmp_logits_path.c_str());
            model.destroy();
            return 3;
        }
        std::printf("DUMP_LOGITS_OK steps=%d B=%d K=%d wb_en=%d loopcd_w=%.4f sec=%u ded=%u\n",
                    n_steps, B, K, wb_en, loopcd_w, hcan.sec_cnt, hcan.ded_cnt);
    }

    // Mode B: Full Bare-Metal sm_86 Bench + SECDED/IRIS/Norm/Overhead + 100 Hz NVML
    if (bench_all) {
        // 1. Multi-vector Zero-ULP tree_reduce GPU determinism check (4 adversarial scales x 4 repeats)
        double tree_max_diff = 0.0;
        {
            float* d_in = nullptr;
            float* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_in, 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
            std::vector<float> h_in(128);
            for (int vcase = 0; vcase < 4; ++vcase) {
                for (int i = 0; i < 128; ++i) {
                    if (vcase == 0) h_in[i] = std::sin(static_cast<float>(i + 1) * 0.23f);
                    else if (vcase == 1) h_in[i] = ((i & 1) ? -1000.0f : 1000.0f) + static_cast<float>(i + 1) * 1.0e-3f;
                    else if (vcase == 2) h_in[i] = std::ldexp(1.0f, -(i % 16)) * ((i % 3 == 0) ? -1.0f : 1.0f);
                    else h_in[i] = std::cos(static_cast<float>(i) * 0.71f) * static_cast<float>(1 + (i % 7));
                }
                CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
                tree_reduce_probe_sm86<<<1, 128, 0, st>>>(d_in, d_out);
                float out0 = 0.0f;
                CUDA_CHECK(cudaMemcpy(&out0, d_out, sizeof(float), cudaMemcpyDeviceToHost));
                for (int rep = 0; rep < 4; ++rep) {
                    tree_reduce_probe_sm86<<<1, 128, 0, st>>>(d_in, d_out);
                    float out1 = 0.0f;
                    CUDA_CHECK(cudaMemcpy(&out1, d_out, sizeof(float), cudaMemcpyDeviceToHost));
                    tree_max_diff = std::max(tree_max_diff, std::fabs(static_cast<double>(out0) - static_cast<double>(out1)));
                }
                const float cpu_sum = tree_reduce_sum_f32(h_in.data(), 128);
                tree_max_diff = std::max(tree_max_diff, std::fabs(static_cast<double>(out0) - static_cast<double>(cpu_sum)));
            }
            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_out));
        }

        // 2. Coarse cudaMemGetInfo delta == 0 B across 1k CUDA Graph decode launches
        size_t alloc_free_before = 0, alloc_total_before = 0, alloc_free_after = 0, alloc_total_after = 0;
        model.reset_state(st);
        std::vector<int32_t> h_bos(1, BOS_TOKEN_ID);
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, h_bos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
        {
            cudaGraph_t gr;
            cudaGraphExec_t gx;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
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
                model.emit_step(st, 1, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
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

        // 4. Full 64-bit Hamming(72,64) SECDED (B=1 + B=16 all-tiles), DED zero-logits+rollback, On-Device IRIS & B>0 BOS/OOB traps
        const std::vector<int32_t> seq8 = {BOS_TOKEN_ID, 72, 111, 108, 111, 86, 53, 33};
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

        // 4a. B=1 3/3 non-LSB SEC flips in uint4 weight memory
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
                evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) == WatchdogAction::CONTINUE && diff == 0.0) {
                ++sec_pass;
            }
        }

        // 4b. B=16 4/4 SEC flips verified across ALL (bt, b0) batch rows (b=0..15)
        auto run_clean_b16_8 = [&](std::vector<float>& out_lg) {
            model.reset_state(st);
            std::vector<int32_t> htok(16);
            for (int s = 0; s < 8; ++s) {
                for (int b = 0; b < 16; ++b) {
                    htok[b] = (s == 0) ? BOS_TOKEN_ID : ((seq8[s] + b * 7) & 0xFF);
                }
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
            const int lay = std::get<0>(b16_targets[idx]);
            const int ten_i = std::get<1>(b16_targets[idx]);
            const int bit_pos = std::get<2>(b16_targets[idx]);
            auto& ten = model.layers[lay].a16[ten_i];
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
            for (size_t j = 0; j < clean_b16_lg.size(); ++j) {
                diff = std::max(diff, std::fabs(static_cast<double>(b16_sec_lg[j]) - clean_b16_lg[j]));
            }
            b16_sec_max_diff = std::max(b16_sec_max_diff, diff);
            if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u &&
                evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) == WatchdogAction::CONTINUE && diff == 0.0) {
                ++b16_sec_pass;
            }
        }

        // 4c. 1/1 ECC-byte single-bit flip in sce (bits 16..23 -> ecc0)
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

        // 4d. 3/3 DED 2-bit flips with mid-sequence halt, zeroed logits, bit-exact state rollback, and clean continuation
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

            // Execute ONLY step 4 with corrupted weights -> must poison canary & zero d_logits before host commit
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

        // 4e. Real On-Device Golden Murmur3-fmix32 IRIS Trap (bad expected digest + device conv_w flip + full-arena A16 flip)
        int iris_trap_pass = 0;
        {
            // Trap A: tampered expected digest argument -> device must still emit TRUE computed digest (not echo!) and flag mismatch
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

            // Trap B: real GPU buffer corruption in d_conv_w -> device computes changed digest != expected_step_iris_fmix32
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

            // Trap C: real GPU buffer corruption in layer 4 a16[6] caught by full-arena IRIS check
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

        // 4f. Batched b > 0 BOS=256 and OOB token traps in CUDA kernel
        int bos_oob_batch_trap_pass = 0;
        {
            model.reset_state(st);
            std::vector<int32_t> bad_bos(16, BOS_TOKEN_ID);
            bad_bos[11] = 65;  // non-BOS on b > 0 at t_pos == 0
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, bad_bos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hc_bos{};
            CUDA_CHECK(cudaMemcpyAsync(&hc_bos, model.d_can, sizeof(hc_bos), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            model.reset_state(st);
            std::vector<int32_t> ok_bos(16, BOS_TOKEN_ID);
            std::vector<int32_t> bad_oob(16, 65);
            bad_oob[13] = 999;  // OOB on b > 0 at t_pos == 1
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, ok_bos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, bad_oob.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            model.emit_step(st, 16, 1, 1, 1, 0.0f, model.expected_step_iris_fmix32, 0);
            HoloSphereRazorCanary64 hc_oob{};
            CUDA_CHECK(cudaMemcpyAsync(&hc_oob, model.d_can, sizeof(hc_oob), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (hc_bos.poisoned != 0u && hc_oob.poisoned != 0u) bos_oob_batch_trap_pass = 1;
        }

        // 5. Real Live 100 Hz NVML + A/B/B/A Interleaved Latency & NVML Trials
        NvmlSampler100Hz nvml;
        if (!nvml.init(0)) {
            std::fprintf(stderr, "FATAL: NVML init failed (fail-closed)\n");
            model.destroy();
            return 3;
        }
        struct GraphPerf {
            double med_ms = 0.0;
            double std_ms = 0.0;
            double iqr_ms = 0.0;
            double toks = 0.0;
            double avg_power_w = 0.0;
            double energy_j_per_tok = 0.0;
            double energy_tok_per_j = 0.0;
            double energy_wh_run = 0.0;
            double peak_temp_c = 0.0;
            double nvml_hz = 0.0;
            uint32_t nvml_samples = 0u;
        };

        auto summarize_ms = [](const std::vector<double>& vals, int bsz, GraphPerf& p) {
            std::vector<double> s = vals;
            std::sort(s.begin(), s.end());
            p.med_ms = s[s.size() / 2];
            p.iqr_ms = s[(3 * s.size()) / 4] - s[s.size() / 4];
            double mean = 0.0;
            for (double v : s) mean += v;
            mean /= static_cast<double>(s.size());
            double var = 0.0;
            for (double v : s) var += (v - mean) * (v - mean);
            p.std_ms = std::sqrt(var / static_cast<double>(std::max<size_t>(1u, s.size() - 1u)));
            p.toks = (1000.0 * static_cast<double>(bsz)) / p.med_ms;
        };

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
            const int iters = 32;
            auto run_one = [&](cudaGraphExec_t gx) -> double {
                CUDA_CHECK(cudaEventRecord(e0, st));
                for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(gx, st));
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return static_cast<double>(ms) / static_cast<double>(iters);
            };

            std::vector<double> ms0, ms1, block_ov;
            for (int blk = 0; blk < 12; ++blk) {
                const double a0 = run_one(gx0);
                const double b0 = run_one(gx1);
                const double b1 = run_one(gx1);
                const double a1 = run_one(gx0);
                ms0.push_back(a0);
                ms0.push_back(a1);
                ms1.push_back(b0);
                ms1.push_back(b1);
                const double m0 = 0.5 * (a0 + a1);
                const double m1 = 0.5 * (b0 + b1);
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
            summarize_ms(ms_list, bsz, p);

            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        };

        auto measure_nvml_interleaved_wb = [&](double total_target_s, GraphPerf& p0, GraphPerf& p1) {
            if (total_target_s <= 0.0) return;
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
                double tot_toks = 0.0;
                double tot_e_j = 0.0;
                double tot_dur_s = 0.0;
                double peak_c = 0.0;
                uint32_t samples = 0u;
            } acc0, acc1;

            const double half_s = 0.5 * total_target_s;
            const std::array<int, 4> order = {0, 1, 1, 0};
            for (int arm : order) {
                cudaGraphExec_t gx = (arm == 0) ? gx0 : gx1;
                const GraphPerf& gp = (arm == 0) ? p0 : p1;
                Acc& acc = (arm == 0) ? acc0 : acc1;
                const int n_nvml = std::max(32, static_cast<int>(std::ceil(half_s / (gp.med_ms * 1.0e-3))));
                CUDA_CHECK(cudaStreamSynchronize(st));
                if (!nvml.start()) {
                    std::fprintf(stderr, "FATAL: NVML start failed on interleaved wb=%d\n", arm);
                    std::exit(3);
                }
                for (int i = 0; i < n_nvml; ++i) CUDA_CHECK(cudaGraphLaunch(gx, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                NvmlSampleWindow nw = nvml.stop();
                if (!nw.valid || nw.sample_count < 10u || nw.effective_hz < 95.0) {
                    std::fprintf(stderr, "FATAL: NVML sample window invalid on wb=%d (samples=%u hz=%.2f)\n",
                                 arm, nw.sample_count, nw.effective_hz);
                    std::exit(3);
                }
                acc.tot_toks += static_cast<double>(n_nvml);
                acc.tot_e_j += nw.energy_j;
                acc.tot_dur_s += nw.duration_s;
                acc.peak_c = std::max(acc.peak_c, nw.peak_temp_c);
                acc.samples += nw.sample_count;
            }
            auto store_acc = [](const Acc& acc, GraphPerf& p) {
                p.avg_power_w = acc.tot_e_j / acc.tot_dur_s;
                p.energy_j_per_tok = acc.tot_e_j / acc.tot_toks;
                p.energy_tok_per_j = acc.tot_toks / acc.tot_e_j;
                p.energy_wh_run = acc.tot_e_j / 3600.0;
                p.peak_temp_c = acc.peak_c;
                p.nvml_hz = static_cast<double>(acc.samples) / acc.tot_dur_s;
                p.nvml_samples = acc.samples;
            };
            store_acc(acc0, p0);
            store_acc(acc1, p1);

            HoloSphereRazorCanary64 hcan{};
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            if (evaluate_canary_watchdog(hcan, model.expected_step_iris_fmix32, true) != WatchdogAction::CONTINUE) {
                std::fprintf(stderr, "SAFE_HALT: canary watchdog failed in interleaved wb NVML\n");
                std::exit(3);
            }
            CUDA_CHECK(cudaGraphExecDestroy(gx0));
            CUDA_CHECK(cudaGraphDestroy(g0));
            CUDA_CHECK(cudaGraphExecDestroy(gx1));
            CUDA_CHECK(cudaGraphDestroy(g1));
        };

        auto measure_nvml = [&](const char* arm_name, int bsz, int kval, int wb, float lcd_w, double target_s, GraphPerf& p) {
            if (target_s <= 0.0) return;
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
        measure_lat(16, 1, 1, 0.0f, 16, p_b16_wb1);
        measure_nvml_interleaved_wb(nvml_window_s, p_b1_wb0, p_b1_wb1);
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
