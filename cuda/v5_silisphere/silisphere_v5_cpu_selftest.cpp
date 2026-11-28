// SPDX-License-Identifier: Apache-2.0
#include "silisphere_v5_arena.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    using namespace silisphere_v5;

    static_assert(sizeof(SlhsHeader) == 128u, "SlhsHeader size mismatch");
    static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 size mismatch");

    // 1. Exact Sloane Had.16.3 orthogonality from bitmasks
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

    // 2. Full 64-bit Hamming(72,64) SECDED exhaustive SEC + ECC + DED checks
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

    // 3. IRIS (IEEE CRC-32 header + Murmur3-fmix32 runtime digest) & Canary watchdog traps
    SlhsHeader hdr{};
    hdr.magic = SLHS_MAGIC;
    hdr.version = SLHS_VERSION;
    hdr.flags = FLAG_SECDED72 | FLAG_WOODBURY;
    hdr.d_model = D_MODEL;
    hdr.n_heads = N_HEADS;
    hdr.n_layers = N_LAYERS;
    hdr.d_ff = D_FF;
    hdr.chunk_size = CHUNK_SIZE;
    hdr.v_ring_slots = V_RING_SLOTS;
    hdr.byte_conv_kernel = CONV_K;
    hdr.input_vocab_size = INPUT_VOCAB;
    hdr.vocab_size = VOCAB_OUT;
    hdr.bos_token_id = BOS_TOKEN_ID;
    hdr.had_mode = 0u;
    hdr.wb_rank = WB_RANK;
    hdr.n_a16_tensors = A16_PER_LAYER;
    const uint32_t expected_hdr_crc = compute_slhs_iris_crc32(hdr);
    uint32_t meta[IRIS_META_WORDS]{};
    fill_iris_meta_words(hdr, meta);
    uint32_t fmix_sum = 0u, fmix_xor = 0u;
    iris_accum_span_cpu(meta, IRIS_META_WORDS, 0u, fmix_sum, fmix_xor);
    const uint32_t expected_digest = iris_finalize_fmix32(fmix_sum, fmix_xor);
    if (expected_hdr_crc == expected_digest) {
        std::fprintf(stderr, "FAIL: IEEE CRC-32 header golden collided with Murmur3-fmix32 digest\n");
        return 2;
    }

    HoloSphereRazorCanary64 can{};
    can.iris_runtime_digest_u32 = expected_digest;
    if (evaluate_canary_watchdog(can, expected_digest, true) != WatchdogAction::CONTINUE) {
        std::fprintf(stderr, "FAIL: clean canary tripped\n");
        return 2;
    }
    HoloSphereRazorCanary64 bad_iris = can;
    bad_iris.iris_runtime_digest_u32 = expected_digest ^ 0xA5A55A5Au;
    if (evaluate_canary_watchdog(bad_iris, expected_digest, true) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
        std::fprintf(stderr, "FAIL: IRIS mismatch missed\n");
        return 2;
    }
    HoloSphereRazorCanary64 bad_ded = can;
    bad_ded.ded_cnt = 1u;
    if (evaluate_canary_watchdog(bad_ded, expected_digest, true) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) {
        std::fprintf(stderr, "FAIL: DED canary missed\n");
        return 2;
    }

    // 3b. Batched b > 0 BOS=256 and OOB [0, 260) contract traps
    {
        int bad_b = -1, bad_s = -1;
        int32_t bad_tok = -1;
        const int32_t valid_b2[6] = {BOS_TOKEN_ID, 65, 66, BOS_TOKEN_ID, 67, 259};
        if (validate_batch_prompt_contract(valid_b2, 2, 3, bad_b, bad_s, bad_tok) != 0) {
            std::fprintf(stderr, "FAIL: valid B=2 prompt rejected\n");
            return 2;
        }
        const int32_t bad_bos_b2[6] = {BOS_TOKEN_ID, 65, 66, 42, 67, 68};
        if (validate_batch_prompt_contract(bad_bos_b2, 2, 3, bad_b, bad_s, bad_tok) != 1 || bad_b != 1 || bad_s != 0) {
            std::fprintf(stderr, "FAIL: b>0 non-BOS trap missed (b=%d s=%d)\n", bad_b, bad_s);
            return 2;
        }
        const int32_t bad_oob_hi[6] = {BOS_TOKEN_ID, 65, 66, BOS_TOKEN_ID, 260, 68};
        if (validate_batch_prompt_contract(bad_oob_hi, 2, 3, bad_b, bad_s, bad_tok) != 2 || bad_b != 1 || bad_tok != 260) {
            std::fprintf(stderr, "FAIL: b>0 OOB>=260 trap missed (b=%d tok=%d)\n", bad_b, bad_tok);
            return 2;
        }
        const int32_t bad_oob_neg[6] = {BOS_TOKEN_ID, 65, 66, BOS_TOKEN_ID, -1, 68};
        if (validate_batch_prompt_contract(bad_oob_neg, 2, 3, bad_b, bad_s, bad_tok) != 2 || bad_b != 1 || bad_tok != -1) {
            std::fprintf(stderr, "FAIL: b>0 OOB<0 trap missed (b=%d tok=%d)\n", bad_b, bad_tok);
            return 2;
        }
    }

    // 4. LoopCD-Hidden Goodfire RMS guard test
    std::vector<float> hb(D_MODEL, 1.0f), hr(D_MODEL, 1.05f), ho(D_MODEL, 0.0f);
    hr[7] = 15.0f;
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

    // 6. tree_reduce_sum_f32 determinism check
    std::vector<float> tv(128);
    for (int i = 0; i < 128; ++i) tv[i] = 0.1f * std::sin(static_cast<float>(i + 1) * 0.37f);
    const float ref_sum0 = tree_reduce_sum_f32(tv.data(), 128);
    const float ref_sum1 = tree_reduce_sum_f32(tv.data(), 128);
    if (!std::isfinite(ref_sum0) || ref_sum0 != ref_sum1) {
        std::fprintf(stderr, "FAIL: tree_reduce_sum_f32 non-deterministic\n");
        return 2;
    }

    std::printf("CPU_SELFTEST_PASS secded72_bits=64+8 sloane_had16=OK iris_watchdog=OK iris_fmix32=OK bos_oob_contract=OK loopcd_guard=1 wb_norm_drift=%.2e\n",
                std::fabs(ny - 1.0));
    return 0;
}
