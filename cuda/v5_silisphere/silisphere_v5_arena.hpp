#ifndef SILISPHERE_V5_ARENA_HPP
#define SILISPHERE_V5_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace silisphere_v5 {

inline constexpr uint32_t SLHS_MAGIC = 0x534C4853u;  // "SLHS"
inline constexpr uint32_t SLHS_VERSION = 1u;
inline constexpr uint32_t FLAG_SECDED72 = 1u << 0;
inline constexpr uint32_t FLAG_WOODBURY = 1u << 1;

inline constexpr int D_MODEL = 512;
inline constexpr int N_HEADS = 16;
inline constexpr int HEAD_DIM = 32;
inline constexpr int N_SPINORS = 128;
inline constexpr int N_LAYERS = 6;
inline constexpr int D_FF = 800;
inline constexpr int CHUNK_SIZE = 32;
inline constexpr int V_RING_SLOTS = 8;
inline constexpr int CONV_K = 4;
inline constexpr int INPUT_VOCAB = 260;
inline constexpr int VOCAB_OUT = 256;
inline constexpr int BOS_TOKEN_ID = 256;
inline constexpr int WB_RANK = 4;
inline constexpr int A16_PER_LAYER = 9;
inline constexpr uint32_t IRIS_WEYL_MIX = 0x9E3779B9u;
inline constexpr int IRIS_META_WORDS = 25;

#ifdef __CUDACC__
#define SILI_HD __host__ __device__ __forceinline__
#else
#define SILI_HD inline
#endif

// On-device runtime IRIS digest: indexed Murmur3-fmix32 (acc_sum, acc_xor) reduction over
// constant metadata + GPU weight buffers (used by inject_byteconv4_sm86; golden step/full
// digests e.g. 0xdfaf7365). By contrast, .slhs header/payload fields iris_golden_crc32 and
// total_payload_crc32 use 0xEDB88320 IEEE CRC-32 via crc32_ieee().
SILI_HD uint32_t iris_fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

SILI_HD void iris_accum_word(uint32_t global_idx, uint32_t word, uint32_t& acc_sum, uint32_t& acc_xor) noexcept {
    acc_sum += iris_fmix32(global_idx ^ word ^ IRIS_WEYL_MIX);
    acc_xor ^= iris_fmix32((global_idx * IRIS_WEYL_MIX) ^ ~word);
}

SILI_HD uint32_t iris_finalize_fmix32(uint32_t acc_sum, uint32_t acc_xor) noexcept {
    return iris_fmix32(acc_sum ^ acc_xor ^ IRIS_WEYL_MIX);
}

struct IrisSegDesc {
    const uint32_t* ptr;
    uint32_t n_words;
    uint32_t base_offset;
};

inline constexpr std::array<int, A16_PER_LAYER> LAYER_OUT_DIMS = {
    512, 512, 48, 512, 384, 512, 800, 800, 512
};
inline constexpr std::array<int, A16_PER_LAYER> LAYER_IN_DIMS = {
    512, 512, 512, 512, 512, 512, 512, 512, 800
};
inline constexpr std::array<const char*, A16_PER_LAYER> LAYER_NAMES = {
    "w_q_ring", "w_k_ring", "w_ring_ctrl", "w_mem_out",
    "w_omega", "w_cell_out", "ffn.w_gate", "ffn.w_up", "ffn.w_down"
};

// Exact bitmask per row (bit c = 1 iff Sloane Had.16.3[r][c] == -1)
inline constexpr std::array<uint16_t, 16> SLOANE_HAD16_3_NEG_MASKS = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u,
    0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu,
    0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};

enum class WatchdogAction : uint32_t {
    CONTINUE = 0u,
    RAMP_SLEW_CAPPED = 1u,
    SAFE_HALT_DED_ROLLBACK = 2u,
    SAFE_HALT_DEADLINE_OVERRUN = 3u,
    SAFE_HALT_BOS_CONTRACT = 4u,
    SAFE_HALT_RICCATI_INSTABILITY = 5u,
    REFUSAL_WORK_EXHAUSTED = 6u
};

struct alignas(64) SlhsHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_layers;
    uint32_t d_ff;
    uint32_t chunk_size;
    uint32_t v_ring_slots;
    uint32_t byte_conv_kernel;
    uint32_t input_vocab_size;
    uint32_t vocab_size;
    uint32_t bos_token_id;
    uint32_t had_mode;           // 0 = Block-H4, 1 = Sloane Had.16.3
    uint32_t wb_rank;
    uint32_t n_a16_tensors;
    float cayley_t;
    float s_gamma;
    float s_eta;
    float wb_alpha;
    float loopcd_w;
    float goodfire_rms_thresh;
    uint32_t iris_golden_crc32;
    uint32_t total_payload_crc32;
    uint64_t payload_bytes;
    uint32_t reserved[6];
};
static_assert(sizeof(SlhsHeader) == 128u, "SlhsHeader must be 128 bytes");

struct alignas(64) HoloSphereRazorCanary64 {
    uint64_t iris_state;
    uint64_t checksum;
    uint32_t sec_cnt;
    uint32_t ded_cnt;
    uint32_t poisoned;
    uint32_t step_ctr;
    uint32_t u4_passes;
    uint32_t wb_applied;
    uint32_t iris_runtime_digest_u32;
    uint32_t iris_mismatch_count_u32;
    uint32_t last_syndrome_u32;
    uint32_t reserved_u32[3];
};
static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 must be 64 bytes");

inline uint32_t crc32_ieee(const void* data, size_t len, uint32_t init = 0u) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = init ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

inline uint32_t f32_to_u32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

inline void fill_iris_meta_words(const SlhsHeader& hdr, uint32_t out_meta[IRIS_META_WORDS]) noexcept {
    out_meta[0] = hdr.magic;
    out_meta[1] = hdr.version;
    out_meta[2] = hdr.flags;
    out_meta[3] = hdr.d_model;
    out_meta[4] = hdr.n_heads;
    out_meta[5] = hdr.n_layers;
    out_meta[6] = hdr.d_ff;
    out_meta[7] = hdr.chunk_size;
    out_meta[8] = hdr.v_ring_slots;
    out_meta[9] = hdr.byte_conv_kernel;
    out_meta[10] = hdr.input_vocab_size;
    out_meta[11] = hdr.vocab_size;
    out_meta[12] = hdr.bos_token_id;
    out_meta[13] = hdr.had_mode;
    out_meta[14] = hdr.wb_rank;
    out_meta[15] = hdr.n_a16_tensors;
    out_meta[16] = f32_to_u32_bits(hdr.cayley_t);
    out_meta[17] = f32_to_u32_bits(hdr.s_gamma);
    out_meta[18] = f32_to_u32_bits(hdr.s_eta);
    out_meta[19] = f32_to_u32_bits(hdr.wb_alpha);
    out_meta[20] = f32_to_u32_bits(hdr.loopcd_w);
    out_meta[21] = f32_to_u32_bits(hdr.goodfire_rms_thresh);
    out_meta[22] = hdr.total_payload_crc32;
    out_meta[23] = static_cast<uint32_t>(hdr.payload_bytes & 0xFFFFFFFFull);
    out_meta[24] = static_cast<uint32_t>(hdr.payload_bytes >> 32);
}

inline uint32_t compute_slhs_iris_crc32(const SlhsHeader& hdr) noexcept {
    uint32_t words[IRIS_META_WORDS]{};
    fill_iris_meta_words(hdr, words);
    return crc32_ieee(words, sizeof(words));
}

inline void iris_accum_span_cpu(const void* data, size_t n_words, uint32_t base_offset, uint32_t& acc_sum, uint32_t& acc_xor) noexcept {
    const auto* w = static_cast<const uint32_t*>(data);
    for (size_t i = 0; i < n_words; ++i) {
        iris_accum_word(base_offset + static_cast<uint32_t>(i), w[i], acc_sum, acc_xor);
    }
}

inline WatchdogAction evaluate_canary_watchdog(
    const HoloSphereRazorCanary64& canary,
    uint32_t expected_iris_digest,
    bool check_iris
) noexcept {
    if (canary.ded_cnt > 0u || canary.poisoned != 0u) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    if (check_iris && canary.iris_runtime_digest_u32 != expected_iris_digest) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    if (canary.iris_mismatch_count_u32 > 0u) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    return WatchdogAction::CONTINUE;
}

// Validate BOS=256 at s==0 and [0, INPUT_VOCAB) bounds across all batch rows 0 <= b < B.
// Returns 0 if valid, 1 on BOS violation, 2 on OOB token violation.
inline int validate_batch_prompt_contract(
    const int32_t* tok_ids,
    int B,
    int n_steps,
    int& bad_b,
    int& bad_s,
    int32_t& bad_tok
) noexcept {
    if (!tok_ids || B <= 0 || n_steps <= 0) {
        bad_b = 0;
        bad_s = 0;
        bad_tok = -1;
        return 2;
    }
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < n_steps; ++s) {
            const int32_t tid_v = tok_ids[static_cast<size_t>(b) * static_cast<size_t>(n_steps) + static_cast<size_t>(s)];
            if (s == 0 && tid_v != BOS_TOKEN_ID) {
                bad_b = b;
                bad_s = s;
                bad_tok = tid_v;
                return 1;
            }
            if (tid_v < 0 || tid_v >= INPUT_VOCAB) {
                bad_b = b;
                bad_s = s;
                bad_tok = tid_v;
                return 2;
            }
        }
    }
    return 0;
}

// Canonical IEEE float binary tree sum in groups of 128 elements (0 ULP drift target)
inline float tree_reduce_sum_f32(const float* vals, int count) noexcept {
    if (count <= 0) return 0.0f;
    std::vector<float> buf(vals, vals + count);
    int n = count;
    while (n > 1) {
        int next_n = 0;
        for (int i = 0; i < n; i += 2) {
            if (i + 1 < n) {
                buf[next_n++] = buf[i] + buf[i + 1];
            } else {
                buf[next_n++] = buf[i];
            }
        }
        n = next_n;
    }
    return buf[0];
}

// 5-bit Extended Hamming [16, 11, 4] nibble LSB check
inline uint32_t a16_syndrome5_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    const uint32_t px = (w0 ^ w1) & 0x11111111u;
    const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(px)) & 1u;
    const uint32_t s0 = static_cast<uint32_t>(__builtin_popcount(px & 0x10101010u)) & 1u;
    const uint32_t s1 = static_cast<uint32_t>(__builtin_popcount(px & 0x11001100u)) & 1u;
    const uint32_t s2 = static_cast<uint32_t>(__builtin_popcount(px & 0x11110000u)) & 1u;
    const uint32_t s3 = static_cast<uint32_t>(__builtin_popcount(w1 & 0x11111111u)) & 1u;
    return p0 | (s0 << 1) | (s1 << 2) | (s2 << 3) | (s3 << 4);
}

// Full 64-bit Hamming(72, 64) SECDED encoder & decoder
inline uint8_t secded72_encode_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t p7 = 0u;
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        p7 |= (pk << k);
    }
    const uint32_t pall = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(p7)) & 1u;
    return static_cast<uint8_t>(p7 | (pall << 7));
}

inline int secded72_decode_heal_cpu(uint64_t& w64, uint8_t ecc8) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t syn = static_cast<uint32_t>(ecc8 & 0x7Fu);
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        syn ^= (pk << k);
    }
    const uint32_t perr = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(ecc8)) & 1u;
    if (syn == 0u && perr == 0u) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__builtin_clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        w64 ^= (1ULL << bit);
        return 1;
    }
    return 2;
}

// Pure-CPU LoopCD-Hidden with Goodfire RMS outlier guard (normalized S^{D-1} safe)
inline int loopcd_hidden_cpu(
    const float* h_b,
    const float* h_r,
    float* h_out,
    int dim,
    float omega,
    float rms_thresh
) noexcept {
    if (!h_b || !h_r || !h_out || dim <= 0 || !std::isfinite(omega) || !std::isfinite(rms_thresh) || rms_thresh <= 0.0f) {
        return -1;
    }
    double sum_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        if (!std::isfinite(h_b[i]) || !std::isfinite(h_r[i])) return -2;
        const double d = static_cast<double>(h_r[i]) - static_cast<double>(h_b[i]);
        sum_sq += d * d;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(dim)));
    const float cap = rms * rms_thresh;
    int guarded = 0;
    for (int i = 0; i < dim; ++i) {
        const float d = h_r[i] - h_b[i];
        if (rms > 1.0e-12f && std::fabs(d) > cap) {
            h_out[i] = h_r[i];
            ++guarded;
        } else {
            h_out[i] = h_r[i] + omega * d;
        }
    }
    return guarded;
}

// Compute 8x8 Woodbury inverse M^{-1} = (I_8 - 0.5 * alpha * V^T U)^{-1} (256 B)
inline bool compute_woodbury_inv8_cpu(
    const float* wb_a,   // [D, 4]
    const float* wb_b,   // [D, 4]
    int dim,
    float alpha,
    float out_inv_64[64]
) noexcept {
    double aug[8][16]{};
    for (int r = 0; r < 8; ++r) aug[r][8 + r] = 1.0;

    auto u_col = [&](int col, int i) noexcept -> double {
        return (col < 4) ? static_cast<double>(wb_b[i * 4 + col]) : -static_cast<double>(wb_a[i * 4 + (col - 4)]);
    };
    auto v_col = [&](int row, int i) noexcept -> double {
        return (row < 4) ? static_cast<double>(wb_a[i * 4 + row]) : static_cast<double>(wb_b[i * 4 + (row - 4)]);
    };

    const double half_a = 0.5 * static_cast<double>(alpha);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            double dot = 0.0;
            for (int i = 0; i < dim; ++i) {
                dot += v_col(r, i) * u_col(c, i);
            }
            aug[r][c] = ((r == c) ? 1.0 : 0.0) - half_a * dot;
        }
    }

    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double best = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double cand = std::fabs(aug[r][col]);
            if (cand > best) {
                best = cand;
                piv = r;
            }
        }
        if (!(best > 1.0e-12)) return false;
        if (piv != col) {
            for (int j = 0; j < 16; ++j) std::swap(aug[col][j], aug[piv][j]);
        }
        const double inv_p = 1.0 / aug[col][col];
        for (int j = 0; j < 16; ++j) aug[col][j] *= inv_p;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = aug[r][col];
            for (int j = 0; j < 16; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            out_inv_64[r * 8 + c] = static_cast<float>(aug[r][8 + c]);
        }
    }
    return true;
}

inline void cayley_woodbury_r4_cpu(
    const float* x_in,
    const float* wb_a,
    const float* wb_b,
    const float m_inv_64[64],
    float* y_out,
    float alpha,
    int dim
) noexcept {
    double p[8]{};
    for (int i = 0; i < dim; ++i) {
        const double xi = x_in[i];
        for (int k = 0; k < 4; ++k) {
            p[k] += static_cast<double>(wb_a[i * 4 + k]) * xi;
            p[4 + k] += static_cast<double>(wb_b[i * 4 + k]) * xi;
        }
    }
    double c[8]{};
    for (int r = 0; r < 8; ++r) {
        double s = 0.0;
        for (int k = 0; k < 8; ++k) s += static_cast<double>(m_inv_64[r * 8 + k]) * p[k];
        c[r] = static_cast<double>(alpha) * s;
    }
    for (int i = 0; i < dim; ++i) {
        double delta = 0.0;
        for (int k = 0; k < 4; ++k) {
            delta += static_cast<double>(wb_b[i * 4 + k]) * c[k] - static_cast<double>(wb_a[i * 4 + k]) * c[4 + k];
        }
        y_out[i] = static_cast<float>(static_cast<double>(x_in[i]) + delta);
    }
}

struct NvmlSampleWindow {
    bool valid = false;
    double avg_power_w = 0.0;
    double peak_temp_c = 0.0;
    double duration_s = 0.0;
    double energy_wh = 0.0;
    double energy_j = 0.0;
    double effective_hz = 0.0;
    uint32_t sample_count = 0u;
};

class NvmlSampler100Hz {
public:
    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        if (!fn_init_ || !fn_dev_ || !fn_pow_ || !fn_tmp_) return false;
        if (fn_init_() != 0) return false;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) return false;
        ready_ = true;
        return true;
    }

    bool start() {
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        peak_c_ = 0.0;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0, tc = 0;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                if (fn_pow_(dev_, &mw) == 0 && mw > 0) {
                    samples_t_mw_.emplace_back(t_s, mw);
                }
                if (fn_tmp_(dev_, 0, &tc) == 0) {
                    peak_c_ = std::max(peak_c_, static_cast<double>(tc));
                }
                next_tick += std::chrono::milliseconds(10);
                const auto after = std::chrono::steady_clock::now();
                if (next_tick <= after) {
                    next_tick = after + std::chrono::milliseconds(10);
                }
                std::this_thread::sleep_until(next_tick);
            }
        });
        return true;
    }

    NvmlSampleWindow stop() {
        NvmlSampleWindow out{};
        if (!ready_) return out;
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        const auto t1 = std::chrono::steady_clock::now();
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.peak_temp_c = peak_c_;
        if (samples_t_mw_.size() >= 2u) {
            double e_j = 0.0;
            const double first_w = static_cast<double>(samples_t_mw_.front().second) * 1.0e-3;
            const double last_w = static_cast<double>(samples_t_mw_.back().second) * 1.0e-3;
            if (samples_t_mw_.front().first > 0.0) e_j += first_w * samples_t_mw_.front().first;
            for (size_t i = 1u; i < samples_t_mw_.size(); ++i) {
                const double dt = std::max(0.0, samples_t_mw_[i].first - samples_t_mw_[i - 1u].first);
                const double p0 = static_cast<double>(samples_t_mw_[i - 1u].second) * 1.0e-3;
                const double p1 = static_cast<double>(samples_t_mw_[i].second) * 1.0e-3;
                e_j += 0.5 * (p0 + p1) * dt;
            }
            if (out.duration_s > samples_t_mw_.back().first) {
                e_j += last_w * (out.duration_s - samples_t_mw_.back().first);
            }
            out.energy_j = e_j;
            out.avg_power_w = e_j / out.duration_s;
        } else {
            out.avg_power_w = static_cast<double>(samples_t_mw_[0].second) * 1.0e-3;
            out.energy_j = out.avg_power_w * out.duration_s;
        }
        out.energy_wh = out.energy_j / 3600.0;
        out.valid = (out.sample_count >= 10u);
        return out;
    }

    void shutdown() {
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        if (ready_ && fn_shut_) fn_shut_();
        if (handle_) dlclose(handle_);
        handle_ = nullptr;
        dev_ = nullptr;
        ready_ = false;
    }

private:
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::chrono::steady_clock::time_point t0_;
    std::vector<std::pair<double, unsigned int>> samples_t_mw_;
    double peak_c_ = 0.0;
};

struct SlhsA16TensorHost {
    int out_dim = 0;
    int in_dim = 0;
    std::vector<uint64_t> w_u64;     // [out_dim * (in_dim / 16)]
    std::vector<uint32_t> w_sc_ecc;  // [out_dim * (in_dim / 32)]: lo16=fp16 scale, hi16=(ecc1<<8)|ecc0
};

struct SlhsLayerHost {
    std::vector<float> omega_scale;  // [128]
    std::vector<float> w_q_fast;     // [16 * 32 * 32]
    std::vector<float> alpha_cell;   // [512]
    std::vector<float> alpha_ring;   // [512]
    std::vector<float> alpha_mlp;    // [512]
    std::vector<float> wb_a;         // [512 * 4]
    std::vector<float> wb_b;         // [512 * 4]
    std::array<float, 64> wb_inv{};
    std::array<SlhsA16TensorHost, A16_PER_LAYER> a16;
};

struct SlhsModelHost {
    SlhsHeader hdr{};
    std::vector<float> conv_w;       // [512 * 4]
    std::vector<uint16_t> monarch_b1;// [16 * 16 * 32] FP16
    std::vector<uint16_t> monarch_b2;// [16 * 16 * 16] FP16
    std::vector<uint16_t> monarch_b3;// [16 * 16 * 16] FP16
    std::vector<uint16_t> byte_bias; // [256] FP16
    std::array<SlhsLayerHost, N_LAYERS> layers;
};

inline bool load_slhs_file(const std::string& path, SlhsModelHost& out, std::string& err_msg) {
    std::ifstream fh(path, std::ios::binary | std::ios::ate);
    if (!fh.is_open()) {
        err_msg = "SLHS_OPEN_FAIL";
        return false;
    }
    const std::streamsize fsize = fh.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(SlhsHeader))) {
        err_msg = "SLHS_TRUNCATED_HEADER";
        return false;
    }
    fh.seekg(0, std::ios::beg);
    if (!fh.read(reinterpret_cast<char*>(&out.hdr), sizeof(SlhsHeader))) {
        err_msg = "SLHS_READ_HEADER_FAIL";
        return false;
    }
    if (out.hdr.magic != SLHS_MAGIC || out.hdr.version != SLHS_VERSION) {
        err_msg = "SLHS_BAD_MAGIC_OR_VERSION";
        return false;
    }
    if (out.hdr.d_model != D_MODEL || out.hdr.n_heads != N_HEADS || out.hdr.n_layers != N_LAYERS ||
        out.hdr.d_ff != D_FF || out.hdr.chunk_size != CHUNK_SIZE || out.hdr.v_ring_slots != V_RING_SLOTS ||
        out.hdr.byte_conv_kernel != CONV_K || out.hdr.input_vocab_size != INPUT_VOCAB ||
        out.hdr.vocab_size != VOCAB_OUT || out.hdr.bos_token_id != BOS_TOKEN_ID ||
        out.hdr.had_mode > 1u || out.hdr.wb_rank != WB_RANK || out.hdr.n_a16_tensors != A16_PER_LAYER) {
        err_msg = "SLHS_SHAPE_CONTRACT_MISMATCH";
        return false;
    }
    if (compute_slhs_iris_crc32(out.hdr) != out.hdr.iris_golden_crc32) {
        err_msg = "SLHS_IRIS_GOLDEN_CRC_MISMATCH";
        return false;
    }
    if (static_cast<uint64_t>(fsize) != sizeof(SlhsHeader) + out.hdr.payload_bytes) {
        err_msg = "SLHS_PAYLOAD_SIZE_MISMATCH";
        return false;
    }
    std::vector<uint8_t> payload(static_cast<size_t>(out.hdr.payload_bytes));
    if (!payload.empty() && !fh.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) {
        err_msg = "SLHS_PAYLOAD_READ_FAIL";
        return false;
    }
    if (crc32_ieee(payload.data(), payload.size()) != out.hdr.total_payload_crc32) {
        err_msg = "SLHS_PAYLOAD_CRC32_MISMATCH";
        return false;
    }

    size_t off = 0u;
    auto take = [&](void* dst, size_t nbytes) -> bool {
        if (off + nbytes > payload.size()) return false;
        std::memcpy(dst, payload.data() + off, nbytes);
        off += nbytes;
        return true;
    };

    out.conv_w.resize(D_MODEL * CONV_K);
    out.monarch_b1.resize(16 * 16 * 32);
    out.monarch_b2.resize(16 * 16 * 16);
    out.monarch_b3.resize(16 * 16 * 16);
    out.byte_bias.resize(VOCAB_OUT);
    if (!take(out.conv_w.data(), out.conv_w.size() * sizeof(float)) ||
        !take(out.monarch_b1.data(), out.monarch_b1.size() * sizeof(uint16_t)) ||
        !take(out.monarch_b2.data(), out.monarch_b2.size() * sizeof(uint16_t)) ||
        !take(out.monarch_b3.data(), out.monarch_b3.size() * sizeof(uint16_t)) ||
        !take(out.byte_bias.data(), out.byte_bias.size() * sizeof(uint16_t))) {
        err_msg = "SLHS_GLOBAL_PARSE_FAIL";
        return false;
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        auto& ly = out.layers[l];
        ly.omega_scale.resize(N_SPINORS);
        ly.w_q_fast.resize(N_HEADS * HEAD_DIM * HEAD_DIM);
        ly.alpha_cell.resize(D_MODEL);
        ly.alpha_ring.resize(D_MODEL);
        ly.alpha_mlp.resize(D_MODEL);
        ly.wb_a.resize(D_MODEL * WB_RANK);
        ly.wb_b.resize(D_MODEL * WB_RANK);
        if (!take(ly.omega_scale.data(), ly.omega_scale.size() * sizeof(float)) ||
            !take(ly.w_q_fast.data(), ly.w_q_fast.size() * sizeof(float)) ||
            !take(ly.alpha_cell.data(), ly.alpha_cell.size() * sizeof(float)) ||
            !take(ly.alpha_ring.data(), ly.alpha_ring.size() * sizeof(float)) ||
            !take(ly.alpha_mlp.data(), ly.alpha_mlp.size() * sizeof(float)) ||
            !take(ly.wb_a.data(), ly.wb_a.size() * sizeof(float)) ||
            !take(ly.wb_b.data(), ly.wb_b.size() * sizeof(float))) {
            err_msg = "SLHS_LAYER_VEC_PARSE_FAIL";
            return false;
        }
        if (!compute_woodbury_inv8_cpu(ly.wb_a.data(), ly.wb_b.data(), D_MODEL, out.hdr.wb_alpha, ly.wb_inv.data())) {
            err_msg = "SLHS_WOODBURY_SINGULAR";
            return false;
        }
        for (int t = 0; t < A16_PER_LAYER; ++t) {
            auto& ten = ly.a16[t];
            ten.out_dim = LAYER_OUT_DIMS[t];
            ten.in_dim = LAYER_IN_DIMS[t];
            const size_t n_u64 = static_cast<size_t>(ten.out_dim) * static_cast<size_t>(ten.in_dim / 16);
            const size_t n_g32 = static_cast<size_t>(ten.out_dim) * static_cast<size_t>(ten.in_dim / 32);
            ten.w_u64.resize(n_u64);
            ten.w_sc_ecc.resize(n_g32);
            if (!take(ten.w_u64.data(), n_u64 * sizeof(uint64_t)) ||
                !take(ten.w_sc_ecc.data(), n_g32 * sizeof(uint32_t))) {
                err_msg = "SLHS_A16_TENSOR_PARSE_FAIL";
                return false;
            }
        }
    }
    if (off != payload.size()) {
        err_msg = "SLHS_TRAILING_BYTES";
        return false;
    }
    return true;
}

}  // namespace silisphere_v5

#endif  // SILISPHERE_V5_ARENA_HPP
