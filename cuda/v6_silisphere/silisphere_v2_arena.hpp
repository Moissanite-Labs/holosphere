#ifndef SILISPHERE_V2_ARENA_HPP
#define SILISPHERE_V2_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace silisphere_v2 {

inline constexpr uint32_t SLHS_MAGIC = 0x534C4853u;  // "SLHS"
inline constexpr uint32_t SLHS_VERSION = 2u;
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
inline constexpr uint32_t D16_SIGN_MASK_DEFAULT = 0x695Au;
inline constexpr float DCA_FLOOR_DEFAULT = 0.05f;
inline constexpr uint32_t IRIS_WEYL_MIX = 0x9E3779B9u;
inline constexpr int IRIS_META_WORDS = 25;
inline constexpr uint64_t MAX_SLHS_FILE_BYTES = 128ULL * 1024ULL * 1024ULL;
inline constexpr int T_CAP_DEFAULT = 8192;

#ifdef __CUDACC__
#define SILI2_HD __host__ __device__ __forceinline__
#else
#define SILI2_HD inline
#endif

SILI2_HD uint32_t iris_fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

SILI2_HD void iris_accum_word(uint32_t global_idx, uint32_t word, uint32_t& acc_sum, uint32_t& acc_xor) noexcept {
    acc_sum += iris_fmix32(global_idx ^ word ^ IRIS_WEYL_MIX);
    acc_xor ^= iris_fmix32((global_idx * IRIS_WEYL_MIX) ^ ~word);
}

SILI2_HD uint32_t iris_finalize_fmix32(uint32_t acc_sum, uint32_t acc_xor) noexcept {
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
    uint32_t had_mode;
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
    uint32_t d16_sign_mask;
    float dca_floor;
    uint32_t reserved[4];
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

SILI2_HD constexpr bool range_fits_u64(uint64_t off, uint64_t len, uint64_t limit) noexcept {
    return len <= limit && off <= (limit - len);
}

SILI2_HD constexpr float mesanet_gamma_cap(float eta) noexcept {
    return 0.9975f * (1.0f - 0.0025f * eta * eta);
}

SILI2_HD constexpr bool validate_step_pos(int pos, int t_cap) noexcept {
    return pos >= 0 && t_cap > 0 && pos < t_cap;
}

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

// ----------------------------------------------------------------------------
// 1. Exact 64-bit Hamming(72,64) SECDED (CPU + Device Shared Bitwise Layout)
// ----------------------------------------------------------------------------

SILI2_HD uint32_t popcount32_dev(uint32_t x) noexcept {
#ifdef __CUDA_ARCH__
    return static_cast<uint32_t>(__popc(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

SILI2_HD uint8_t secded72_encode32_pair(uint32_t w0, uint32_t w1) noexcept {
    const uint32_t klo[7] = {
        0x56AAAD5Bu, 0x9B33366Du, 0xE3C3C78Eu, 0x03FC07F0u, 0x03FFF800u, 0xFC000000u, 0x00000000u
    };
    const uint32_t khi[7] = {
        0xAB555555u, 0xCD999999u, 0xF1E1E1E1u, 0x01FE01FEu, 0x01FFFE00u, 0x01FFFFFFu, 0xFE000000u
    };
    uint32_t p7 = 0u;
    for (int k = 0; k < 7; ++k) {
        const uint32_t par = popcount32_dev((w0 & klo[k]) ^ (w1 & khi[k])) & 1u;
        p7 |= (par << static_cast<uint32_t>(k));
    }
    const uint32_t pall = (popcount32_dev(w0 ^ w1) ^ popcount32_dev(p7)) & 1u;
    return static_cast<uint8_t>(p7 | (pall << 7u));
}

SILI2_HD int secded72_check_and_heal32_pair(uint32_t& w0, uint32_t& w1, uint8_t ecc_in, uint32_t& out_syn) noexcept {
    const uint32_t klo[7] = {
        0x56AAAD5Bu, 0x9B33366Du, 0xE3C3C78Eu, 0x03FC07F0u, 0x03FFF800u, 0xFC000000u, 0x00000000u
    };
    const uint32_t khi[7] = {
        0xAB555555u, 0xCD999999u, 0xF1E1E1E1u, 0x01FE01FEu, 0x01FFFE00u, 0x01FFFFFFu, 0xFE000000u
    };
    const uint32_t p_in = static_cast<uint32_t>(ecc_in) & 0x7Fu;
    uint32_t syn7 = 0u;
    for (int k = 0; k < 7; ++k) {
        const uint32_t par = (popcount32_dev((w0 & klo[k]) ^ (w1 & khi[k])) ^ ((p_in >> k) & 1u)) & 1u;
        syn7 |= (par << static_cast<uint32_t>(k));
    }
    const uint32_t p_all = (popcount32_dev(w0 ^ w1) ^ popcount32_dev(static_cast<uint32_t>(ecc_in))) & 1u;
    out_syn = syn7 | (p_all << 7u);
    if (syn7 == 0u && p_all == 0u) return 0;
    if (p_all == 1u) {
        if (syn7 > 71u) return 2;  // Impossible single-bit syndrome in 72-bit codeword -> >=3-bit DED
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
        return 1;  // SEC healed
    }
    return 2;      // DED detected
}

// ----------------------------------------------------------------------------
// 2. Host Safe File Reader (O_NOFOLLOW + Ancestor Walk + fstat + CRC32)
// ----------------------------------------------------------------------------

inline bool check_no_symlink_ancestors(const std::string& path_str) noexcept {
    if (path_str.empty()) return false;
    std::string cur = path_str;
    while (cur.size() > 1u && cur.back() == '/') cur.pop_back();
    while (!cur.empty()) {
        struct stat st{};
        if (::lstat(cur.c_str(), &st) != 0) return false;
        if (S_ISLNK(st.st_mode)) return false;
        const size_t pos = cur.find_last_of('/');
        if (pos == std::string::npos || pos == 0u) break;
        cur.resize(pos);
    }
    return true;
}

inline bool read_regular_file_safe(
    const std::string& path,
    std::vector<uint8_t>& out_bytes,
    uint64_t max_bytes = MAX_SLHS_FILE_BYTES
) noexcept {
    out_bytes.clear();
    if (!check_no_symlink_ancestors(path)) return false;
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) return false;
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) return false;
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_bytes) return false;

    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_dev != st.st_dev || fst.st_ino != st.st_ino ||
        fst.st_size != st.st_size) {
        ::close(fd);
        return false;
    }
    const size_t fsz = static_cast<size_t>(fst.st_size);
    out_bytes.resize(fsz);
    size_t off = 0u;
    while (off < fsz) {
        const ssize_t n = ::read(fd, out_bytes.data() + off, std::min<size_t>(1u << 20, fsz - off));
        if (n <= 0) {
            ::close(fd);
            out_bytes.clear();
            return false;
        }
        off += static_cast<size_t>(n);
    }
    uint8_t extra = 0u;
    if (::read(fd, &extra, 1u) != 0) {
        ::close(fd);
        out_bytes.clear();
        return false;
    }
    ::close(fd);
    return true;
}

inline uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (abs_u < 0x38800000u) return static_cast<uint16_t>(sign);
    const uint32_t mant = (u & 0x007FFFFFu) | 0x00800000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t shifted = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t half_u = sign | (static_cast<uint32_t>(exp) << 10) | (shifted & 0x03FFu);
    if (rem > 0x1000u || (rem == 0x1000u && (half_u & 1u))) half_u += 1u;
    if ((half_u & 0x7FFFu) >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(half_u);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            uint32_t m = mant;
            int e = 127 - 14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct A16TensorHost {
    int out_dim = 0;
    int in_dim = 0;
    std::vector<uint64_t> w_u64;
    std::vector<uint32_t> w_sc_ecc;
};

struct LayerHost {
    std::array<float, N_SPINORS> omega_scale{};
    std::array<float, N_HEADS * 32 * 32> w_q_fast{};
    std::array<float, D_MODEL> alpha_cell{};
    std::array<float, D_MODEL> alpha_ring{};
    std::array<float, D_MODEL> alpha_mlp{};
    std::array<uint16_t, D_MODEL * WB_RANK> wb_a_f16{};
    std::array<uint16_t, D_MODEL * WB_RANK> wb_b_f16{};
    std::array<uint16_t, 16 * 16 * 32> m2_b1_f16{};
    std::array<uint16_t, 16 * 16 * 16> m2_b2_f16{};
    std::array<A16TensorHost, A16_PER_LAYER> a16{};
};

struct SlhsModelHost {
    SlhsHeader hdr{};
    std::array<float, D_MODEL * CONV_K> conv_w{};
    std::array<uint16_t, 16 * 16 * 32> monarch_b1_f16{};
    std::array<uint16_t, 16 * 16 * 16> monarch_b2_f16{};
    std::array<uint16_t, 16 * 16 * 16> monarch_b3_f16{};
    std::array<uint16_t, VOCAB_OUT> byte_bias_f16{};
    std::array<float, N_LAYERS * 4> dca_weights{};
    std::array<float, N_LAYERS> layer_gamma{};
    std::array<LayerHost, N_LAYERS> layers{};
    uint32_t expected_step_iris_fmix32 = 0u;
    uint32_t expected_full_iris_fmix32 = 0u;
};

inline bool load_slhs_file(const std::string& path, SlhsModelHost& out, std::string& err_msg) noexcept {
    std::vector<uint8_t> raw;
    if (!read_regular_file_safe(path, raw, MAX_SLHS_FILE_BYTES)) {
        err_msg = "READ_REGULAR_FAILED_OR_SYMLINK";
        return false;
    }
    if (raw.size() < sizeof(SlhsHeader)) {
        err_msg = "FILE_TOO_SMALL_FOR_HEADER";
        return false;
    }
    std::memcpy(&out.hdr, raw.data(), sizeof(SlhsHeader));
    if (out.hdr.magic != SLHS_MAGIC || out.hdr.version != SLHS_VERSION) {
        err_msg = "BAD_MAGIC_OR_VERSION";
        return false;
    }
    if (out.hdr.d_model != D_MODEL || out.hdr.n_heads != N_HEADS || out.hdr.n_layers != N_LAYERS ||
        out.hdr.d_ff != D_FF || out.hdr.chunk_size != CHUNK_SIZE || out.hdr.v_ring_slots != V_RING_SLOTS ||
        out.hdr.byte_conv_kernel != CONV_K || out.hdr.input_vocab_size != INPUT_VOCAB ||
        out.hdr.vocab_size != VOCAB_OUT || out.hdr.bos_token_id != BOS_TOKEN_ID ||
        out.hdr.wb_rank != WB_RANK || out.hdr.n_a16_tensors != N_LAYERS * A16_PER_LAYER ||
        out.hdr.had_mode > 1u) {
        err_msg = "BAD_HEADER_GEOMETRY";
        return false;
    }
    if (out.hdr.s_gamma > mesanet_gamma_cap(out.hdr.s_eta) + 1e-6f) {
        err_msg = "MESANET_GAMMA_CAP_VIOLATION";
        return false;
    }
    const uint32_t hdr_crc = compute_slhs_iris_crc32(out.hdr);
    if (hdr_crc != out.hdr.iris_golden_crc32) {
        err_msg = "HEADER_IRIS_CRC32_MISMATCH";
        return false;
    }
    const uint64_t total_sz = static_cast<uint64_t>(raw.size());
    if (!range_fits_u64(sizeof(SlhsHeader), out.hdr.payload_bytes, total_sz) ||
        sizeof(SlhsHeader) + out.hdr.payload_bytes != total_sz) {
        err_msg = "PAYLOAD_BYTES_MISMATCH_OR_OVERFLOW";
        return false;
    }
    const uint8_t* payload = raw.data() + sizeof(SlhsHeader);
    const uint32_t payload_crc = crc32_ieee(payload, static_cast<size_t>(out.hdr.payload_bytes));
    if (payload_crc != out.hdr.total_payload_crc32) {
        err_msg = "PAYLOAD_CRC32_MISMATCH";
        return false;
    }

    uint64_t off = 0u;
    const uint64_t plen = out.hdr.payload_bytes;
    auto read_span = [&](void* dst, size_t nbytes) -> bool {
        if (!range_fits_u64(off, static_cast<uint64_t>(nbytes), plen)) return false;
        std::memcpy(dst, payload + off, nbytes);
        off += static_cast<uint64_t>(nbytes);
        return true;
    };

    if (!read_span(out.conv_w.data(), out.conv_w.size() * sizeof(float)) ||
        !read_span(out.monarch_b1_f16.data(), out.monarch_b1_f16.size() * sizeof(uint16_t)) ||
        !read_span(out.monarch_b2_f16.data(), out.monarch_b2_f16.size() * sizeof(uint16_t)) ||
        !read_span(out.monarch_b3_f16.data(), out.monarch_b3_f16.size() * sizeof(uint16_t)) ||
        !read_span(out.byte_bias_f16.data(), out.byte_bias_f16.size() * sizeof(uint16_t)) ||
        !read_span(out.dca_weights.data(), out.dca_weights.size() * sizeof(float)) ||
        !read_span(out.layer_gamma.data(), out.layer_gamma.size() * sizeof(float))) {
        err_msg = "TRUNCATED_GLOBAL_SECTION";
        return false;
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        if (out.layer_gamma[l] > mesanet_gamma_cap(out.hdr.s_eta) + 1e-6f) {
            err_msg = "LAYER_MESANET_GAMMA_CAP_VIOLATION";
            return false;
        }
        auto& ly = out.layers[l];
        if (!read_span(ly.omega_scale.data(), ly.omega_scale.size() * sizeof(float)) ||
            !read_span(ly.w_q_fast.data(), ly.w_q_fast.size() * sizeof(float)) ||
            !read_span(ly.alpha_cell.data(), ly.alpha_cell.size() * sizeof(float)) ||
            !read_span(ly.alpha_ring.data(), ly.alpha_ring.size() * sizeof(float)) ||
            !read_span(ly.alpha_mlp.data(), ly.alpha_mlp.size() * sizeof(float)) ||
            !read_span(ly.wb_a_f16.data(), ly.wb_a_f16.size() * sizeof(uint16_t)) ||
            !read_span(ly.wb_b_f16.data(), ly.wb_b_f16.size() * sizeof(uint16_t)) ||
            !read_span(ly.m2_b1_f16.data(), ly.m2_b1_f16.size() * sizeof(uint16_t)) ||
            !read_span(ly.m2_b2_f16.data(), ly.m2_b2_f16.size() * sizeof(uint16_t))) {
            err_msg = "TRUNCATED_LAYER_PARAMS";
            return false;
        }
        for (int k = 0; k < A16_PER_LAYER; ++k) {
            auto& ten = ly.a16[k];
            ten.out_dim = LAYER_OUT_DIMS[k];
            ten.in_dim = LAYER_IN_DIMS[k];
            const size_t n_u64 = static_cast<size_t>(ten.out_dim) * static_cast<size_t>(ten.in_dim / 16);
            const size_t n_sce = static_cast<size_t>(ten.out_dim) * static_cast<size_t>(ten.in_dim / 32);
            ten.w_u64.resize(n_u64);
            ten.w_sc_ecc.resize(n_sce);
            if (!read_span(ten.w_u64.data(), n_u64 * sizeof(uint64_t)) ||
                !read_span(ten.w_sc_ecc.data(), n_sce * sizeof(uint32_t))) {
                err_msg = "TRUNCATED_A16_TENSOR";
                return false;
            }
        }
    }
    if (off != plen) {
        err_msg = "TRAILING_UNEXPECTED_PAYLOAD_BYTES";
        return false;
    }

    uint32_t meta[IRIS_META_WORDS]{};
    fill_iris_meta_words(out.hdr, meta);
    uint32_t acc_sum = 0u, acc_xor = 0u;
    for (int i = 0; i < IRIS_META_WORDS; ++i) {
        iris_accum_word(static_cast<uint32_t>(i), meta[i], acc_sum, acc_xor);
    }
    constexpr size_t GLOBAL_U32_WORDS =
        (D_MODEL * CONV_K)
        + (16u * 16u * 32u) / 2u
        + (16u * 16u * 16u) / 2u
        + (16u * 16u * 16u) / 2u
        + (VOCAB_OUT / 2u)
        + (N_LAYERS * 4u)
        + N_LAYERS;
    const uint32_t u32_off = static_cast<uint32_t>(IRIS_META_WORDS);
    iris_accum_span_cpu(payload, GLOBAL_U32_WORDS, u32_off, acc_sum, acc_xor);
    out.expected_step_iris_fmix32 = iris_finalize_fmix32(acc_sum, acc_xor);
    iris_accum_span_cpu(
        payload + GLOBAL_U32_WORDS * sizeof(uint32_t),
        static_cast<size_t>(plen / 4u) - GLOBAL_U32_WORDS,
        u32_off + static_cast<uint32_t>(GLOBAL_U32_WORDS),
        acc_sum,
        acc_xor
    );
    out.expected_full_iris_fmix32 = iris_finalize_fmix32(acc_sum, acc_xor);
    return true;
}

inline void compute_woodbury_inv8_cpu(
    const uint16_t* wb_a_f16,
    const uint16_t* wb_b_f16,
    int d_model,
    float wb_alpha,
    float out_inv[64]
) noexcept {
    double a_mat[8][8]{};
    for (int i = 0; i < 8; ++i) a_mat[i][i] = 1.0;

    for (int d = 0; d < d_model; ++d) {
        double u[8]{};
        double v[8]{};
        for (int r = 0; r < 4; ++r) {
            const double av = static_cast<double>(f16_bits_to_f32(wb_a_f16[d * 4 + r]));
            const double bv = static_cast<double>(f16_bits_to_f32(wb_b_f16[d * 4 + r]));
            u[r] = bv;
            u[r + 4] = -av;
            v[r] = av;
            v[r + 4] = bv;
        }
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                a_mat[i][j] -= (0.5 * static_cast<double>(wb_alpha)) * v[i] * u[j];
            }
        }
    }

    double aug[8][16]{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) aug[i][j] = a_mat[i][j];
        aug[i][i + 8] = 1.0;
    }
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        for (int r = col + 1; r < 8; ++r) {
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        }
        if (piv != col) {
            for (int c = 0; c < 16; ++c) std::swap(aug[col][c], aug[piv][c]);
        }
        const double inv_p = 1.0 / aug[col][col];
        for (int c = 0; c < 16; ++c) aug[col][c] *= inv_p;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = aug[r][col];
            for (int c = 0; c < 16; ++c) aug[r][c] -= f * aug[col][c];
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out_inv[i * 8 + j] = static_cast<float>(aug[i][j + 8]);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Static Arena Layout (0 B dynamic alloc during inference)
// ----------------------------------------------------------------------------

struct V6ArenaLayout {
    uint32_t batch_cap;
    uint32_t t_cap;
    uint64_t sz_weights_and_params;
    uint64_t sz_state_per_layer;
    uint64_t sz_total_state;
    uint64_t sz_scratch;
    uint64_t sz_canary;
    uint64_t total_bytes;
};

constexpr uint64_t align_up_n(uint64_t n, uint64_t align) noexcept {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

constexpr V6ArenaLayout compute_v6_arena_layout(uint32_t batch_cap, uint32_t t_cap = T_CAP_DEFAULT) noexcept {
    V6ArenaLayout lay{};
    lay.batch_cap = batch_cap;
    lay.t_cap = t_cap;
    lay.sz_weights_and_params = 10485760ULL;  // ~10 MB packed .slhs v2 weights/params
    const uint64_t s_fast_b = uint64_t(batch_cap) * uint64_t(N_HEADS) * 1024ULL * 4ULL;
    const uint64_t u_state_b = uint64_t(batch_cap) * uint64_t(N_HEADS) * 8ULL * 16ULL;
    const uint64_t kv_ring_b = 2ULL * uint64_t(batch_cap) * uint64_t(N_HEADS) * uint64_t(V_RING_SLOTS) * uint64_t(HEAD_DIM) * 4ULL;
    lay.sz_state_per_layer = align_up_n(s_fast_b + u_state_b + kv_ring_b, 256ULL);
    lay.sz_total_state = uint64_t(N_LAYERS) * lay.sz_state_per_layer;
    lay.sz_scratch = align_up_n(uint64_t(batch_cap) * 16384ULL, 256ULL);
    lay.sz_canary = 256ULL;
    lay.total_bytes = lay.sz_weights_and_params + lay.sz_total_state + lay.sz_scratch + lay.sz_canary;
    return lay;
}

// ----------------------------------------------------------------------------
// 4. Hardened 100 Hz Live NVML Sampler
// ----------------------------------------------------------------------------

struct NvmlSampleWindow {
    double avg_power_w = 0.0;
    double min_power_w = 0.0;
    double peak_power_w = 0.0;
    double energy_j = 0.0;
    double energy_wh = 0.0;
    double duration_s = 0.0;
    double effective_hz = 0.0;
    double temp_mean_c = 0.0;
    double temp_max_c = 0.0;
    uint32_t sample_count = 0u;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    bool telemetry_complete = false;
    bool valid = false;
};

class NvmlSampler100Hz {
public:
    static constexpr uint64_t KNOWN_THROTTLE_MASK = 0x7FFULL;  // nvmlClocksEventReasonAll bits 0..10

    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        using ThrFn = int (*)(void*, unsigned long long*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        fn_thr_ = reinterpret_cast<ThrFn>(dlsym(handle_, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        if (!fn_init_ || !fn_shut_ || !fn_dev_ || !fn_pow_ || !fn_tmp_ || !fn_thr_) {
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        if (fn_init_() != 0) {
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        inited_ = true;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) {
            (void)fn_shut_();
            inited_ = false;
            dev_ = nullptr;
            dlclose(handle_);
            handle_ = nullptr;
            return false;
        }
        ready_ = true;
        return true;
    }

    bool start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        temp_sum_c_ = 0.0;
        temp_cnt_ = 0u;
        peak_c_ = 0.0;
        throttle_or_ = 0ULL;
        thr_ok_cnt_ = 0u;
        thr_fail_cnt_ = 0u;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0, tc = 0;
                unsigned long long thr = 0ULL;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                const bool p_ok = (fn_pow_(dev_, &mw) == 0 && mw > 0u);
                const bool t_ok = (fn_tmp_(dev_, 0, &tc) == 0);
                const bool r_ok = (fn_thr_ && fn_thr_(dev_, &thr) == 0);
                {
                    std::lock_guard<std::mutex> lk2(mu_);
                    if (p_ok) samples_t_mw_.emplace_back(t_s, mw);
                    if (t_ok) {
                        const double dc = static_cast<double>(tc);
                        temp_sum_c_ += dc;
                        ++temp_cnt_;
                        peak_c_ = std::max(peak_c_, dc);
                    }
                    if (r_ok) {
                        throttle_or_ |= static_cast<uint64_t>(thr);
                        ++thr_ok_cnt_;
                    } else {
                        ++thr_fail_cnt_;
                    }
                }
                next_tick += std::chrono::milliseconds(10);
                const auto after = std::chrono::steady_clock::now();
                if (next_tick <= after) next_tick = after + std::chrono::milliseconds(10);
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
        std::lock_guard<std::mutex> lk(mu_);
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0 || temp_cnt_ == 0u) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.temp_max_c = peak_c_;
        out.temp_mean_c = temp_sum_c_ / static_cast<double>(temp_cnt_);
        out.throttle_mask = throttle_or_;
        out.unknown_bits = throttle_or_ & ~KNOWN_THROTTLE_MASK;
        double pmin = 1.0e9, pmax = 0.0;
        for (const auto& s : samples_t_mw_) {
            const double w = static_cast<double>(s.second) * 1.0e-3;
            pmin = std::min(pmin, w);
            pmax = std::max(pmax, w);
        }
        out.min_power_w = pmin;
        out.peak_power_w = pmax;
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
            if (out.duration_s > samples_t_mw_.back().first) e_j += last_w * (out.duration_s - samples_t_mw_.back().first);
            out.energy_j = e_j;
            out.avg_power_w = e_j / out.duration_s;
        } else {
            out.avg_power_w = static_cast<double>(samples_t_mw_[0].second) * 1.0e-3;
            out.energy_j = out.avg_power_w * out.duration_s;
        }
        out.energy_wh = out.energy_j / 3600.0;
        out.telemetry_complete = (out.sample_count >= 10u)
                              && (out.effective_hz >= 95.0 && out.effective_hz <= 500.0)
                              && (out.temp_mean_c > 0.0 && out.temp_mean_c <= out.temp_max_c && out.temp_max_c <= 115.0)
                              && (out.avg_power_w >= 1.0 && out.avg_power_w <= 600.0)
                              && (out.duration_s > 0.0 && out.duration_s <= 86400.0)
                              && (thr_ok_cnt_ >= 10u && thr_fail_cnt_ == 0u)
                              && (out.unknown_bits == 0ULL);
        out.valid = out.telemetry_complete;
        return out;
    }

    void shutdown() {
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        if (inited_ && fn_shut_) {
            (void)fn_shut_();
        }
        inited_ = false;
        ready_ = false;
        dev_ = nullptr;
        if (handle_) {
            dlclose(handle_);
            handle_ = nullptr;
        }
    }

private:
    std::mutex mu_{};
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    int (*fn_thr_)(void*, unsigned long long*) = nullptr;
    bool inited_ = false;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_{};
    std::chrono::steady_clock::time_point t0_{};
    std::vector<std::pair<double, unsigned int>> samples_t_mw_{};
    double temp_sum_c_ = 0.0;
    uint32_t temp_cnt_ = 0u;
    double peak_c_ = 0.0;
    uint64_t throttle_or_ = 0ULL;
    uint32_t thr_ok_cnt_ = 0u;
    uint32_t thr_fail_cnt_ = 0u;
};

// ----------------------------------------------------------------------------
// 5. Real C++17 CPU Selftest (ASan + UBSan Clean)
// ----------------------------------------------------------------------------

inline int run_arena_cpu_selftest() noexcept {
    // 1. Struct & bit-mask contracts
    if (sizeof(SlhsHeader) != 128u || sizeof(HoloSphereRazorCanary64) != 64u) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 10)) == 0ULL) return 2;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 11)) != 0ULL) return 3;

    // 2. Overflow & pos OOB bounds
    if (range_fits_u64(UINT64_MAX - 8ULL, 16ULL, UINT64_MAX)) return 4;
    if (!range_fits_u64(100ULL, 28ULL, 128ULL)) return 5;
    if (validate_step_pos(-1, T_CAP_DEFAULT)) return 6;
    if (validate_step_pos(T_CAP_DEFAULT, T_CAP_DEFAULT)) return 7;
    if (!validate_step_pos(T_CAP_DEFAULT - 1, T_CAP_DEFAULT)) return 8;

    // 3. Had.16.3 * D_16 * H_16 exact integer orthogonality & crest bound (max_abs=8)
    int M[16][16]{};
    for (int r = 0; r < 16; ++r) {
        const uint16_t neg_mask = SLOANE_HAD16_3_NEG_MASKS[r];
        for (int c = 0; c < 16; ++c) {
            int acc = 0;
            for (int k = 0; k < 16; ++k) {
                const int h3 = ((neg_mask >> k) & 1u) ? -1 : 1;
                const int dk = ((D16_SIGN_MASK_DEFAULT >> k) & 1u) ? -1 : 1;
                const int h16 = (__builtin_popcount(static_cast<unsigned>(k & c)) & 1) ? -1 : 1;
                acc += h3 * dk * h16;
            }
            M[r][c] = acc;
            if (std::abs(acc) > 8) return 9;
        }
    }
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int dp = 0;
            for (int k = 0; k < 16; ++k) dp += M[i][k] * M[j][k];
            if (dp != (i == j ? 256 : 0)) return 10;
        }
    }

    // 4. SECDED(72,64) SEC + ECC SEC + DED verification
    const uint32_t orig_w0 = 0x13579BDFu;
    const uint32_t orig_w1 = 0x2468ACE0u;
    const uint8_t ecc = secded72_encode32_pair(orig_w0, orig_w1);
    for (int b = 0; b < 64; ++b) {
        uint32_t w0 = orig_w0, w1 = orig_w1;
        if (b < 32) w0 ^= (1u << b);
        else w1 ^= (1u << (b - 32));
        uint32_t syn = 0u;
        if (secded72_check_and_heal32_pair(w0, w1, ecc, syn) != 1) return 11;
        if (w0 != orig_w0 || w1 != orig_w1) return 12;
    }
    {
        uint32_t w0 = orig_w0, w1 = orig_w1, syn = 0u;
        if (secded72_check_and_heal32_pair(w0, w1, static_cast<uint8_t>(ecc ^ 0x80u), syn) != 1) return 13;
        uint32_t w0_d = orig_w0 ^ 0x1u, w1_d = orig_w1 ^ 0x2u;
        if (secded72_check_and_heal32_pair(w0_d, w1_d, ecc, syn) != 2) return 14;
        // Odd multi-bit errors with p_all == 1 && syn7 > 71 must return DED (2), never SEC-heal (1)
        uint32_t w0_m = orig_w0, w1_m = orig_w1, syn_m = 0u;
        if (secded72_check_and_heal32_pair(w0_m, w1_m, static_cast<uint8_t>(ecc ^ 0x49u), syn_m) != 2) return 21;
        if ((syn_m & 0x7Fu) <= 71u || (syn_m >> 7u) != 1u || w0_m != orig_w0 || w1_m != orig_w1) return 22;
        uint32_t w0_m3 = orig_w0 ^ 0x81u, w1_m3 = orig_w1 ^ (1u << 30), syn_m3 = 0u;
        if (secded72_check_and_heal32_pair(w0_m3, w1_m3, ecc, syn_m3) != 2) return 23;
        if ((syn_m3 & 0x7Fu) <= 71u || (syn_m3 >> 7u) != 1u) return 24;
    }
    if (f32_to_f16_bits(65520.0f) != 0x7BFFu || f32_to_f16_bits(65535.0f) != 0x7BFFu ||
        f32_to_f16_bits(-65520.0f) != 0xFBFFu) return 25;

    // 5. Two-sided quaternion rotation + Clifford-Hopf lift norm conservation
    const float inv_s2 = 1.0f / std::sqrt(2.0f);
    const float pr[4] = {std::cos(0.3f) * inv_s2, std::sin(0.3f) * inv_s2, std::cos(-0.7f) * inv_s2, std::sin(-0.7f) * inv_s2};
    const float hopf[3] = {
        2.0f * (pr[0] * pr[2] + pr[1] * pr[3]),
        2.0f * (pr[1] * pr[2] - pr[0] * pr[3]),
        pr[0] * pr[0] + pr[1] * pr[1] - pr[2] * pr[2] - pr[3] * pr[3]
    };
    const float hopf_n2 = hopf[0] * hopf[0] + hopf[1] * hopf[1] + hopf[2] * hopf[2];
    if (std::fabs(hopf_n2 - 1.0f) > 1e-6f || std::fabs(hopf[2]) > 1e-6f) return 15;

    // 6. MesaNet gamma cap & arena layout
    if (mesanet_gamma_cap(0.15f) <= 0.99f || mesanet_gamma_cap(0.15f) >= 0.9975f) return 16;
    const V6ArenaLayout lay_b16 = compute_v6_arena_layout(16u, T_CAP_DEFAULT);
    if (lay_b16.total_bytes == 0ULL || lay_b16.total_bytes > 64ULL * 1024ULL * 1024ULL) return 17;

    // 7. Fail-closed missing file / empty NVML window
    std::vector<uint8_t> tmp;
    if (read_regular_file_safe("/nonexistent_silisphere_v2_file_must_fail", tmp)) return 18;
    NvmlSampler100Hz nvml;
    const NvmlSampleWindow nw = nvml.stop();
    if (nw.valid || nw.telemetry_complete) return 19;

    // 8. Woodbury 8x8 inverse check (wb_alpha=0 => identity)
    std::vector<uint16_t> z_f16(static_cast<size_t>(D_MODEL * WB_RANK), 0u);
    float inv8[64]{};
    compute_woodbury_inv8_cpu(z_f16.data(), z_f16.data(), D_MODEL, 0.25f, inv8);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            if (std::fabs(inv8[i * 8 + j] - (i == j ? 1.0f : 0.0f)) > 1e-5f) return 20;
        }
    }

    std::printf("ARENA_CPU_SELFTEST_OK d_model=%d n_layers=%d b16_arena_mib=%.2f\n",
                D_MODEL, N_LAYERS, static_cast<double>(lay_b16.total_bytes) / (1024.0 * 1024.0));
    return 0;
}

}  // namespace silisphere_v2

#endif  // SILISPHERE_V2_ARENA_HPP
