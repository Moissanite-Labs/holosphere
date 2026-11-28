# SiliSphere (`HoloSphere-V5` 15M) — Bare-Metal `sm_86` Flagship Architecture

**Model Release:** [`ahrazzle/SiliSphere`](https://huggingface.co/ahrazzle/SiliSphere) (`Apache-2.0`)
**Matched-Scale Anchor:** `HoloSphere-V4 15M` (`D=512, H=16, L=6, d_ff=800, C=32, V_ring=8`, `15,110,144` params, `54` `A_16` layers)

---

## 1. Zero-Alias Input & `Monarch-3` Head (`0 B` HBM Vocab Tables)

1. **Zero-Alias `H_2 x (H_256 x bent4)` Byte Injection (`0 B` stored HBM table):**
   - Accepts UTF-8 bytes `0..255` and control tokens `256..259` (`BOS=256, EOS=257, PAD=258, UNK=259`), eliminating all `4/4` V4 special-token collisions (`256..259 -> 33,32,35,34`).
   - Bank 0 (`d=0..255`): `(tok & 0xFF)` evaluated under `H_256 x bent4` scaled by `1/sqrt(32)`.
   - Bank 1 (`d=256..511`): `H_2` sign (`-bank0` for `tok < 256`, `+bank0` for `tok >= 256`), guaranteeing exact pairwise orthogonality `512 I_260` (`norm = 4.0`, `max_offdiag_dot == 0`, `input_aliases == 0`).
   - Followed by `CausalDepthwiseByteConv(k=4)` normalized onto `S^511`.

2. **Full-512 `Monarch-3` (`V5B_Monarch3_16x32_16x16_16x16`) CTA-SMEM Head (`0 B` HBM table):**
   - Preserves both 256-dim banks cleanly (`512 -> 256`), applying per-bank `FWHT_256` (`z1` `[512]`), then:
     - Stage 1 (`B1 [16, 16, 32]`, `8,192` FP16 params = `16,384 B`): `(B, S, 32, 16) -> T -> B1 -> (B, S, 16, 16)`
     - Stage 2 (`B2 [16, 16, 16]`, `4,096` FP16 params = `8,192 B`): `T -> B2 -> (B, S, 16, 16)`
     - Stage 3 (`B3 [16, 16, 16]`, `4,096` FP16 params = `8,192 B`): `T -> B3 -> (B, S, 256)`
   - Output `FWHT_256 x bent4` synthesis + `byte_bias_fp16 [256]` (`16,640` Monarch+bias params, `16,644` total head budget with `4` special metadata slots = `33,288 B` FP16, achieving `16`-path `rank=16` capacity while reusing `21,504 B` CTA SMEM in `sm_86`).

---

## 2. Recurrent Backbone, `Cayley-SU(2)`, `256 B` Woodbury & `LoopCD-Hidden`

- **6 UnifiedCellOp Layers (`54` `A_16` Linear Layers):**
  - `V_ring` feature-space episodic key/value ring (`8` slots/head, `23`-bit Gumbel FMNMX argmax, gated spherical interpolation).
  - Exact `Cayley-SU(2)` ($S^3$, 4D quaternionic spinor norm conservation `<= 1e-6`) + FP32 `S_fast` `(16, 32, 32)` outer-product delta rule (`Chunk32` backward/training, O(1) `S_fast` state during decode).
  - Spherical SwiGLU FFN (`512 -> 800 -> 512`) + spherical residual interpolations (`alpha_ring, alpha_cell, alpha_mlp`).
- **`256 B` Hoisted `8x8` Woodbury Low-Rank Cayley Updates (`r = 4` per layer):**
  - Skew-symmetric generator `U = [B, -A]`, `V = [A, B]` (`A, B` in `R^{512 x 4}`).
  - Precomputes `M^{-1} = (I_8 - 0.5 * alpha * V^T U)^{-1}` (`64` floats = `256 B` per layer = `1,536 B` total) once in `__constant__ float c_wb_inv_6l[6][64]`.
  - Token-step update `y = x + alpha * U (M^{-1} (V^T x))` preserves unit sphere norm (`norm_drift <= 1e-6`, measured `2.51e-8`) at `+0.35 us` / `3.133%` measured latency overhead (`3,723.34 tok/s` vs `3,840.01 tok/s` baseline).
- **Optional Final-Block `LoopCD-Hidden` (`K = 2`):**
  - Stores final-block pass-1 exit `h_b` and after pass-2 computes `h' = unit_norm(h_R + w * M_out(h_R - h_b))` with Goodfire channel RMS outlier guard (`outlier_rms_thresh = 8.0`), calibrated strictly on a disjoint calibration slice.

---

## 3. Quantization Ablation, `.slhs` Format & `64-bit` SECDED + IRIS

- **`SiliQuant A_16` Rotation Ablation (`Block-H4` vs `Sloane Had.16.3`):**
  - Both pack `[16, 11, 4]` Extended Hamming nibbles (`4.5 bpw`, `syndrome_errors == 0`) per 16-weight group using either `0.5 * (I_4 x H_4)` (`Block-H4`: `17.78 dB` SQNR, `2.7349 BPB`) or `0.25 * H_{16,3}` (`Sloane Had.16.3`: `17.61 dB` SQNR, `2.7403 BPB`), evaluated strictly on identical held-out token-weighted NLL / BPB.
- **Zero-Backprop Antithetic ES Polish:**
  - Antithetic ES (`0 B` backprop activations) evaluated on disjoint calibration chunks over the quantized V5 checkpoint; updates retained strictly iff held-out validation NLL improves.
- **`.slhs` Wire Format (`SLHS_MAGIC = 0x534C4853`) & `64-bit` `Hamming(72,64)` SECDED + IRIS:**
  - Out-of-band `uint8_t` ECC byte packed inside `w_sc_ecc[row, g]` (`low 16b = fp16 scale`, `high 16b = ecc0 | (ecc1 << 8)`) protects all `64` bits of every `uint64_t` weight word (`3/3` non-LSB SEC healed `0.0` logit diff, `1/1` ECC SEC, `3/3` DED `SAFE_HALT_DED_ROLLBACK`), paired with `HoloSphereRazorCanary64` golden-reference IRIS runtime hash check (`1/1` trap).
  - Every kernel (`14/14`) in BOTH `libsilisphere_v5.so` and `silisphere_v5_bench` compiles under `nvcc --Werror all-warnings` at `<= 40` registers (`<= 48` cap), `0 B` stack, `0 B` spill, `0` SASS `LDL/STL`, `0`-ULP `tree_reduce`, `0 B` dynamic alloc / `1k` steps, and live `100 Hz` NVML (`nvml_hz >= 99.9 Hz`).
