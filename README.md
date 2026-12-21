# HoloSphere (`Moissanite-Labs/holosphere`)

**A Kernel-Isomorphic $SU(2) \cong S^3$ Hypersphere Transformer Unifying Bare-Metal Ampere `sm_86` Quaternion Kernels, Pure-`Init` Lean 4 Invariants, and the [`ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs) (`HoloSphere-V6 15M`) Flagship Release.**

- **Flagship Hugging Face Model (`Holosphere-v6-Quaternion-Cayley-SECDED` / `HoloSphere-V6 15M`, Apache-2.0):** [`ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs) · [**`Best in Class (Custom Stack)`**](https://huggingface.co/collections/ahrazzle/best-in-class-custom-stack-6b09fd348ec8b911eb469008)
- **Prior Releases:** [`ahrazzle/Holosphere-v5-A16-BlockH4-SECDED-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v5-A16-BlockH4-SECDED-mlabs) (`V5`) · [`ahrazzle/Holosphere-v3-Unified-sm86-15M-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v3-Unified-sm86-15M-mlabs) · [`ahrazzle/Holosphere-v2-CayleySU2-15M-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v2-CayleySU2-15M-mlabs)
- **Interactive Explorer:** [**HoloSphere: Frontier Geometric Inference**](https://moissanite-labs.github.io/holosphere/)

> **Founding Thesis ([`docs/MANIFESTO.md`](docs/MANIFESTO.md)) — Ending the False Dualism Between Architecture and Kernel:**  
> One unit quaternion $q = (w, x, y, z) \in SU(2) \cong S^3$ **is** one 128-bit `float4` GPU register quad (`LDG.E.128`). Instead of bolting geometric layers onto eager PyTorch graphs, **HoloSphere** fuses the kernel and the transformer into **one silicon-isomorphic mathematical entity** — lowering every layer onto zero-spill `float4` warp-shuffle primitives with machine-checked pure-`Init` `Lean 4.36.0` proofs (`lean/`), `Moissanite-Labs/kernels` export compatibility, and full 3-mode isolated CPU parity.

---

## Flagship Release: Holosphere-v6-Quaternion-Cayley-SECDED (`HoloSphere-V6 15M`) (`cuda/v6_silisphere/`)

- **From-Scratch QAT (`1,200` steps / `39.32M` tokens, `Had.16.3 * D * H_16`, `54` `A_16` layers / `936,960` blocks, `0` syndrome errors):** Held-out `eval.bin` (`T=8,192`, `tail=1,024`) achieves **`2.5345 BPB`** (`PPL = 5.794`), improving by **`-0.2006 BPB`** over V5 (`2.7350 BPB`, paired bootstrap `p = 0.0000`).
- **Two-Sided `SO(4)` Geometry & `2-DCA`:** Left `Cayley-SU(2)` holonomy (`p_L`) paired with `Monarch-2 -> T^2 -> S^3` Clifford-Hopf right rotor (`p_R`), FP32 `S_fast` under `MesaNet` stability bound (`gamma <= 0.9975(1 - 0.0025 eta^2)`), and `2-DCA k=2` cross-layer residual routing (`0.05` floor).
- **Bare-Metal `sm_86` Kernel Fixes & SASS Receipts (`receipts/v6_silisphere/ptxas_zero_spill_receipt.json`):**
  - `17/17` inference kernels (`bench`, `.o`, `.so`, `<= 40` regs) and `4/4` training extension kernels (`train_ext`, `<= 128` regs) compile with `0 B` stack, `0 B` local, `0 B` spill, and `0` `LDL`/`STL`.
  - Single-load L1-cached `r=4` Woodbury epilogue overhead: **`2.4569%`** (`<= 2.50%`, down from V5 `3.245%`).
  - Transposed `IMMA.16832` weight-in-A `B=16` GEMM: **`20,235.54 tok/s`** (**`7.68x`** over `B=1` `2,634.02 tok/s`), `0 B` dynamic inference allocation (`28.98 MiB` static arena).
  - Full-tile `Hamming(72,64)` SECDED (including odd multi-bit `syn7 > 71` DED rollback) + on-device `Murmur3-fmix32` `IRIS` + exact PyTorch/SLHS logit parity (`B=1 K=1 max_err = 2.98e-04`, `B=16 K=1 max_err = 3.80e-04`).
- **Honest Scope & Gate Disclosure (`receipts/v6_silisphere/silisphere_v2_verdict.json`, `overall_pass=false` — `4/5` gate groups pass):** `B=1, wb=1` throughput (`2,634.02 tok/s` vs `3,500.0 tok/s` target) and `B=4, T=8192` training peak VRAM (`4.080 GiB` vs `3.50 GiB` target) missed initial preregistered targets while quality/ortho, parity/SECDED/IRIS/SASS, Woodbury/`B=16` speedup, and hygiene/staging parity all pass. Uncontrolled laptop power telemetry is excluded from repository claims.

### Value/Key Cosine & Spectral-Rank Telemetry (`eval.bin`, `SeqLen=512`, `Seed=235026`)

Measured read-only (`0` gradient, `0` loss term) across 6 layers x 16 heads (`4` chunks of `512` bytes):

| Model | Mean Value Pairwise Cos | Value Common-Mode Ratio | Mean Key Pairwise Cos | Key Common-Mode Ratio | Readout Norm Fraction | Passive `S_epi_cov` | Passive `r_eff` |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 (`holosphere-v3-unified-sm86-15m`) | `0.0044` | `0.0063` | `0.0072` | `0.0072` | `0.1025` | `3.0290` | `21.52` |
| V6 (`Holosphere-v6-Quaternion-Cayley-SECDED`) | `0.0134` | `0.0154` | `0.0191` | `0.0191` | `0.1595` | `3.0180` | `20.88` |

---

## Prior Flagship: Holosphere-v5-A16-BlockH4-SECDED (`HoloSphere-V5 15M`) Bare-Metal `sm_86` Engine (`cuda/v5_silisphere/`)

1. **Zero-HBM-Vocab Architecture & `14/14` `<= 40`-Register `sm_86` Kernels:**
   - **Zero-Alias Input (`H_2 x (H_256 x bent4)`):** Generates `260` pairwise orthogonal unit basis vectors in $\mathbb{R}^{512}$ on the fly (`0 B` stored input embedding table, `0/4` special-token collisions across `BOS=256..UNK=259`, `max_offdiag_dot = 0`, strict `BOS=256` & bounds enforcement across all batch rows `0 <= b < B`), followed by `CausalDepthwiseByteConv(k=4)` normalized onto $S^{511}$.
   - **6 `UnifiedCellOp` Layers (`D=512, H=16, L=6, d_ff=800`):** Exact `Cayley-SU(2)` ($S^3$, `norm_drift = 1.172e-7`) + `FP32` `32x32` `S_fast` delta-rule state + `8`-slot `V_ring` (`t0=0, t1=0` causal lookahead constraint, `23`-bit Gumbel argmax) + `SwiGLU` FFN + per-layer **`256 B` hoisted `8x8` Woodbury `r=4` Cayley adapter** (`norm_drift = 1.709e-8`) + optional final-block `LoopCD-Hidden` with Goodfire RMS outlier guard (`thresh = 8.0`, calibrated to `K=1, omega = 0.0`).
   - **Full-512 `Monarch-3` CTA-SMEM Head (`0 B` dense `512x256` HBM projection):** `16x32 -> 16x16 -> 16x16` butterfly (`33,280 B` FP16 head factors streamed from HBM to SMEM) fused with `FWHT_256 x bent4` and `256` FP16 byte biases in CTA shared memory (`22,528 B` SMEM).
   - **Compiled `sm_86` SASS Hygiene:** All **`14/14`** CUDA kernels across `silisphere_v5_bench`, `silisphere_v5_kernels_sm86.o`, and `libsilisphere_v5.so` compile under `nvcc 13.4.92 --Werror all-warnings` at **`<= 40` registers** (`<= 48` cap), **`0 B` stack**, **`0 B` spill**, and **`0` `LDL`/`STL`** SASS instructions, with `0`-ULP `tree_reduce_128_sm86` and `0 B` coarse `cudaMemGetInfo` delta across `1,000` CUDA Graph decode steps (pre-allocated arena post-instantiation).
2. **Trained Held-Out Language Modeling & Disjoint Calibration (`holosphere-v3-flagship-corpus`, `19.66M` tokens, `overlap = 0`):**
   - **HoloSphere V5 (`Block-H4`, `54` `A_16` layers, `936,960` blocks, `0` syndrome errors):** Selected **`Block-H4`** (`cal_bpb = 2.2554`) over **`Sloane Had.16.3`** (`17.52 dB` SQNR, `cal_bpb = 2.2621`) strictly on a disjoint calibration slice; single blind held-out `T = 8,192` scoring yields **`2.7350 BPB`** (`NLL = 1.8958`, `PPL = 6.658`), strictly beating the immutable **`HoloSphere-V4 15M`** baseline (**`2.7412 BPB`**, `NLL = 1.9001`, `PPL = 6.686`) on the identical split.
   - **Full-Tile 64-bit `Hamming(72, 64)` SECDED + On-Device `IRIS` + Exact Parity:** Enforces SECDED72 across all `(bt, b0)` tiles (`3/3` non-LSB `B=1` SEC `0.0` diff, `4/4` non-zero-tile `B=16` SEC `0.0` diff, `1/1` ECC-bit heal, `3/3` 2-bit DED fail-closed zero-logits + bit-exact rollback, `1/1` on-device `Murmur3-fmix32` (`sum, xor`) `IRIS` trap `0xdfaf7365` with IEEE CRC-32 `.slhs` header/payload `0x9c1b7a3f`/`0x7c9575a9`, `1/1` `b>0` BOS/OOB trap); `.slhs` vs PyTorch logit parity **`2.084e-4`** (`32/32` `B=1 K=1`), **`1.746e-4`** (`32/32` `B=1 K=2` probe `omega=0.15`, non-vacuous delta `2.110`), and **`2.632e-4`** (`256/256` `B=16 K=1`).

### Measured RTX 3080 (`sm_86`) HoloSphere V5 Throughput Profile

Measured on an `NVIDIA GeForce RTX 3080 Laptop GPU (8,192 MiB, sm_86)` with `12`-block `A/B/B/A` interleaved trials (uncontrolled laptop session; power/energy telemetry excluded from repository claims).

| Arm / Configuration | Latency (`ms`) | Throughput (`tok/s`) |
| :--- | ---: | ---: |
| **`B=1`, `K=1`, `wb=0` (Woodbury off)** | `0.2633` | `3,798.01` |
| **`B=1`, `K=1`, `wb=1` (Full SECDED + Woodbury)** | **`0.2718`** | **`3,678.63`** |
| **`B=1`, `K=2` (`LoopCD-Hidden`, probe `omega=0.15`)** | `0.3110` | `3,215.02` |
| **`B=16`, `K=1`, `wb=1` (`3.92x` vs `B=1`)** | **`1.1097`** | **`14,418.36`** |

* **Honest Scope & Gate Disclosure (`receipts/v5_silisphere/silisphere_v5_verdict.json`):** Under full-tile 64-bit SECDED verification across all `(bt, b0)` tiles and `12`-block `A/B/B/A` interleaved trials, measured Woodbury latency overhead is **`3.245%`** (`3.238% +/- 0.033%` paired, `0.2718 ms` vs `0.2633 ms` baseline) exceeding the preregistered `<= 3.0%` target, and `B=16` speedup is **`3.919x`** below the `>= 4.0x` batch-scaling target (`status = FAIL_GATE_WOODBURY_AND_B16_SPEEDUP`, while quality, `14/14 <= 40`-reg SASS, parity, and full-tile SECDED+IRIS+rollback pass); zero-backprop ES polish improved calibration NLL (`1.51102 -> 1.51097`, `es_kept = true`); `LoopCD-Hidden` calibration kept `omega = 0.0` (`K=1` baseline), as the `K=2` probe increased held-out `T=512` BPB (`3.0507` vs `K=1` `2.9407`).

---

## The Silicon–Geometry Isomorphism (`NVIDIA Ampere sm_86`)

| Mathematical Primitive ($SU(2) \cong S^3$) | Bare-Metal `sm_86` Silicon Primitive | Algebraic Identity / Hardware Guarantee (`FP32 <= 5.87e-6`) |
| :--- | :--- | :--- |
| **1 Unit Quaternion** $q=(w,x,y,z) \in SU(2)$ | **1 `float4` (`LDG.E.128`) Register Quad** | 128-bit load -> 4 FP32 regs; Hamilton product = **16 FMAs in registers** (`0` HBM, `0` SMEM); Euler 4-square norm conservation + SFU-free `cayley_su2` |
| **Associative Prefix Holonomy** $\Pi_t = \prod_{s \le t} q_s$ | **1 Warp (`32` lanes) × 5 `__shfl_up_sync`** | Mathematically associative 5-step Hillis–Steele scan (**`27/27` kernels `0 B` spills**), algebraically equivalent to $O(1)$-state streaming recurrence via Lean-checked $(pq)r = p(qr)$ |
| **Non-Abelian Reverse-Mode Adjoint** $\partial\mathcal{L}/\partial u_t$ | **5 `__shfl_down_sync` FP32 Additions** | Exact algebraic pullback $S_t = \sum_{j \ge t} \operatorname{Im}(g_j \otimes \overline{\Pi_j})$, $\partial\mathcal{L}/\partial u_t = \overline{\Pi_{t-1}} \otimes (0, S_t) \otimes \Pi_t$ (**0 quaternion multiplies in backward scan!**) |
| **Covariant $(Q,K,V)$ Transport (`H14c`)** | **Same Register Quad $\Pi_t$ + $\overline{\Pi_t}$** | $\tilde{Q}_t,\tilde{K}_t,\tilde{V}_t = L(\Pi_t)(Q_t,K_t,V_t)$ and $O_t^{\text{cov}} = L(\Pi_t^{-1}) O_t = \sum_s w_{ts} L(\Pi_t^{-1}\Pi_s) V_s$ (**0 extra scans**, block-4 tied `sqk`) |
| **Safe-Hopf Loop Clocks (`W10-OBS-31`)** | **SFU-Free Rational Cayley FMAs** | `cayley_acute` & `cayley_decay` ($\phi_r \to 0$): $c = \frac{1-t^2}{1+t^2} > 0,\; s = \frac{2t}{1+t^2}$ ($|t| < 1$): zero `sin`/`cos` SFU ops, permanently forbids `R_test = 6` antipodal flip |
| **Quantized Weight & Wire Bridge** | **`siliquant` $A_{16}$ / $E_8$ Register Bridge** | `1 LOP3 + 5 POPC` `[16,11,4]` syndrome + batched Block-8 $E_8$ `RAM==WIRE==HASH` cells (`112` bits/state at $M=4$) |

---

## Architecture Overview

```text
Input x_t in S^{d-1}
  │
  ├─► W_omega(x_t) ──► omega_t in su(2) (R^3 per 4D block)
  │                      │
  │                      ▼
  │         [Kernel 1] su2_holonomy_transport (float4 = 1 SU(2) quad)
  │         • du_t = exp(alpha * tanh(omega_t)) in SU(2)
  │         • Forward:  5-step warp __shfl_up_sync Hillis–Steele Pi_t = du_0 * ... * du_t
  │         • Backward: pure 4-float additive suffix sum S_t = sum_{j>=t} g_j * conj(Pi_j)
  │         • In-register transport: Q' = L(Pi) Q,  K' = L(Pi) K,  V' = L(Pi) V  (H14c)
  │                      │
  ├─► Causal Flash / SDPA(Q', K', V') ──► [Kernel 2] su2_inverse_untransport: O = L(Pi^{-1}) O'
  │   (Exact interval holonomy sum_s w_{ts} L(Pi_t^{-1} Pi_s) V_s at ZERO extra scan cost!)
  │                      │
  ├─► [Kernel 3] fused_spherical_step
  │   • H6c Native Hopf-S^3 residual: g * L(u) h  (CONFIRMED -11.5% BPB, 0 extra params)
  │   • Safe SLERP (nGPT) with smooth sqrt(||x||^2 + eps^2) antipodal floor
  │   • Optional S107/W10-OBS-31 non-antipodal acute-cone / rational Cayley Safe-Hopf loop
  │   • Optional S110 Beltrami [C,K]=0 2x2 Cayley, Poloidal Bingham, & Darcy EMA
  │                      │
  └─► Output Heads & Governance
      • Optional S108 H8c2 Markov-MTP8 coupled multi-token draft head (CONFIRMED -19.34% vs Parallel)
      • Optional S111 Weft-Geosphere Shell-3 Merkle audited live updates (StaticProof ∧ Receipt ∧ Holdout)
      • Optional S108 H8c3 Batched nullmodem Block-8 E_8 RAM==WIRE==HASH cell bus
```

---

## Verified Empirical & Formal Foundation (`S106–S114`, Honest Law-4 Scorecard)

HoloSphere retains **only** mechanisms that survived preregistered RTX 3080 experiments (with `mlos` Zone-B receipts certifying **source binding and functional/determinism provenance only** — never controlled laptop energy or power) and explicit falsification audits — and transparently documents every falsified hypothesis and structural obstruction in [`research/SCORECARD_S106_S114.md`](research/SCORECARD_S106_S114.md).

> **Verification & Energy Scope Note:** The `51/51` core pure-`Init` `Lean 4.36.0` proofs (`lean/`, `make lean-verify`), `38/38` `LoopCDStrang` proofs (`lean/loopcd_strang/`), and `18/18` `FourierMuxLoopOperators` proofs (`studies/fourier-mux-holosphere-v5/`), together with the `128/128` vendored `silisense` `profile_sha256()` digests (`tests/fixtures/silisense_128_profile_digests.json`), and the offline `nvcc 13.4.92` `ptxas` checks (`make cuda-verify-ptxas` verifies `13` committed zero-spill kernel receipts — `S117` `11/11` + `V3` `2/2` — plus source presence and SHA-256 `8171710f…` of the `27`-kernel core `SU(2)` unit, while full `40/40` core/S117/V3 `0 B`-spill compilation holds locally via `make cuda-build-all` with `nvcc`; separately, `make cuda-verify-e2e` verifies the `+16/16` E2E kernel receipts) are mechanically checked in CI/locally. Live RTX 3080 Laptop (`GA104M`) runtime throughput/latency figures in the table below are **author-reported GPU measurement claims**, not re-run in CPU CI and not bound by the offline `ptxas` receipts. **Uncontrolled Laptop Telemetry Exclusion:** Laptop power and energy telemetry are excluded from repository claims (`mlos` Zone-B receipts certify source binding and functional/determinism provenance only). `include/razor_abi_4byte_sys.h` (`Apache-2.0`) is **layout-compatible** with `Moissanite-Labs/sense` (`MIT`, distinct include guard).

| Track | Mechanism / Experiment | Literal Locked Verdict | Headline Verified Result (`WEIGHTS=0`, Zone-B = Source & Determinism Provenance Only) | Provenance |
| :--- | :--- | :---: | :--- | :--- |
| **`S106 H6c`** | Native Hopf-$S^3$ coupled quaternion residual (`0` extra params) | **`CONFIRMED`** | **`-11.5%` Val BPB** (`2.6612` & `2.6197` vs flat `2.9348` & `3.0295`) at exact `10,818,432`-param parity; even 3-bit PTQ Hopf (`2.663`) beats FP32 flat (`2.982`). *(Caveat: unfused eager ops `2.57×` slower — motivating HoloSphere fusion.)* | `Foundation-0/aletheia#102` |
| **`S107 H7b`** | Path-ordered $SU(2)$ holonomy scan (`T=512` train $\to$ `T=2048` zero-shot) | **`PARTIAL`** | **`-7.37%` (`z=-13.32`)** `4×` `T=2048` BPB vs `RoPE-2D-nGPT`, **`-8.13%`** vs `Block4-RandOrtho`, **`-15.38%`** vs `RoPE-2D-Std`, **`-4.93%`** vs `LieRE-4D` (`N0`). *(Eager `3.913×` slowdown & QK-only $S_3/A_5$ floor motivated `H14a`/`H14c`!)* | `Foundation-0/aletheia#105` |
| **`S107 H7c`** | Orthogonal per-pass looped core (`2+4×3+2 = 16` eff. layers) | **`PARTIAL`** | **`-9.44%` (`z=-42.46`)** vs unclocked `SphereLoop-NoClock`, **`-12.53%`** vs `Unlooped-16L` (`2×` params). Uncovered **`W10-OBS-31`** (`R_test=6` antipodal flip $\phi_5 = 10\pi/11 \approx \pi$) — fixed here by **`acute_cone` / `cayley_acute`**! | `Foundation-0/aletheia#105` |
| **`S108 H8c2`** | `Markov-MTP8` coupled multi-token draft head | **`CONFIRMED`** *(vs Parallel)* | **`-19.34%` (`z=-63.31`)** TF BPB vs `Parallel-MTP8` (`3.7008` vs `4.5879`) and **`-12.37%`** less unrolled exposure-bias drift vs `LocalAR`. | `Foundation-0/aletheia#106` |
| **`S108 H8c3`** | Block-8 $E_8$ `nullmodem` `RAM==WIRE==HASH` cell bus | **`PARTIAL`** | **`99.74%`** field acc / **`98.96%`** exact acc in **`32` payload bits** (`100%` SHA-256). Batched framing (`BatchedNullModemCell`, $M \ge 4$) amortizes total wire to `112` bits/state `< 144` (`ABIOS/3`). | `Foundation-0/aletheia#106` |
| **`S109 H9a–d`** | Raw-deflate learnability obstruction & TerraCore Bingham plates | **`H9a CONFIRMED`**, `H9b–d FALSIFIED` | `13.95×` neural unpredictability jump on raw-deflate (`0.00%` R2 exact decompression); `MHPlate` `100.00%` English & Arabic IR recovery; `0/18` `CS-21` leaks. | `Foundation-0/aletheia#107` |
| **`S110 H10a/b`** | Pruned 4-operator Geosphere-Net (`42/42` live runs) | `H10a PARTIAL`, `H10b FALSIFIED` | **`H10a_Shell1_Cayley2x2` `#1/14`** (`2.3033` vs `2.3976` `-3.94%`, `z=+3.82`, `[C,K]=0`); `H10b_Geosphere_Full` falsified (`2.6976`, `0/4` LOSO). | `Foundation-0/aletheia#109` |
| **`lean/`** *(5 pure-`Init` modules)* | Pure-`Init` `Lean 4.36.0` Algebraic, Chunk32, SECDED, Spinor-Barrington, & Cross-Spine Proofs | **`51/51` Core + `38/38` `LoopCDStrang` + `18/18` `FourierMux`** | **`51/51`** core public theorems (`HoloSphereInvariants` `#1–#36`, `HoloSphereCellOpInvariants` `#37–#40b`, `HoloSphereConvergenceTheorems` `#41–#45`, `HoloSphereSpinorBarrington` `#46–#48` w/ `#46` `[]`, `HoloSphereCrossSpineBridges` `#49–#50`), plus **`38/38`** `LoopCDStrang` and **`18/18`** `FourierMuxLoopOperators` theorems (`0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`, `0` warnings). | `lean/` |
| **`S117` + `S118` + `S119` + `S120`** | Chunk32 Woodbury Ops + `W10-OBS-61` `HMMA.16816` + `16`-Warp `d=512` CellOp `.sys` Canary + `2I` Spinor-Barrington + Cross-Spine Bridges | **`13/13` CI `ptxas` Receipts (`40/40` Local `cuda-build-all`) + Live Zone-B** | Live RTX 3080 (`sm_86`) `d=512, L=12`: **`W10-OBS-61` `HMMA.16816` backward `148,382 tok/s` (`220.84 ms`, `2.409×` over Choice B)**; V3 `d=512` CellOp **`20.51 us/tok`** / **`21.52 us/tok`** E2E (`0`-`POPC` dual-SWAR hot path, `0 B` tied `FWHT_256 × bent4`, **`16/16` live `.sys` BER canary `0.0` bit-exact**, `0` clean PCIe writes, `1/1` DED); `include/razor_abi_4byte_sys.h` (UB-free `64 B` `.sys` ABI + `48/48` upper-bit closure); `holosphere/barrington_su2.py`; `holosphere/bridges.py`. | [`Moissanite-Labs/sense`](https://github.com/Moissanite-Labs/sense) · [`ahrazzle/Holosphere-v2-CayleySU2-15M-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v2-CayleySU2-15M-mlabs) |
| **`S117` E2E Engine** | Persistent Multi-Chunk Fused V3 Training (`holosphere_v3_ext.cu`) + Real-Weight Bare-Metal Inference (`holosphere_v3_infer_sm86.cu`, `D<=512, H<=16`) | **`+16/16` Committed `ptxas` Receipts (`cuda-verify-e2e`) + Live RTX 3080 (pre-refactor sources)** | Live RTX 3080 (measured on pre-refactor sources, not re-run on the committed sources) (`mlos_zone_b_s117_e2e_engine.json`, `c989c697...`, pre-PR capture `git_head: null`): Core `6L` persistent `Chunk32` fwd+bwd **`135,250.38 tok/s` (`3` launches/layer vs `512`)**; `15.23M` `B=1 T=8192` prefill **`47,781.41 tok/s`**; `B=4 T=8192` train (`gc=True`) **`24,053.71 tok/s` (`3.064×` vs Slot-6 `7,851 tok/s`, `2.513×` vs same-batch `B=4` `9,572.5 tok/s`, `2,768.90 MiB`)**; real-weight inference on early 80-step `eval_bpb=4.25` checkpoint (`945,280` `A_16` `uint64_t` blocks, `0` syndrome errors, `1.431e-6` logit parity, `16/16` SEC `0.0` bit-exact, `1/1` DED + `Weft` `16 B` $\Pi_{t_0}$ rollback `64/64` bit-exact, **`466.24 us/tok` / `2,145 tok/s`** trained head & **`464.62 us/tok` / `2,152 tok/s`** `0 B` tied `FWHT_256`). | `holosphere/e2e_engine.py` · `holosphere/e2e_inference.py` |
| **`S114` (`H14a` + `V2`)** | Fused `sm_86` `SU(2)` Holonomy + `Cayley2x2` + `cayley_su2` | **`H14a CONFIRMED` + `V2` Live (`27`-Kernel `SU(2)` Source SHA + Local `cuda-build-all`)** | **`27`-kernel `SU(2)` `0 B`-spill unit (`make cuda-build-all`)**: **`0.6313×` `RoPE-2D-nGPT`** (`71.57 ms`, **`-13.4%` VRAM**, `6.35×` vs eager `H7b`); `Cayley2x2` **`9.77×`**, `Hopf-S^3+Cayley2x2` **`28.58×`**; measured FP32 parity `<= 5.87e-6` (V1 fiber-major `348.37 GB/s` = `97.69%` Triad; V2 zero-permute `329.40 GB/s` = `92.37%` Triad). | `Moissanite-Labs/kernels#3` |
| **`S114` (`H14b`)** | Equal-Wall-Clock (`CS-08`) + Equal-Step `15M` Showdown (`7` arms × `3` seeds) | **`CONFIRMED`** | **`3/3` unlooped `HoloSphere-V2` arms pass ALL gates (`C1/C2/C3`)**: **`#1` SFU-free `CayleySU2`** **`-11.31%`** Eq-WC `T=2048` (`t=-15.43, p_t=0.00418`; **`-20.16%`** vs `RoPE-2D-Std`), **`-4.80%`** Eq-WC `T=512` (`p_t=0.00228`); **`#2` `Stage1a-Cayley2x2`** **`-10.81%`** (`p_t=0.00155`, **`#1` Eq-Step `-7.40%` `p_t=0.000079`**); **`#3` `SU2-Unlooped`** **`-10.00%`**. `RoPE+MarkovMTP8` control `+0.66%` (zero MTP confound). | `research/SCORECARD_S106_S114.md` |
| **`S114` (`H14c`)** | Full Covariant $(Q,K,V)$ + $\Pi_t^{-1} O_t$ on Non-Abelian $S_3$ / $A_5$ (`5` arms × `3` seeds) | **`FALSIFIED`** | `Full-Covariant-QKV` ranked **`#1/5` on $S_3$ (`35.30%` OOD, `+15.81 pp` vs `RoPE` `p_t=0.00943`)**, below locked `>= 50%` gate (`+4.24 pp` vs `QK-Only`); $A_5$ remained near chance (`2.58%` vs `2.42%` `RoPE`). Directly confirms the **softmax convex-hull group-closure obstruction**. | `research/SCORECARD_S106_S114.md` |

---

## Repository Layout

- **`cuda/v6_silisphere/` & `receipts/v6_silisphere/`** — Flagship **Holosphere-v6-Quaternion-Cayley-SECDED (`HoloSphere-V6 15M`)** bare-metal `sm_86` engine (`17/17` `<= 40`-register inference + `4/4` `<= 128`-register `train_ext` `0 B`-spill kernels), standalone PyTorch/SLHS modeling & inference (`modeling_silisphere_v2.py`, `run_silisphere2_inference.py`), pure-stdlib / pure-$\mathbb{Q}$ fail-closed verifier (`verify_silisphere_v2.py`), C++17 arena selftest, and receipts matching [`ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v6-Quaternion-Cayley-SECDED-mlabs).
- **`cuda/v5_silisphere/` & `receipts/v5_silisphere/`** — Prior **Holosphere-v5-A16-BlockH4-SECDED (`HoloSphere-V5 15M`)** bare-metal `sm_86` engine (`14/14` `<= 40`-register `0 B`-spill kernels), standalone PyTorch/SLHS modeling & E2E inference (`modeling_silisphere_v5.py`, `run_e2e_inference.py`, `train_and_verify_silisphere_v5.py`), pure-stdlib / pure-$\mathbb{Q}$ fail-closed verifier (`verify_silisphere_v5.py`), C++20 reference selftest, and receipts matching [`ahrazzle/Holosphere-v5-A16-BlockH4-SECDED-mlabs`](https://huggingface.co/ahrazzle/Holosphere-v5-A16-BlockH4-SECDED-mlabs).
- **`holosphere/geometry/`** — Exact $SU(2) \cong S^3$ quaternion algebra (`su2.py`, incl. SFU-free pure-rational `cayley_su2`), Hopf fibration / `H6c` residual / `acute_cone` & rational `cayley_acute` Safe-Hopf clocks / $S^3$ width schedules (`hopf.py`), Beltrami `[C,K]=0` 2×2 Cayley blocks with exact closed-form reverse-mode adjoint (`beltrami.py`), $SO(k)$-equivariant Poloidal Bingham (`bingham.py`), and Darboux dark-mode diagnostics (`darboux.py`).
- **`holosphere/telemetry.py`** — Pure-stdlib one-way `Sense -> HoloSphere` step-boundary telemetry & tuning contract (`HoloSphereStepTelemetry`, `HoloSphereTuningProfile`; zero `torch`, zero sensor I/O, `128/128` `profile_sha256()` parity with [`Moissanite-Labs/sense`](https://github.com/Moissanite-Labs/sense)).
- **`holosphere/chunk32_ops.py` & `include/razor_abi_4byte_sys.h`** — `C=32` `O(T/32)`-VRAM closed-form Woodbury PyTorch custom ops (`holosphere_s117::chunk32_fwd`/`chunk32_bwd`, `register_fake`/`register_autograd`, `torch.compile(fullgraph=True)` clean, pure-stdlib fallback), `H_256 × bent4` byte injection, `23`-bit Gumbel, `ptxas_s117_zero_spill_receipt.json` & `ptxas_v3_frontier_zero_spill_receipt.json` verifiers, and cacheline-aligned `64 B` `.sys` Razor ABI (`sizeof=64, alignof=64`, `16 B` `HoloSpherePiRollback16`; honest `0/48 -> 48/48` upper-bit closure via folded `bit1^bit2^bit3` & rotated bit-plane `b = epoch & 3`).
- **`holosphere/barrington_su2.py` & `holosphere/bridges.py`** — Pure-stdlib exact $\mathbb{Q}(\sqrt{5})$ Spinor-Barrington `2I ⊂ SU(2)` `O(S)` DAG-to-HoloSphere compiler and pure-$\mathbb{Z}/\mathbb{Q}/\mathbb{Q}(\sqrt{5})$ cross-spine `BRIDGE_11` (symplectic `bent4` / `[16,11,4]` carry-cover) & `BRIDGE_12` (non-scalar Krein–Holonomy $K_t$) certifier.
- **`holosphere/e2e_engine.py` & `holosphere/e2e_inference.py`** — End-to-end fused persistent `Chunk32` training custom ops (`holosphere_v3::chunk32_fused_fwd`/`chunk32_fused_bwd`, `FusedA16BlockH4STECuda`, `FastHardFMNMXTangentCayleySTE`, `torch.compile(fullgraph=True)` clean), bare-metal `A_16 Block-H4` real-weight autoregressive inference engine (linking `include/razor_abi_4byte_sys.h`), pure-stdlib `A_16`/dual-SWAR/`Weft` `16 B`/`Razor` `64 B` ABI verifiers, and fail-closed `ptxas_e2e_engine_zero_spill_receipt.json` + Zone-B live receipt checks.
- **`holosphere/kernels/`** — Unified typed dispatch (`dispatch.py`), custom reverse-mode additive suffix-sum PyTorch adjoint (`torch_ops.py`), Ampere `sm_86` CUDA/PTX bridge (`cuda_bridge.py`, `csrc/` — `13` committed CI `ptxas` receipts + `16/16` E2E receipts; `40/40` local `cuda-build-all`), Triton bridge (`triton_bridge.py`), and `siliquant` $A_{16}$/$E_8$ register quantization bridge (`siliquant_bridge.py`).
- **`holosphere/models/`** — Flagship `HoloSphereTransformer` (`transformer.py`, with opt-in batch-uniform variable-depth `r ∈ {1..4}` & step telemetry hooks), kernel-isomorphic `HoloSphereBlock` & `CovariantSU2Attention` (`blocks.py`), named presets across `S106–S114` plus Phase-2 surgical `s114_stage1a_cayley` / `s114_stage1b_cayley_vardepth` (`config.py`), matched baselines (`controls.py`: `RoPE-2D`, `LieRE-4D`, `Block4-RandOrtho`, `DiagonalDarcyEMA`), `MarkovMTP8Head` / `ParallelMTP8Head` / `LocalARByteDecoder` (`heads.py`), `WeftAuditShell` Composed Triple Gate + Shell-3 Merkle ledger (`weft_shell.py`), and batched `nullmodem` $E_8$ cell bus (`nullmodem_e8.py`).
- **`holosphere/benchmarks/` & `benchmarks/`** — Deterministic $S_3$ / $A_5$ non-Abelian state tracking & Dyck bracket probes (`tasks.py`), `PREREG-S114` CPU preflight + RTX 3080 harness (`prereg_s114_suite.py`), and `PREREG-S114` Amendment-1 `S107`/`S108` convergence harness (`benchmarks/s114_s107_s108_convergence.py`).
- **`docs/MANIFESTO.md`** — Founding Silicon–Geometry Isomorphism Manifesto (`float4` = $SU(2)$ quaternion, pure-additive backward adjoint, rational Cayley Safe-Hopf law, and `PREREG-S114` falsifiable kill gates).
- **`lean/` & `studies/fourier-mux-holosphere-v5/`** — Pure-`Init` `Lean 4.36.0` mechanized algebraic invariants (`5` core modules, **`51/51`** public theorems; `lean/loopcd_strang/`, **`38/38`** theorems; `studies/fourier-mux-holosphere-v5/`, **`18/18`** theorems; `0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`, `0` warnings; verify via `make lean-verify verify-loopcd-strang verify-fourier-mux`).
- **`research/`** — Complete verified Law-4 scorecard ([`SCORECARD_S106_S114.md`](research/SCORECARD_S106_S114.md)), deep kernel-transformer isomorphism specification ([`ARCHITECTURE_KERNEL_ISOMORPHISM.md`](research/ARCHITECTURE_KERNEL_ISOMORPHISM.md)), and Phase-2 `S110`/`S111`/`S115` surgical integration spec ([`S110_S111_SURGICAL_INTEGRATION.md`](research/S110_S111_SURGICAL_INTEGRATION.md)).
- **`tests/`** — Assertion-free 3-mode isolated `-I` CPU test suite (`-I -B`, `-I -O -B`, `-I -B -W error`), FP64 `gradcheck`, exact algebraic checks, and repo hygiene gate.

---

## Quickstart (CPU-Safe, Zero GPU Required)

```bash
# Editable install (no isolated build network fetch required)
python3 -m pip install --no-build-isolation --no-deps -e .

# Run full 3-mode isolated CPU verification suite (-I -B, -I -O -B, -I -B -W error)
make test-3mode

# Run PREREG-S114 CPU preflight (FP64 gradcheck + covariant QKV + acute-cone + CS-08 parity)
make bench-cpu

# Verify all pure-Init Lean 4.36.0 suites (51 core + 38 LoopCDStrang + 18 FourierMux, requires lean 4.36.0)
make lean-verify verify-loopcd-strang verify-fourier-mux

# Verify HoloSphere-V4 Monarch-2 receipts & negative controls
make verify-v4-monarch2

# Verify 13 pinned nvcc 13.4.92 ptxas kernel receipts (S117 11/11 + V3 2/2) + 27-kernel SU(2) source SHA on CPU
make cuda-verify-ptxas
# Compile all 40/40 core/S117/V3 sm_86 kernels offline via local nvcc (0 B spills enforced)
make cuda-build-all

# Verify Holosphere-v6-Quaternion-Cayley-SECDED (HoloSphere-V6 15M) C++17 reference, pure-Q provers & 3x -I CPU parity
make test-v6
# Compile all 17/17 V6 inference + 4/4 train_ext sm_86 kernels via local nvcc & verify 0 spill, 0 LDL/STL
make cuda-audit-sass-v6

# Verify prior Holosphere-v5-A16-BlockH4-SECDED (HoloSphere-V5 15M) C++20 reference, pure-Q gates & 3x -I CPU parity
make test-v5
```

```python
import torch
from holosphere import HoloSphereTransformer, build_preset_config

cfg = build_preset_config("s114_entity", d_model=128, n_heads=4, base_d_ff=352, n_pre=1, n_core=2, n_suffix=1)
model = HoloSphereTransformer(cfg)
tokens = torch.randint(0, cfg.vocab_size, (2, 32))
logits, trace = model(tokens, r_loops=6, return_trace=True)
```

---

## License

Licensed under the **Apache License 2.0** (matching [Moissanite-Labs/kernels](https://github.com/Moissanite-Labs/kernels)). See [`LICENSE`](LICENSE).
