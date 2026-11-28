# SiliSphere (`HoloSphere-V5` 15M) — Live RTX 3080 (`sm_86`) Verification Report

**Status:** `FAIL_GATE_WOODBURY_OVERHEAD` (`G1=True`, `G2=True`, `G3=False [woodbury_overhead=3.133% > 3.0%]`, `G4=True`)
**Provenance:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
**Hugging Face Release:** [`ahrazzle/SiliSphere`](https://huggingface.co/ahrazzle/SiliSphere)

## 1. Architecture, Zero-Alias Orthogonality & `sm_86` SASS Audit (`G1`)
- **Model Scale:** `D=512, H=16, L=6, d_ff=800`, `54` `A_16` layers (`936,960` blocks, `syndrome_errors=0`), zero HBM input/output vocab tables (`Monarch-3` `512->256` CTA-SMEM + `256 B` hoisted `8x8` Woodbury `r=4`).
- **Zero-Alias Input (`H_2 x (H_256 x bent4)`):** `unique_vectors=260/260`, `input_aliases=0`, `max_offdiag_dot=0`.
- **SASS Audit (`bench` + `.so`):** `bench` `14` kernels (`max_reg=40<=48`, `stack=0`, `local=0`, `LDL/STL=0`), `.so` `14` kernels (`max_reg=40<=48`, `stack=0`, `local=0`, `LDL/STL=0`).
- **Runtime Hygiene:** `dynamic_alloc_1k_steps=0 B`, `tree_reduce_max_diff=0.00e+00` (`0` ULP).

## 2. Corpus Training, Hadamard Ablation & ES Polish (`G2`)
- **Training (`holosphere-v3-flagship-corpus`, `overlap=0`):** `600` steps (`19,660,800` tokens, `train_wall=951.0s`).
- **Held-Out Eval Comparison (`T8192_tail1024`, consistent token-weighted `tot_nll / tot_tok`):**
  - `HoloSphere-V4 15M` (measured live on identical split): `nll=1.9001`, `bpb=2.7412`, `ppl=6.686`
  - `HoloSphere-V5 BF16` (trained raw): `nll=1.8957`, `bpb=2.7349`, `ppl=6.657`
  - `A_16 Block-H4` (54 layers): `sqnr=17.78 dB`, `t8192_nll=1.8957`, `bpb=2.7349`
  - `A_16 Sloane Had.16.3` (54 layers): `sqnr=17.61 dB`, `t8192_nll=1.8995`, `bpb=2.7403`
  - **Selected `A_16` Rotation:** `Block-H4` (`had_mode=0`), final exported `t8192_bpb=2.7349` (`ppl=6.657` vs V4 `ppl=6.686`).
- **Zero-Backprop Antithetic ES Polish (`0 B` backprop activations, disjoint cal slice `n=8`):** before `val_nll=1.89566` -> after `val_nll=1.89568` (`kept=False`).
- **Disjoint `LoopCD-Hidden` Calibration (`K=2` final block):** `omega=-0.2000`, `cal_k1_nll=1.5100` -> `cal_k2_loopcd_nll=1.5696`, held-out `eval_k2_bpb=3.0021` (vs `eval_k1_bpb=2.9341`).

## 3. Non-Vacuous Parity, `64-bit` SECDED, IRIS & Woodbury Overhead (`G3`)
- **FP32 `.slhs` vs PyTorch Parity:**
  - `B=1 K=1 (wb=1, 32 steps)`: `max_abs_err=1.669e-04`, `top1=32/32`
  - `B=1 K=2 LoopCD (32 steps)`: `max_abs_err=1.665e-04`, `top1=32/32`, `nonvacuous_delta_vs_k1=1.456e+00`
  - `Woodbury wb=1 vs wb=0 nonvacuous_delta=3.750e-01`, `BOS=256 strict reject non-256=True`
  - `B=16 K=1 (16 steps x 16 = 256 logits)`: `max_abs_err=2.518e-04`, `top1=256/256`
- **Cayley-SU(2) & Woodbury:** `cayley_norm_drift=1.154e-07`, `woodbury_norm_drift=2.513e-08`, **`woodbury_overhead=3.133%` (exceeds `3.0%` latency-overhead target by `0.133 pp` / `+0.35 us` at `0.260 ms` baseline)**.
- **64-bit `Hamming(72,64)` SECDED + IRIS:** SEC non-LSB `=3/3` (`max_diff=0.0e+00`), ECC-bit `=1/1`, DED halt `=3/3`, Golden IRIS trap `=1/1`.

## 4. Live `100 Hz` NVML Throughput & Energy (`G4`)
- **`B=1` (`wb=1`, full SECDED+Woodbury):** `3723.34 tok/s` (`0.2686 ms/tok`), `nvml=57.31 W`, `64.96 tok/J`, `0.01540 J/tok`, `wh=0.02548`, `peak_temp=66.0 C`, `hz=100.0 Hz (160 samples)` (vs `V3` baseline: `1,895 tok/s` / `40.15 tok/J`; `V4` ref: `2,141.86 tok/s` / `49.30 tok/J`).
- **`B=1` (`wb=0`):** `3840.01 tok/s` (`0.2604 ms/tok`), `65.89 tok/J`, `hz=100.0 Hz`.
- **`B=1 K=2 LoopCD`:** `3248.44 tok/s` (`0.3078 ms/tok`), `57.09 tok/J`, `hz=100.0 Hz`.
- **`B=16` (`wb=1`):** **`16130.37 tok/s`** (`0.9919 ms/step`, `4.33x` `B=1`), `nvml=58.94 W`, **`273.80 tok/J`**, `wh=0.02620`, `hz=100.0 Hz (160 samples)`.

## 5. Hugging Face Artifact Verification (`ahrazzle/SiliSphere`)
- **`silisphere_v5_15m.slhs`:** `9,942,656 B` (`sha256=45a58183088995878a9e9e513bb088d369498fbcbb88dc899ed610edb403b4dc`)
- **`model.safetensors`:** `9,020,624 B` (`sha256=d17227a1b341a7a83fd862b3b1892f2d074ade58343f842061a1b1b8defee30f`)
