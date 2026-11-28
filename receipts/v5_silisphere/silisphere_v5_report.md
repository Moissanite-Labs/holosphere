# SiliSphere (`HoloSphere-V5` 15M) — Live RTX 3080 (`sm_86`) Verification Report

**Status:** `FAIL_GATE_WOODBURY_AND_B16_SPEEDUP` (`G1=True`, `G2=True`, `G3=False [woodbury_overhead=3.245% > 3.000% (FAIL)]`, `G4=False [b16_speedup=3.92x < 4.00x (FAIL)]`)
**Provenance:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
**Hugging Face Release:** [`ahrazzle/SiliSphere`](https://huggingface.co/ahrazzle/SiliSphere)

## 1. Architecture, Zero-Alias Orthogonality & `sm_86` SASS Audit (`G1`)
- **Model Scale:** `D=512, H=16, L=6, d_ff=800`, `54` `A_16` layers (`936,960` blocks, `syndrome_errors=0`), zero learned embedding table and zero dense `512x256` output projection in HBM (table-free CUDA byte inject; `33,280 B` `Monarch-3` FP16 head factors streamed to SMEM; `256 B` hoisted `8x8` Woodbury `r=4`).
- **Zero-Alias Input (`H_2 x (H_256 x bent4)`):** `unique_vectors=260/260`, `input_aliases=0`, `max_offdiag_dot=0`.
- **SASS Audit (`bench` + `.so`):** `bench` `14` kernels (`max_reg=40<=48`, `stack=0`, `local=0`, `LDL/STL=0`), `.so` `14` kernels (`max_reg=40<=48`, `stack=0`, `local=0`, `LDL/STL=0`).
- **Runtime Hygiene:** `coarse_cudaMemGetInfo_delta_1k_steps=0 B` (pre-allocated arena post-instantiation), `tree_reduce_max_diff=0.00e+00` (`0` ULP across 4 multi-scale vectors).

## 2. Corpus Training, Cal-Only Selection & Held-Out Eval (`G2`)
- **Strict 3-Slice Disjointness (`holosphere-v3-flagship-corpus`, `overlap=0`, `split_disjoint_verified=True`):** `train` (`[0, 18336511)`), `cal` (`[18336511, 18402047)`), `held_out_eval` (`eval.bin`, `600` steps / `19,660,800` train tokens, `train_wall=0.0s`).
- **Disjoint `cal` Quantization Selection (`T=8192` tail `1024`, `n=8` cal chunks):** `Block-H4` (`sqnr=native-A16`, `cal_nll=1.5634`, `cal_bpb=2.2554`) vs `Sloane Had.16.3` (`sqnr=17.52 dB`, `cal_nll=1.5680`, `cal_bpb=2.2621`) -> selected **`Block-H4` (`had_mode=0`)**.
- **Zero-Backprop Antithetic ES Polish (`0 B` backprop activations, disjoint cal slice `n=8`):** `before_cal_nll=1.51102` -> `after_cal_nll=1.51097` (`kept=True`).
- **Disjoint `LoopCD-Hidden` Calibration (`cal` slice, includes `omega=0.0` baseline):** `best_omega=0.0000` (`k_selected=1`), `cal_k1_nll=1.5110` -> `cal_selected_nll=1.5110`.
- **Single Untouched Held-Out Eval (`T8192_tail1024`, consistent token-weighted `tot_nll / tot_tok`):**
  - `HoloSphere-V4 15M` (measured live on identical split): `nll=1.9001`, `bpb=2.7412`, `ppl=6.686`
  - `HoloSphere-V5` Weight Source: `reused_staged_safetensors_a16_block_h4` (`sha256=d17227a1b341...`, 0 retraining)
  - **`SiliSphere` Selected (`Block-H4`):** `nll=1.8958`, `bpb=2.7350`, `ppl=6.658` (vs V4 `2.7412 BPB` / `6.686 PPL`), `T512` `eval_k1_bpb=2.9407`, `eval_k2_probe_bpb=3.0507`.

## 3. Non-Vacuous Parity, Full-Tile `64-bit` SECDED, On-Device `Murmur3-fmix32` IRIS & Interleaved Woodbury (`G3`)
- **FP32 `.slhs` vs PyTorch Parity:**
  - `B=1 K=1 (wb=1, 32 steps)`: `max_abs_err=2.084e-04 <= 1.0e-03`, `top1=32/32`
  - `B=1 K=2 LoopCD (32 steps, probe_w=0.15)`: `max_abs_err=1.746e-04 <= 1.0e-03`, `top1=32/32`, `nonvacuous_delta_vs_k1=2.110e+00`
  - `Woodbury wb=1 vs wb=0 nonvacuous_delta=3.702e-01`, `BOS=256 strict reject non-256=True`, `B>0 BOS/OOB reject=True`
  - `B=16 K=1 (16 steps x 16 = 256 logits)`: `max_abs_err=2.632e-04 <= 1.0e-03`, `top1=256/256`
- **Cayley-SU(2) & Interleaved `A/B/B/A` Woodbury:** `cayley_norm_drift=1.172e-07`, `woodbury_norm_drift=1.709e-08`, **`woodbury_overhead=3.245% > 3.000% (FAIL)`** (`paired_ab_ba=3.238% +/- 0.033%`).
- **64-bit `Hamming(72,64)` SECDED + On-Device `Murmur3-fmix32` IRIS:** `B=1` SEC non-LSB `=3/3` (`max_diff=0.0e+00`), `B=16` all-tiles SEC `=4/4` (`max_diff=0.0e+00`), ECC-bit `=1/1`, DED zero-logits+rollback `=3/3` (`rollback_ok=True`), On-Device `Murmur3-fmix32` IRIS trap `=1/1`, `B>0` BOS/OOB trap `=1/1`.

## 4. Live `100 Hz` Interleaved NVML Throughput & Energy (`G4`)
- **`B=1` (`wb=1`, full SECDED+Woodbury):** `3678.63 tok/s` (`0.2718 ms/tok`, `iqr=0.0001 ms`), `nvml=57.87 W`, `62.77 tok/J`, `0.01593 J/tok`, `wh=0.02605`, `peak_temp=67.0 C`, `hz=100.0 Hz (162 samples)` (vs `V3` ref: `1,895 tok/s` / `40.15 tok/J`; `V4` ref: `2,141.86 tok/s` / `49.30 tok/J`).
- **`B=1` (`wb=0`):** `3798.01 tok/s` (`0.2633 ms/tok`, `iqr=0.0001 ms`), `65.41 tok/J`, `hz=100.0 Hz (160 samples)`.
- **`B=1 K=2 LoopCD`:** `3215.02 tok/s` (`0.3110 ms/tok`), `56.17 tok/J`, `hz=100.0 Hz`.
- **`B=16` (`wb=1`):** **`14418.36 tok/s`** (`1.1097 ms/step`, `b16_speedup=3.92x < 4.00x (FAIL)`), `nvml=59.71 W`, **`241.47 tok/J`**, `wh=0.02654`, `hz=100.0 Hz (160 samples)`.

## 5. Hugging Face Artifact Verification (`ahrazzle/SiliSphere`)
- **`silisphere_v5_15m.slhs`:** `9,942,656 B` (`sha256=5e59786b83e814909368198a366fc071b36c9887b06b35a12b20ac91abf61b3a`)
- **`model.safetensors`:** `9,020,624 B` (`sha256=a951e07b5c33c66d8ff37f738c2c3c028d541d0c8c44f5d080f998f4c04a0da3`)
- **`SHA256SUMS`:** `10` files verified clean (`0` extra unlisted files, `0` host leaks).
