# CDQI v4 on the Apple M1 Max 16-Core Neural Engine

This study measures how CDQI v4, a bounded 45,958-parameter sequence model with fixed-point linear bounds, runs on a live Apple M1 Max 16-core Neural Engine (ANE H13). It pairs on the exact same 9 frozen ARM64 checkpoints with the M1 Max Metal study for Moissanite-Labs/holosphere#31 (`d9a421b6058ba7f1f1b33c7c08d874090f42d7a2`).

Hardware researchers and kernel engineers can use these live measurements and the offline verifier to check fixed-point margins, half-precision overflow modes, native 4-bit lookup-table inference, and ANE dispatch scaling.

## Plain-Language Summary of Key Findings

- **Exact Q15.16 headroom (`5,508` rows):** In Q15.16 (a signed fixed-point format with 15 integer bits and 16 fractional bits, capped at plus or minus 32,767), every linear row across all 9 trained seeds (`612` rows per checkpoint) stays more than 1,000x below overflow. The largest exact bound sits on `w_down` between `28.3780` and `30.5758` (`1,071.66x` to `1,154.66x` headroom).
- **Three-way FP16 `CBNorm64` split on ANE vs CPU:** Under `norm = 436` (`2,304` blocks across 9 checkpoints), naive CPU FP16 fails on `100%` of blocks (`105` NaNs and `2,199` silent zeros). Naive live ANE hides overflow at `norm = 16` and `64` via extended accumulation, then returns `64/2,304` silently distorted finite blocks at `norm = 436` (`max_err = 2.12788`).
- **Silent zeros vs separate prescaling:** Product-prescaled FP16 turns the `105` CPU NaNs at `norm = 436` into `105/2,304` silent zeros on ANE (`0 * Inf -> 0`). Prescaling the gate and up branches separately before multiplying yields `0/2,304` NaNs, Infs, silent zeros, and distorted blocks on both CPU and live ANE (`max_err = 0.01907` on ANE).
- **RoPE `ReLU^2` contrast (live ANE through `norm = 256`, FP64 beyond):** On the matched RoPE baseline (`45,312` parameters, aligned channel `146`, `8/0` ANE ops including `4` anchor ops), live ANE `w_down` grows quadratically from `35.19` (`norm = 11.8`) to `1,035.0` (`norm = 64`) and `16,560.0` (`norm = 256`, `ReLU^2 = 56,679.67`). Analytical FP64 values cross binary16 `65,504` at `norm = 275.21` and reach `164,407.01` (`w_down = 48,004.22`) at `norm = 436` (not run live on ANE at `436`), versus `10.453` for separate-prescaled CDQI v4 (`4,592x` smaller).
- **End-to-end live ANE recall (`11,232` evals):** Native FP16 ANE matches CPU FP32 argmax on `100.00%` of all `2,880` real recall examples (`T = 32` to `512`, `0` CPU ops, `0` non-finite logits). Native 4-bit lookup-table weights (`constexpr_lut_to_dense`) stay within `0.52` percentage points of CPU FP32 for `Plain W4` and within `0.35` percentage points for `W4-H64`. In this sample, `W4-H64` leads `Plain W4` by `1` to `5` examples per length (`T512` is `558` vs `557` of `576`, `13` wins, `5` losses, and `27` ties across `45` checkpoint-length pairs), which sits within sampling noise (the paired Metal study ties at `2,837` correct each over `T32` to `T512`).
- **Normalized unanchored ANE dispatch and energy scaling:** For the normalized CDQI v4 linear-plus-`CBNorm64`-plus-gated-residual block (`106` ops/layer, `0` non-finite outputs everywhere), CoreML keeps 1 layer on CPU through `S = 256` and flips to ANE (`106/0`) at `S = 512`. Stacked 16 layers (`1,696` ops) stay on CPU at `S = 1`, dispatch prematurely to ANE at `S = 32` (`4.66x` slower than CPU and `3.22x` higher `PSTR` energy), cross over on energy at `S = 256` (`0.91x` latency yet `1.12x` lower `PSTR` and `2.01x` lower `PSVR`), and win on both latency and energy at `S = 512` (`1.42x` faster, `1.30x` higher throughput, `1.71x` lower system-total `PSTR` energy, `2.61x` lower `PSVR` energy).

## Evidence Split and Execution Boundaries

This study separates exact mathematical certificates from live hardware measurements:

- **Part E (Exact Mathematical Bounds and Emulation):** Exact rational `Q15.16` row bounds (`Fraction` arithmetic, ceiling square root) over all `612` rows in each of `9` frozen ARM64 checkpoints (`5,508` rows total), exact binary16 `||w_i||_1` row norms, exact `r_NA = K / 2^17` rounding drift, and exact signed `Q15.16` integer emulation (`cdqi_v4_q15_16_layer_bounds.csv` and `cdqi_v4_ane_projections_and_2p.csv`).
- **Part I (Live 16-Core ANE Hardware Measurements):** Native CoreML `MLProgram` runs compiled for iOS 18 targets on Apple M1 Max (`MacBookPro18,2`, macOS `27.2.1`, `64 GiB` unified memory, `coremltools 9.0`), verified by `MLComputePlan` (`cpu_ops == 0`) plus live `IOReport` `ANE0 DCS` byte counters and `Tick-2+` `AppleSMC` power rails (`PSTR`, `PSVR`, `PHPC`, `PMVR`).

For micro-accuracy and recall graphs (Tables 2 through 5), each MIL graph includes a parallel `4 x 1024 x 1024` FP16 anchor branch so CoreML does not fold tiny `d = 64` layers onto CPU.

That anchor adds `4` ANE ops and `8.00 MiB` of the `>= 8.12 MiB` `ANE0 DCS` reads in those tables. Placement therefore rests on `MLComputePlan` (`cpu_ops == 0`), the live ANE hardware divergence signatures, and the unanchored `ANE0 DCS` counters in Tables 6 and 7.

Unanchored dispatch and latency/energy runs (Tables 6 and 7) use no anchor branch. Each layer runs the normalized CDQI v4 block (`norm1`, `wq`/`wk`/`wv`/`wo` with a local `q+k+v` proxy, `out_ball1`, `g1`, `norm2`, separate-prescaled SwiGLU `CBNorm64`, `w_down`, `out_ball2`, and `g2`).

Outer and recurrent ops (`key_emb`, `val_emb`, `in_norm`, `w_beta`, 4-tap delay, WY recurrence, CSOT/RMD softmax, `final_norm`, and `head`) remain excluded from the unanchored timing graphs.

In end-to-end recall (Table 5), all linear layers and post-mixer normalizers run live on 16-core ANE (`cpu_ops == 0`). Stage A runs `wq`, `wk`, `wv`, and `w_beta` (`9` to `10` ANE ops including `4` anchor ops).

Stage B runs `wo`, `out_ball1`, `norm2`, separate-prescaled SwiGLU `CBNorm64`, `w_down`, `out_ball2`, `final_norm`, both gated residuals, and `head` (`107` to `116` ANE ops including `4` anchor ops).

Host CPU FP64 runs the remaining recall ops: `key_emb`, `val_emb`, `in_norm`, `norm1`, the 4-tap delay mixer, `q`/`k`/`v` normalization, `beta` sigmoid, chunk-16 HouseholderDelta WY, readout `y_rec` normalization, and CSOT/RMD/sink softmax.

During checkpoint export, the PyTorch FP32 WY implementation matched sequential recurrence within `max_err = 3.58e-07`.

## Part E: Exact Q15.16 Rational Certification (9 Checkpoints)

All 9 deterministic checkpoints (`45,958` parameters, `0.0` causal leak, `torch 2.16.0` ARM64 single-thread) certify `612/612` linear rows exactly in rational arithmetic (`data/cdqi_v4_q15_16_layer_bounds.csv`, `81` rows). All `9/9` checkpoints match the paired M1 Max Metal study bit-for-bit on `weights_sha256` (`ckpt0_canonical = 3aba2b044fa6...` through `ckpt8_s8 = 00672b8828bd...`).

| Layer | Shape | Canonical Q15.16 Bound | 9-Seed Q15.16 Range | Min Headroom | 9-Seed Exact FP16 L1 |
| --- | --- | ---: | --- | ---: | --- |
| `wq` | `64x64` | 15.8425 | 14.6789 to 17.8284 | 1837.92x | 5.8769 to 7.2286 |
| `wk` | `64x64` | 17.8689 | 16.4203 to 18.8779 | 1735.73x | 6.1481 to 7.0346 |
| `wv` | `64x64` | 22.2043 | 20.2895 to 24.4713 | 1338.99x | 7.2705 to 8.9996 |
| `wo` | `64x64` | 18.8673 | 18.0992 to 20.2266 | 1620.00x | 6.3348 to 7.3946 |
| `w_beta` | `4x64` | 15.1964 | 13.1996 to 18.0260 | 1817.76x | 5.1406 to 7.0666 |
| `w_gate` | `128x64` | 18.8171 | 17.1236 to 20.1814 | 1623.63x | 7.0078 to 8.1203 |
| `w_up` | `128x64` | 18.7650 | 17.6191 to 19.7824 | 1656.37x | 7.0407 to 7.9846 |
| `w_down` | `64x128` | 29.8121 | 28.3780 to 30.5758 | 1071.66x | 11.5225 to 12.5709 |
| `head` | `32x64` | 20.5036 | 20.0031 to 20.7086 | 1582.29x | 8.3935 to 8.8855 |

## Part I: Live 16-Core ANE vs CPU FP16 CBNorm64 Overflow Proof

Each row pools all `9` frozen checkpoints (`2,304` 64-channel blocks per row, `216` runs in `data/cdqi_v4_cbnorm64_live_ane.csv`). Every `cpuAndNE` run has `cpu_ops == 0` (`4` anchor ops included and `8.00 MiB` of the `>= 8.12 MiB` `ANE0 DCS` reads).

`Max Err vs FP64` covers non-failed (finite, non-silent-zero) blocks only, which is why `stress_436` `naive_fp16` `cpuOnly` reports `0.00000` at `2,304/2,304` failed blocks.

| Regime | Variant | Units | ANE/CPU Ops | NaN | Inf | Silent Zero | Distorted (>0.5) | Max Err vs FP64 | Max `w_down` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_t256` | `naive_fp16` | `cpuOnly` | `0/24` | 0 | 0 | 0 | 0 | 0.03692 | 9.852 |
| `real_t256` | `naive_fp16` | `cpuAndNE` | `24/0` | 0 | 0 | 0 | 0 | 0.06422 | 9.867 |
| `real_t256` | `product_prescaled_fp16` | `cpuOnly` | `0/36` | 0 | 0 | 0 | 0 | 0.03588 | 9.859 |
| `real_t256` | `product_prescaled_fp16` | `cpuAndNE` | `36/0` | 0 | 0 | 0 | 0 | 0.06324 | 9.867 |
| `real_t256` | `separate_gate_up_prescaled_fp16` | `cpuOnly` | `0/51` | 0 | 0 | 0 | 0 | 0.03592 | 9.875 |
| `real_t256` | `separate_gate_up_prescaled_fp16` | `cpuAndNE` | `51/0` | 0 | 0 | 0 | 0 | 0.06324 | 9.867 |
| `spec_16` | `naive_fp16` | `cpuOnly` | `0/24` | 0 | 0 | 1 | 0 | 0.04112 | 10.422 |
| `spec_16` | `naive_fp16` | `cpuAndNE` | `24/0` | 0 | 0 | 0 | 0 | 0.09285 | 10.430 |
| `spec_16` | `product_prescaled_fp16` | `cpuOnly` | `0/36` | 0 | 0 | 0 | 0 | 0.03449 | 10.391 |
| `spec_16` | `product_prescaled_fp16` | `cpuAndNE` | `36/0` | 0 | 0 | 0 | 0 | 0.09382 | 10.422 |
| `spec_16` | `separate_gate_up_prescaled_fp16` | `cpuOnly` | `0/51` | 0 | 0 | 0 | 0 | 0.03831 | 10.414 |
| `spec_16` | `separate_gate_up_prescaled_fp16` | `cpuAndNE` | `51/0` | 0 | 0 | 0 | 0 | 0.09382 | 10.430 |
| `stress_64` | `naive_fp16` | `cpuOnly` | `0/24` | 0 | 0 | 2016 | 0 | 0.03264 | 7.406 |
| `stress_64` | `naive_fp16` | `cpuAndNE` | `24/0` | 0 | 0 | 0 | 0 | 0.01652 | 10.453 |
| `stress_64` | `product_prescaled_fp16` | `cpuOnly` | `0/36` | 0 | 0 | 0 | 0 | 0.03561 | 10.438 |
| `stress_64` | `product_prescaled_fp16` | `cpuAndNE` | `36/0` | 0 | 0 | 0 | 0 | 0.01909 | 10.461 |
| `stress_64` | `separate_gate_up_prescaled_fp16` | `cpuOnly` | `0/51` | 0 | 0 | 0 | 0 | 0.04036 | 10.461 |
| `stress_64` | `separate_gate_up_prescaled_fp16` | `cpuAndNE` | `51/0` | 0 | 0 | 0 | 0 | 0.01854 | 10.453 |
| `stress_436` | `naive_fp16` | `cpuOnly` | `0/24` | 105 | 0 | 2199 | 0 | 0.00000 | 0.000 |
| `stress_436` | `naive_fp16` | `cpuAndNE` | `24/0` | 0 | 0 | 0 | 64 | 2.12788 | 10.523 |
| `stress_436` | `product_prescaled_fp16` | `cpuOnly` | `0/36` | 105 | 0 | 0 | 0 | 0.04024 | 9.758 |
| `stress_436` | `product_prescaled_fp16` | `cpuAndNE` | `36/0` | 0 | 0 | 105 | 0 | 0.01714 | 9.766 |
| `stress_436` | `separate_gate_up_prescaled_fp16` | `cpuOnly` | `0/51` | 0 | 0 | 0 | 0 | 0.03791 | 10.461 |
| `stress_436` | `separate_gate_up_prescaled_fp16` | `cpuAndNE` | `51/0` | 0 | 0 | 0 | 0 | 0.01907 | 10.453 |

Separate gate and up prescaling eliminates all three failure modes on both hardware targets, cutting live ANE error at `norm = 436` by `111.6x` compared with `naive_fp16` (`0.01907` vs `2.12788`).

## Part I + Part E: All 9 Linear Layers and Astra Adaptive 2^p Gain on ANE

All 9 layers (`612/612` rows) on canonical `ckpt0` run with `0` CPU ops and `0` non-finite outputs across FP16, native 4-bit `Plain W4`, and native 4-bit `W4-H64` (`data/cdqi_v4_ane_projections_and_2p.csv`, `60` rows; op counts include `4` anchor ops). Splitting `w_down` (`64 x 128`) into two 64-channel LUT4 convolutions (Split-K) keeps all `10/0` (`Plain W4`) and `12/0` (`W4-H64`) ops on ANE.

| Layer | Shape | FP16 Ops | FP16 RMSE | Plain W4 Ops | Plain W4 RMSE (`W` / `W_hat`) | W4-H64 Ops | W4-H64 RMSE (`W` / `W_hat`) |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `wq` | `64x64` | `6/0` | 0.00026 | `6/0` | 0.06669 / 0.00023 | `7/0` | 0.07161 / 0.00028 |
| `wk` | `64x64` | `6/0` | 0.00029 | `6/0` | 0.07296 / 0.00024 | `7/0` | 0.07789 / 0.00029 |
| `wv` | `64x64` | `6/0` | 0.00027 | `6/0` | 0.08069 / 0.00023 | `7/0` | 0.07718 / 0.00028 |
| `wo` | `64x64` | `6/0` | 0.00023 | `6/0` | 0.06030 / 0.00020 | `7/0` | 0.04545 / 0.00022 |
| `w_beta` | `4x64` | `6/0` | 0.00027 | `6/0` | 0.06656 / 0.00025 | `7/0` | 0.06464 / 0.00031 |
| `w_gate` | `128x64` | `6/0` | 0.00040 | `6/0` | 0.07780 / 0.00036 | `7/0` | 0.08308 / 0.00040 |
| `w_up` | `128x64` | `6/0` | 0.00041 | `6/0` | 0.07811 / 0.00037 | `7/0` | 0.07977 / 0.00041 |
| `w_down` | `64x128` | `6/0` | 0.00070 | `10/0` | 0.15917 / 0.00081 | `12/0` | 0.15617 / 0.00090 |
| `head` | `32x64` | `6/0` | 0.00070 | `6/0` | 0.12313 / 0.00063 | `7/0` | 0.16664 / 0.00074 |

Scaling inputs by `2^p` before ANE execution and dividing by `2^p` afterward recovers precision lost to ANE early-zero truncation (V022, where small products with exponent sum below `-16` flush to zero). For `W4-H64`, `V022 EZ Prods/Tok` sums both the `H_64` rotation convolution and the rotated LUT4 convolution.

Because `w_down` sits more than `1,000x` below `32,767`, `p = 10` (`1,024x` gain) executes with `0` non-finite outputs and `0` Q15.16 overflows in both regimes.

On `small_bulk_0p01`, raising `p` from `0` to `10` cuts live ANE error vs `W_hat` by `12.13x` (`FP16`), `7.95x` (`Plain W4`), and `7.75x` (`W4-H64`). It eliminates `99.4%` to `99.7%` of V022 early-zero products and lifts emulated Q15.16 SQNR from `71.54` to `71.64 dB` up to `92.24` to `131.97 dB`.

Against original unquantized `W`, `p = 0` to `10` cuts `FP16` error by `10.69x`, whereas 4-bit `Plain W4` and `W4-H64` stay flat at `1.00x` and `1.00x` because 4-bit weight quantization dominates total error.

| Regime | Weight Format | `p` | Max Pre-Unscale | V022 EZ Prods/Tok | RMSE vs `W` | RMSE vs `W_hat` | Emulated Q15.16 SQNR (dB) | Overflows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_t256` | `fp16` | 0 | 7.758 | 74.66 | 7.027e-04 | 6.207e-04 | 100.24 | 0 |
| `real_t256` | `fp16` | 4 | 124.125 | 7.25 | 7.009e-04 | 6.160e-04 | 100.59 | 0 |
| `real_t256` | `fp16` | 10 | 7944.000 | 0.06 | 7.013e-04 | 6.165e-04 | 100.59 | 0 |
| `real_t256` | `lut4_w4_plain` | 0 | 7.758 | 21.42 | 1.592e-01 | 8.100e-04 | 111.59 | 0 |
| `real_t256` | `lut4_w4_plain` | 4 | 124.125 | 2.09 | 1.592e-01 | 8.032e-04 | 135.64 | 0 |
| `real_t256` | `lut4_w4_plain` | 10 | 7944.000 | 0.00 | 1.592e-01 | 8.023e-04 | 173.24 | 0 |
| `real_t256` | `lut4_w4_h64` | 0 | 7.883 | 14.20 | 1.562e-01 | 9.036e-04 | 92.22 | 0 |
| `real_t256` | `lut4_w4_h64` | 4 | 126.125 | 1.58 | 1.562e-01 | 8.817e-04 | 92.24 | 0 |
| `real_t256` | `lut4_w4_h64` | 10 | 8072.000 | 0.00 | 1.562e-01 | 8.799e-04 | 92.24 | 0 |
| `small_bulk_0p01` | `fp16` | 0 | 0.078 | 1940.81 | 7.421e-05 | 7.414e-05 | 71.64 | 0 |
| `small_bulk_0p01` | `fp16` | 4 | 1.241 | 309.95 | 7.797e-06 | 7.050e-06 | 94.53 | 0 |
| `small_bulk_0p01` | `fp16` | 10 | 79.438 | 10.81 | 6.944e-06 | 6.110e-06 | 100.59 | 0 |
| `small_bulk_0p01` | `lut4_w4_plain` | 0 | 0.077 | 1116.58 | 1.592e-03 | 6.377e-05 | 71.54 | 0 |
| `small_bulk_0p01` | `lut4_w4_plain` | 4 | 1.241 | 119.03 | 1.592e-03 | 8.828e-06 | 95.58 | 0 |
| `small_bulk_0p01` | `lut4_w4_plain` | 10 | 79.438 | 3.06 | 1.592e-03 | 8.022e-06 | 131.97 | 0 |
| `small_bulk_0p01` | `lut4_w4_h64` | 0 | 0.079 | 767.44 | 1.564e-03 | 6.724e-05 | 71.59 | 0 |
| `small_bulk_0p01` | `lut4_w4_h64` | 4 | 1.262 | 74.41 | 1.562e-03 | 1.032e-05 | 90.56 | 0 |
| `small_bulk_0p01` | `lut4_w4_h64` | 10 | 80.750 | 2.16 | 1.562e-03 | 8.671e-06 | 92.24 | 0 |

## Part I: End-to-End Live 16-Core ANE Recall (9 Checkpoints)

Every row pools all `9` frozen checkpoints (`data/cdqi_v4_ane_recall.csv`, `162` rows, `11,232` live ANE evaluations with `0` CPU ops in Stage A/B and `0` non-finite logits).

On `T256_null`, `44/864` (`5.09%`) shuffled targets collide with their unshuffled true labels in this seed draw, accounting for the `5.09%` (`44/864`) CPU FP32 accuracy versus `3.125%` uniform chance (`1/32`).

| Eval Regime | Examples | CPU FP32 | ANE FP16 (Parity) | ANE Plain W4 (Parity) | ANE W4-H64 (Parity) |
| --- | ---: | ---: | --- | --- | --- |
| `T32` | 576 | 99.48% | 99.48% (100.00%) | 98.96% (99.48%) | 99.83% (99.31%) |
| `T64` | 576 | 100.00% | 100.00% (100.00%) | 99.65% (99.65%) | 100.00% (100.00%) |
| `T128` | 576 | 99.31% | 99.31% (100.00%) | 99.31% (99.65%) | 99.65% (99.65%) |
| `T256` | 576 | 98.44% | 98.44% (100.00%) | 98.09% (98.44%) | 98.78% (99.31%) |
| `T512` | 576 | 97.22% | 97.22% (100.00%) | 96.70% (98.44%) | 96.88% (98.96%) |
| `T256_null` | 864 | 5.09% | 5.09% (99.88%) | 5.21% (98.73%) | 5.09% (98.84%) |

## Part I: Unanchored Planner Dispatch Cliff and Tick-2+ Energy Scaling

Without a synthetic anchor branch, CoreML's planner keeps a standalone 1-layer normalized `d = 64` CDQI v4 block (`106` ops) on CPU through `S = 256` and switches to ANE at `S = 512` (`data/cdqi_v4_ane_summary.json`, `0` non-finite outputs, `max |x| <= 4.2148`).

| Sequence Length `S` | ANE/CPU Ops | Median Latency (us) | ANE0 DCS Read (KiB/iter) | Non-Finite | Max Output `|x|` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `0/106` | 42.42 | 0.0 | 0 | 2.6855 |
| 32 | `0/106` | 43.65 | 0.0 | 0 | 3.2793 |
| 256 | `0/106` | 123.31 | 0.0 | 0 | 3.3633 |
| 512 | `106/0` | 345.56 | 155.7 | 0 | 3.7656 |
| 1024 | `106/0` | 422.29 | 162.6 | 0 | 3.6602 |
| 2048 | `106/0` | 615.48 | 171.4 | 0 | 4.2148 |

Stacking 16 unanchored normalized `d = 64` layers (`1,696` ops) shifts dispatch down to `S = 32`. All `24` bursts (`3` randomized rounds per `(S, units)` in `data/cdqi_v4_ane_latency_energy_bursts.csv` and `data/cdqi_v4_ane_latency_energy.csv`) passed with `0` non-finite outputs (`max |x| <= 3.8633`), `0` rejected SMC reads, and `0.0 < gpu_avg_watts < 1.5 W`.

Quiet idle SMC telemetry measured system-total `PSTR = 16.25 W`, `PSVR = 4.92 W`, and `PHPC+PMVR = 15.04 W` across `2` samples (`3` ticks, `0` rejected reads).

Because the uncalibrated `PHPC+PMVR` rail sum exceeds system-total `PSTR` on `22/24` bursts, Table 7 reports system-total `PSTR` and `PSVR` directly (with `PHPC+PMVR` kept in the CSVs strictly as a rail sum). Table 7 measures timing and energy of the 16-layer stack rather than 16-layer numerical accuracy.

| `S` | Units | ANE/CPU Ops | Median p50 (us) | Throughput (tok/s) | ANE0 DCS (KiB) | PSTR (uJ/tok) | Delta PSTR (uJ/tok) | PSVR (uJ/tok) | GPU Range (W) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `cpuAndNE` | `0/1696` | 115.54 | 7,057.7 | 0.0 | 3321.40 | 1019.15 | 1623.38 | 1.0856 to 1.1060 |
| 1 | `cpuOnly` | `0/1696` | 111.25 | 7,353.3 | 0.0 | 3031.26 | 780.17 | 1543.73 | 1.0126 to 1.1227 |
| 32 | `cpuAndNE` | `1696/0` | 1430.67 | 23,307.4 | 2126.0 | 749.10 | 87.66 | 228.50 | 0.9816 to 1.0205 |
| 32 | `cpuOnly` | `0/1696` | 307.00 | 96,414.3 | 0.7 | 232.87 | 66.19 | 128.48 | 0.9937 to 1.0590 |
| 256 | `cpuAndNE` | `1696/0` | 1509.29 | 177,842.0 | 2447.3 | 111.36 | 16.42 | 38.98 | 0.9949 to 1.0927 |
| 256 | `cpuOnly` | `0/1696` | 1375.54 | 181,219.7 | 3.6 | 124.42 | 36.61 | 78.30 | 1.1024 to 1.2716 |
| 512 | `cpuAndNE` | `1696/0` | 1614.25 | 286,358.0 | 2249.1 | 63.29 | 6.55 | 23.64 | 0.9441 to 1.0588 |
| 512 | `cpuOnly` | `0/1696` | 2287.40 | 220,936.4 | 3.6 | 108.34 | 35.62 | 61.68 | 1.0931 to 1.1189 |

At `S = 32`, CoreML dispatches 16 layers to ANE prematurely, making `cpuAndNE` `4.66x` slower than CPU and `3.22x` higher in `PSTR` energy per token due to fixed graph dispatch overhead.

At `S = 256`, ANE crosses over on energy across all 3 rounds before median latency (`0.91x` 3-round median latency, `1.12x` lower `PSTR`, `2.23x` lower delta `PSTR`, `2.01x` lower `PSVR`).

At `S = 512`, ANE wins on both speed and energy: `1.42x` lower latency, `1.30x` higher throughput, `1.71x` lower `PSTR`, `5.44x` lower delta `PSTR`, `2.61x` lower `PSVR`, and `6.33x` lower delta `PSVR`.

## Build, Reproduce, and Offline Verification

The native Objective-C++ runner compiles into `../bin/cdqi_v4_ane_runner` so zero binaries sit inside this study folder. Passing `SENSE_DIR=/nonexistent` builds standalone without live telemetry. `make selftest` runs a CPU-only binary16 arithmetic selftest (it loads no CoreML model).

```sh
# Offline verification (pure Python 3 stdlib, Linux or macOS)
./r4.sh

# Build native CoreML runner and run CPU-only binary16 arithmetic selftest (macOS)
make build
make selftest

# Standalone zero-telemetry build
make SENSE_DIR=/nonexistent build
```

## Scope Limitations and Falsification Boundaries

- **Arithmetic boundary:** Apple's M1 Max ANE executes binary16 activations and native 4-bit LUT weights rather than native signed `Q15.16` integer arithmetic. All `Q15.16` bounds and SQNR numbers are exact rational proofs and integer emulations, while ANE results measure live FP16 and `constexpr_lut_to_dense` hardware behavior.
- **Model scale and training scope:** Measurements cover the 1-layer `d = 64` synthetic direct-KV recall task (`45,958` parameters, 280 training steps on ARM64 PyTorch `2.16.0`) up to `T = 512` on ANE, plus stacked 16-layer unanchored normalized timing graphs (which omit embeddings, `w_beta`, delay, WY, CSOT/RMD softmax, and `head`). Larger hidden dimensions or multi-billion-parameter language models are not tested here.
- **Host platform scope:** Live ANE latency, `IOReport`, and `AppleSMC` readings come from one M1 Max host (`MacBookPro18,2`, macOS `27.2.1`, AC power). Floating-point training on x86-64 yields slightly different checkpoint weights than ARM64.
- **Falsification triggers:** Any verified run showing non-zero `cpu_ops` on anchored ANE runs, any non-finite output on unanchored normalized timing runs, any NaN, Inf, silent zero, or distorted block (`>0.5`) in separate-prescaled FP16 `CBNorm64`, any Q15.16 row bound exceeding `32,767`, or any byte mismatch between `README.md` and `data/` falsifies the claims above.
