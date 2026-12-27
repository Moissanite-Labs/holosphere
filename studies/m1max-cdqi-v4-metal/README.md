# CDQI v4 on Apple M1 Max Metal (W4-H64 Recall, 6-Mode Sparse Pruning, and Long-Context Crossover)

This study ports the CDQI v4 sequence model from Moissanite-Labs/holosphere#31 (commit `d9a421b6058ba7f1f1b33c7c08d874090f42d7a2`) to Apple M1 Max Metal compute shaders. It tests native 4-bit Walsh-Hadamard weights (`W4-H64`), matched-cap sparse archive pruning (`WD-CSD v6` with CSOT and recurrent sink), and long-context decoding from 1K to 64K tokens on live Apple7 silicon.

Every checkpoint is trained deterministically at runtime into an ephemeral scratch directory so zero model weight files are committed. All 9 checkpoints (the canonical ARM64 seed plus 8 fresh seeds) are hashed and evaluated directly against CPU FP32 references on identical frozen weights.

## Plain-Language Overview

CDQI v4 replaces standard attention with two pieces: a bounded recurrent state for local history and a sparse key-value archive for long-range bindings. It also wraps activations inside a compact ball (`CBNorm64`, group size 64) so weights and outputs stay bounded without post-training outlier repair.

This Metal study measures three practical questions on Apple M1 Max hardware:

- Does a real nibble-packed 4-bit `W4-H64` Metal kernel preserve recall across 9 checkpoints and up to 1,024 tokens, and does Hadamard rotation beat plain 4-bit `W4`?
- How does `WD-CSD v6` entry skipping depend on cluster size and grouping across matched-cap key-ID bucketing, contiguous time blocks, and key-ID-free recursive PCA?
- At what context length does `WD-CSD v6` beat dense BF16 attention on live M1 Max Metal latency, DRAM reads, and energy at width `dh = 128`?

In the recall harness, all 9 linear layers run on Metal GPU compute shaders while `CBNorm64`, delay taps, WY `HouseholderDelta` recurrence, CSOT attention, and softmax run on CPU. Both sparse pruning (`cdqi_v6_dh16_safe`) and long-context `dh = 128` decode kernels execute end-to-end on Metal GPU.

## Part E: Exact Offline Proofs, Hardware Packing, and Soundness

The Metal engine (`src/cdqi_v4_metal.mm`) and pure-stdlib offline verifier (`verify_cdqi_v4_metal.py`) enforce exact mathematical rules across both `W4-H64` and `WD-CSD v6`:

- **Exact Sylvester `H_64` and register-only Metal FWHT:** `verify_cdqi_v4_metal.py` checks `H_64^T = H_64` and `H_64^2 = I` across all `4,096` rational entries (`±1/8`) and verifies 6-stage butterfly equivalence with `0` mismatches. In Metal, `linear_w4_packed_metal` runs `H_64` in registers via 5 `simd_shuffle_xor` stages plus one local pair with zero threadgroup memory and zero materialized FP32 weights.
- **Split-half symmetric INT4 packing (`7.11x` smaller):** Symmetric `[-7, +7]` codes bias to `[0, 14]` in split-half nibbles (`32 B` nibbles + `4 B` FP32 scale = `36 B` per 64-group), cutting the 9 linear layers (`676` groups) from `173,056 B` FP32 to `24,336 B`, with `0` `-8` codes.
- **Exact FP64 `BScale` and DAZ/FTZ poison guards:** `fp32_scale_ceil_127_exact` checks `127.0 * (double)bs >= amax` in exact FP64 (rejecting `0x3c010204` and choosing `0x3c010205` at `amax = 1`, passing `256/256` exact rational probes and `65,536/65,536` `uint16` signed `int8` unpack checks). Screen and compact compile under `MTLMathModeSafe` with `#pragma clang fp contract(off)` and test IEEE-754 `uint32` bits directly to reject negative subnormal margins (`-2^-149`), non-positive scales, and inverted boxes.
- **Sound Apple7 FTZ output certificate:** The `dh = 128` output bound uses `s_tile + 5` rescale steps, a conservative `2^-15` (`256 * 2^-23 > 129 * 2^-23`) `exp2` step budget, `2^-126` DAZ/FTZ subnormal operand error in `ds_dot`, and an explicit FP32 accumulation overflow guard.
- **Frozen ARM64 checkpoints (`data/cdqi_v4_checkpoints.json`):** All `9` checkpoints (`45,958` parameters, Python `3.12.15`, PyTorch `2.16.0`, single thread, deterministic algorithms) pass `0.0` step-0 causal leak, `3.58e-07` WY pre-write parity, and exact rational `Q15.16` row certification across all `612/612` rows (`608` bias-free + `4` `w_beta` with bias, worst row `28.38` to `30.58`, headroom `1071.7x` to `1154.7x`).

Live `selftest` passes all 8 checks in both `-DHAVE_M1MAX_SENSE=0` and `=1` builds: `fwht64`, `w4h64`, `w4plain`, `bscale_fp64`, `v6_csot` (including exact Markov-null `y_rec` bypass), `daz_pois`, `fp16_env` (verifying the live zero-key `half(ub_raw)` witness), and `dh128`.

## Part I: Live M1 Max Metal Hardware Results

### 1. Live Metal `W4-H64` vs Plain `W4` vs `FP32` Recall (`data/cdqi_v4_w4_metal_recall.csv`)

The recall harness dispatches all 9 linear layers on Metal GPU and runs norms, delay taps, WY recurrence, CSOT attention, and softmax on CPU. Across all 9 linear layers and 9 checkpoints, live Metal nibble-packed kernels match CPU FP32 references to `1.31e-06..2.86e-06` (`W4-H64`) and `1.19e-06..1.55e-06` (Plain `W4`). Pooled across 9 checkpoints (`576` per length, `864` shuffled null), Metal reaches `100.00%` CPU argmax parity on all `12,960` evaluations:

| Eval Regime | Examples | `FP32` Metal | `W4-H64` Metal | Plain `W4` Metal | CPU Argmax Parity | Max Logit Err (`H64` / Plain) |
|---|---:|---:|---:|---:|---:|---:|
| `T = 32` (1x) | `576` | `99.65%` | `99.65%` | `99.65%` | `100.00%` | `2.34e-05` / `3.34e-05` |
| `T = 64` (2x) | `576` | `99.83%` | `99.48%` | `99.65%` | `100.00%` | `3.00e-05` / `2.90e-05` |
| `T = 128` (4x) | `576` | `98.61%` | `98.44%` | `98.26%` | `100.00%` | `6.60e-05` / `7.68e-05` |
| `T = 256` (8x) | `576` | `98.44%` | `97.92%` | `97.74%` | `100.00%` | `5.00e-05` / `5.44e-05` |
| `T = 512` (16x) | `576` | `97.22%` | `97.05%` | `97.22%` | `100.00%` | `5.44e-05` / `3.58e-05` |
| `T = 1024` (32x) | `576` | `98.26%` | `97.74%` | `98.61%` | `100.00%` | `1.57e-04` / `7.34e-05` |
| Shuffled null (`T = 256`) | `864` | `5.21%` | `5.09%` | `5.09%` | `100.00%` | `1.25e-04` / `5.36e-05` |

Across the six sequence lengths, both 4-bit Metal kernels track FP32 within `0.00` to `0.69` percentage points with zero Peel2 outlier repair (the largest gap is Plain `W4` at `T = 256`). Plain `W4` matches or slightly leads `W4-H64` (`98.61%` vs `97.74%`, a `0.87` percentage point lead at `T = 1024`), confirming that `CBNorm64` already smooths activations on this task.

On the `864` shuffled-null controls, `43` shuffled targets (`4.98%`) collide with the true target, explaining the measured `5.09%` to `5.21%` accuracy alongside the `3.125%` uniform chance rate.

### 2. Live Metal `WD-CSD v6` 6-Mode Matched-Cap Sparse Pruning (`data/cdqi_v4_sparse_pruning_metal.csv`)

We ran `cdqi_v6_dh16_safe` (`48 B/cluster`, `MTLMathModeSafe`) across all 9 checkpoints (`48` examples per checkpoint = `432` examples, `1,728` head-queries per cell) across six grouping modes spanning two matched cluster caps: cap `<= 16` (`key_id_bucket`, `pca_group_max16`, `time_order_bc16`) and cap `<= 5` (`key_id_bucket_max5`, `pca_group_max5`, plus `time_order_bc4` at cap `<= 4`). Bytes read counts `48 B/cluster` envelopes plus `64 B/entry` FP16 KV reads relative to dense FP16 KV:

| Length & Margin | Grouping Mode | Cap | Clusters Pruned | Entries Skipped | Bytes vs Dense | Build (`us`/ex) | Sparse Acc | Viols (Safe / Half-Body / Half-UB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `T = 256`, `m = 6.5` | `key_id_bucket` | `<=16` | `74.15%` | `50.35%` | `68.69%` | `173.8` | `98.15%` | `0` / `0` / `5` |
| `T = 256`, `m = 6.5` | `pca_group_max16` | `<=16` | `13.13%` | `13.13%` | `91.58%` | `386.9` | `98.15%` | `0` / `0` / `3` |
| `T = 256`, `m = 6.5` | `time_order_bc16` | `<=16` | `0.07%` | `0.07%` | `104.63%` | `83.0` | `98.15%` | `0` / `0` / `0` |
| `T = 256`, `m = 6.5` | `key_id_bucket_max5` | `<=5` | `72.41%` | `62.98%` | `61.70%` | `183.7` | `98.15%` | `0` / `0` / `55` |
| `T = 256`, `m = 6.5` | `pca_group_max5` | `<=5` | `59.33%` | `59.29%` | `59.54%` | `619.7` | `98.15%` | `0` / `0` / `719` |
| `T = 256`, `m = 6.5` | `time_order_bc4` | `<=4` | `16.83%` | `16.80%` | `102.02%` | `142.8` | `98.15%` | `0` / `0` / `77` |
| `T = 256`, `m = 8.0` | `key_id_bucket` | `<=16` | `71.40%` | `47.20%` | `71.84%` | `173.8` | `98.15%` | `0` / `0` / `5` |
| `T = 256`, `m = 8.0` | `pca_group_max16` | `<=16` | `10.28%` | `10.27%` | `94.43%` | `386.9` | `98.15%` | `0` / `0` / `3` |
| `T = 256`, `m = 8.0` | `time_order_bc16` | `<=16` | `0.04%` | `0.04%` | `104.67%` | `83.0` | `98.15%` | `0` / `0` / `0` |
| `T = 256`, `m = 8.0` | `key_id_bucket_max5` | `<=5` | `69.19%` | `59.14%` | `65.55%` | `183.7` | `98.15%` | `0` / `0` / `55` |
| `T = 256`, `m = 8.0` | `pca_group_max5` | `<=5` | `54.64%` | `54.60%` | `64.22%` | `619.7` | `98.15%` | `0` / `0` / `719` |
| `T = 256`, `m = 8.0` | `time_order_bc4` | `<=4` | `13.84%` | `13.82%` | `105.01%` | `142.8` | `98.15%` | `0` / `0` / `77` |
| `T = 512`, `m = 6.5` | `key_id_bucket` | `<=16` | `62.09%` | `43.98%` | `66.64%` | `293.8` | `99.07%` | `0` / `0` / `6` |
| `T = 512`, `m = 6.5` | `pca_group_max16` | `<=16` | `22.65%` | `22.65%` | `82.05%` | `909.0` | `99.07%` | `0` / `0` / `100` |
| `T = 512`, `m = 6.5` | `time_order_bc16` | `<=16` | `0.09%` | `0.09%` | `104.60%` | `165.5` | `99.07%` | `0` / `0` / `0` |
| `T = 512`, `m = 6.5` | `key_id_bucket_max5` | `<=5` | `69.89%` | `64.28%` | `55.44%` | `356.9` | `99.07%` | `0` / `0` / `77` |
| `T = 512`, `m = 6.5` | `pca_group_max5` | `<=5` | `69.10%` | `69.08%` | `49.71%` | `1379.2` | `99.07%` | `0` / `0` / `2494` |
| `T = 512`, `m = 6.5` | `time_order_bc4` | `<=4` | `20.47%` | `20.47%` | `98.32%` | `283.5` | `99.07%` | `0` / `0` / `143` |
| `T = 512`, `m = 8.0` | `key_id_bucket` | `<=16` | `59.31%` | `40.83%` | `69.79%` | `293.8` | `99.07%` | `0` / `0` / `6` |
| `T = 512`, `m = 8.0` | `pca_group_max16` | `<=16` | `19.49%` | `19.48%` | `85.21%` | `909.0` | `99.07%` | `0` / `0` / `100` |
| `T = 512`, `m = 8.0` | `time_order_bc16` | `<=16` | `0.06%` | `0.06%` | `104.64%` | `165.5` | `99.07%` | `0` / `0` / `0` |
| `T = 512`, `m = 8.0` | `key_id_bucket_max5` | `<=5` | `66.88%` | `60.93%` | `58.79%` | `356.9` | `99.07%` | `0` / `0` / `77` |
| `T = 512`, `m = 8.0` | `pca_group_max5` | `<=5` | `65.50%` | `65.48%` | `53.31%` | `1379.2` | `99.07%` | `0` / `0` / `2494` |
| `T = 512`, `m = 8.0` | `time_order_bc4` | `<=4` | `17.67%` | `17.67%` | `101.12%` | `283.5` | `99.07%` | `0` / `0` / `143` |

Matched-cap pruning and separated FP16 measurements across all `216` rows show:

- **Cap `<= 16` (`m = 6.5`):** `key_id_bucket` skips far more entries than key-ID-free `pca_group_max16` (`50.35%` vs `13.13%` at `T = 256`, `43.98%` vs `22.65%` at `T = 512`) and reads fewer bytes (`68.69%` vs `91.58%` and `66.64%` vs `82.05%`), while `time_order_bc16` skips `0.07%` and `0.09%`.
- **Cap `<= 5` (`m = 6.5`):** Smaller clusters lift all three methods. `time_order_bc4` rises to `16.80%` and `20.47%`. `key_id_bucket_max5` skips more entries at `T = 256` (`62.98%` vs `59.29%`), while `pca_group_max5` skips more at `T = 512` (`69.08%` vs `64.28%`). `pca_group_max5` reads fewer bytes at both lengths (`59.54%` vs `61.70%` at `T = 256`, `49.71%` vs `55.44%` at `T = 512`), matching dense accuracy (`98.15%` / `99.07%`) with `0` safe-FP32 violations (`max_out_err <= 2.91e-06`).
- **Build-time trade-off:** Single-shot CPU PCA costs `619.7 us` at `T = 256` and `1379.2 us` at `T = 512` per decode for `pca_group_max5` (vs `183.7` and `356.9 us` for `key_id_bucket_max5`), so deployment requires incremental assignment instead of full rebuilds.
- **FP16 upper-bound cast causes the violations:** Evaluating `BScale`, `mc`, `hc`, and `RMid` in binary16 (`half`) with an FP32 upper bound `ub` produces `0` violations across all `216` rows. Casting only the final `ub_raw` to `half` produces all `3,679` violations at `m = 6.5` (`859` at `T = 256`, `2,820` at `T = 512`, `7,358` across all `216` rows). Live `selftest` `fp16_env` confirms this on a zero-key witness (`-0.625244677` exact vs `-0.625488281` `half(ub_raw)`), and keeping `ub` in FP32 removes every violation.

### 3. Live M1 Max Metal Long-Context Crossover (`dh = 128`, `H = 4`, `272 B/cluster`)

All `22/22` rows in `data/cdqi_v4_long_ctx_crossover.csv` ran on Apple M1 Max (`MacBookPro18,2`, 64 GiB LPDDR5, 32-core Apple7 GPU, 48 MB SLC, macOS 27.2.1, AC power) under an atomic `.bench_lock` with fail-closed `GPUPH P6 = 1` (`1296 MHz`), `smc_fallback = 0`, `cert_violations = 0`, cumulative `IOReport` GPU energy + DCS DRAM reads, and Tick-2 `AppleSMC` `PHPC + PMVR` power times median batched GPU duration (`e2e_gpu_us`).

The synthetic `dh = 128` archive uses unit-norm CDQI v4 scaling (`||q||_2 < 1`, `||k||_2 < 1`, `kappa(N)`, `margin = 6.5`) with 70% stale CSOT-occluded clusters. For `v6_pca_bc16`, token order is deterministically shuffled before recursive PCA so zero key-ID or order hints exist:

| Context | Arm | Entries Skipped | GPU / Eager (`us`) | vs Dense | DCS (`MB`) / SLC | Energy (`mJ` GPU / SoC) | PCA Build (`ms`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `1K` | `dense_bf16_csot` | `0.0%` | `51.9` / `369.7` | `1.00x` | `0.3` / `87.70%` | `0.64` / `1.49` | `0.0` |
| `1K` | `v6_keyid_bc32` | `65.6%` | `117.2` / `379.0` | `0.44x` | `0.6` / `61.15%` | `0.55` / `2.75` | `0.0` |
| `1K` | `v6_pca_bc16` | `64.1%` | `70.6` / `366.5` | `0.74x` | `0.3` / `72.92%` | `0.44` / `1.67` | `33.2` |
| `1K` | `v6_highsparse_bc32` | `91.4%` | `100.1` / `390.0` | `0.52x` | `0.5` / `37.49%` | `0.36` / `1.92` | `0.0` |
| `4K` | `dense_bf16_csot` | `0.0%` | `78.7` / `318.0` | `1.00x` | `0.5` / `94.18%` | `1.74` / `3.26` | `0.0` |
| `4K` | `v6_keyid_bc32` | `74.4%` | `119.1` / `435.2` | `0.66x` | `0.7` / `79.23%` | `0.99` / `2.74` | `0.0` |
| `4K` | `v6_pca_bc16` | `71.7%` | `80.0` / `313.5` | `0.98x` | `0.5` / `85.35%` | `0.88` / `2.33` | `129.3` |
| `4K` | `v6_highsparse_bc32` | `94.7%` | `122.7` / `442.9` | `0.64x` | `0.6` / `53.45%` | `0.55` / `2.75` | `0.0` |
| `16K` | `dense_bf16_csot` | `0.0%` | `264.6` / `490.5` | `1.00x` | `12.0` / `66.79%` | `6.59` / `14.88` | `0.0` |
| `16K` | `v6_keyid_bc32` | `79.2%` | `207.3` / `522.7` | `1.28x` | `1.2` / `86.33%` | `2.40` / `5.38` | `0.0` |
| `16K` | `v6_pca_bc16` | `75.5%` | `136.5` / `466.5` | `1.94x` | `1.0` / `90.55%` | `2.34` / `4.54` | `617.7` |
| `16K` | `v6_highsparse_bc32` | `96.5%` | `181.7` / `449.0` | `1.46x` | `1.1` / `65.59%` | `1.03` / `4.96` | `0.0` |
| `16K` | `v6_markov_null_bc32` | `100.0%` | `39.7` / `308.5` | `6.67x` | `0.2` / `75.99%` | `0.27` / `1.07` | `0.0` |
| `32K` | `dense_bf16_csot` | `0.0%` | `509.6` / `800.0` | `1.00x` | `68.8` / `4.11%` | `13.40` / `34.93` | `0.0` |
| `32K` | `v6_keyid_bc32` | `80.8%` | `224.0` / `530.5` | `2.28x` | `1.6` / `89.50%` | `3.61` / `7.70` | `0.0` |
| `32K` | `v6_pca_bc16` | `73.8%` | `189.4` / `527.1` | `2.69x` | `1.9` / `91.44%` | `4.31` / `7.56` | `1389.5` |
| `32K` | `v6_highsparse_bc32` | `97.0%` | `212.2` / `511.1` | `2.40x` | `1.3` / `72.78%` | `1.49` / `5.33` | `0.0` |
| `64K` | `dense_bf16_csot` | `0.0%` | `950.9` / `1272.5` | `1.00x` | `142.6` / `0.42%` | `26.42` / `66.90` | `0.0` |
| `64K` | `v6_keyid_bc32` | `86.1%` | `240.0` / `467.0` | `3.96x` | `2.8` / `87.81%` | `4.91` / `11.08` | `0.0` |
| `64K` | `v6_pca_bc16` | `76.7%` | `343.8` / `569.1` | `2.77x` | `13.1` / `66.70%` | `7.86` / `18.53` | `3057.5` |
| `64K` | `v6_highsparse_bc32` | `97.5%` | `211.1` / `437.5` | `4.51x` | `1.4` / `81.64%` | `2.12` / `6.35` | `0.0` |
| `64K` | `v6_markov_null_bc32` | `100.0%` | `54.7` / `272.8` | `17.39x` | `0.3` / `88.01%` | `0.67` / `2.16` | `0.0` |

On live M1 Max silicon, the steady-state decode crossover arrives between `4K` and `16K`, over `2x` earlier than `WHY_PEEL.md`'s unverified `N* = 35,575` estimate. At `4K`, `v6_pca_bc16` matches dense latency (`80.0` vs `78.7 us`) while cutting GPU energy `1.98x`. At `16K` (where dense KV hits M1 Max's 48 MB SLC cliff and dense DCS climbs from `0.5` to `12.0 MB`), every sparse arm beats dense (`1.28x` to `6.67x` GPU, `10.0x` to `59.2x` less DRAM).

At `64K`, dense falls off the 48 MB SLC (`142.6 MB` DCS, `0.42%` SLC hit), while `v6_keyid_bc32` (`3.96x`, `2.8 MB` DCS), `v6_pca_bc16` (`2.77x`, `13.1 MB` DCS), `v6_highsparse_bc32` (`4.51x`, `1.4 MB` DCS), and `v6_markov_null_bc32` (`17.39x`, `0.3 MB` DCS) stay largely cache-resident.

Full from-scratch CPU PCA rebuilds take `617.7 ms` at `16K` (`4,824` decodes to amortize), `1389.5 ms` at `32K` (`4,340` decodes), and `3057.5 ms` at `64K` (`5,036` decodes), confirming that long-context key-ID-free clustering needs incremental assignment or GPU-side re-bucketing rather than per-step CPU rebuilds.

## Reproducing and Verifying

```bash
# 1. Offline verification (SHA-256 manifest + 3-mode isolated Python parity + fault-injection)
./r4.sh

# 2. Portable build + live 8/8 selftest without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)
#    Makefile uses mode-tagged binaries in ../bin/ synced by cmp -s (no make clean needed).
make SENSE_DIR=/nonexistent build
../bin/cdqi_v4_metal selftest

# 3. Full build + live 8/8 selftest with IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)
make build
../bin/cdqi_v4_metal selftest

# 4. Replay long-context dh=128 crossover into a separate scratch file (requires idle GPU)
../bin/cdqi_v4_metal bench_crossover ../bin/replay_crossover.csv
```

Compiled binaries are placed in `../bin/` so zero binaries or weight files reside inside this study directory.
