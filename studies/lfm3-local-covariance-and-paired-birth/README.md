# Frozen-LFM3 local covariance and paired zero-shock birth study

This study reports two experiments on a frozen 1.7B language model and a compact training harness. Part 1 compares local covariance receiver fits against a frozen scale-only checkpoint on three text sources. Part 2 tests whether paired branch initialization gives zero birth shock and better held-out loss than unpaired or learning-rate-control alternatives.

Both parts are PARTIAL: the primary fidelity and zero-shock claims hold, but the broader promotion gates fail.

All verification runs on CPU with `CUDA_VISIBLE_DEVICES=""` using only the Python standard library. No model weights are included in this directory.

## Part 1: Frozen local covariance receiver comparison

A scale-only checkpoint (M2) was fit before this study by constrained two-pass Jacobi updates on stored group scales. It changes 153 FP16 scale tensors and nothing else, with zero additional weight bytes and zero additional inference FLOPs. This study compares M2 against several post-hoc receiver arms that operate immediately before the tied output head.

### Pooled results across three sources

Each source contributes 512 test targets. Forward KL is measured in nats per target against the teacher model as oracle. Power is board-level NVML with trapezoidal integration.

| Arm | KL | NLL | PPL | W | J/tok | tok/J | Wh |
|---|---|---|---|---|---|---|---|
| raw (baseline) | 0.173483634 | 4.1176717 | 61.416 | 77.400 | 0.4658 | 2.147 | 0.1988 |
| EMA control | 0.172949818 | 4.1050778 | 60.647 | 74.914 | 0.4687 | 2.134 | 0.2000 |
| blind pair | 0.175330070 | 4.0318384 | 56.364 | 78.040 | 0.5358 | 1.866 | 0.2286 |
| U7 observer | 0.175665977 | 4.0942377 | 59.994 | 77.458 | 0.5179 | 1.931 | 0.2210 |
| M2 covariance | 0.146780126 | 4.0581212 | 57.865 | 77.287 | 0.6118 | 1.635 | 0.2610 |
| observer+M2 | 0.151147267 | 4.0376635 | 56.694 | 75.536 | 0.6428 | 1.556 | 0.2743 |
| reflected null | 0.272962106 | 4.2183321 | 67.920 | 77.481 | 0.6492 | 1.541 | 0.2770 |
| shuffled null | 0.195186263 | 4.1318443 | 62.293 | 74.312 | 0.6123 | 1.633 | 0.2612 |
| reversed null | 0.175090843 | 4.1027858 | 60.509 | 73.431 | 0.6138 | 1.629 | 0.2619 |

### Key findings

M2 reduces pooled forward KL by 15.39% (from 0.173483634 to 0.146780126 nats/target), winning 23 of 24 windows against the raw baseline. The reflected null (2A - M2) wins 0 of 24 windows against raw. On supplementary WikiText prefill windows, M2 gives +27.49 pp and +27.81 pp against the best of raw, EMA and blind pair.

The contractive quaternion observer (U7) passed its numerical check (max FP64 discrepancy 2.84e-14, below the 1e-12 gate) but lost to both blind pair and M2 on aggregate KL. The observer+M2 combination also lost to M2 alone on all three KL means. Blind pair had the lowest aggregate NLL (PPL 56.36), followed by observer+M2 (56.69) and M2 (57.87). Rankings depend on the objective.

### Honest limitations

Merging studies on the shared model-side tokenizer reduces the lineage count from 3 to 1. The three sources are prospectively frozen source-specific studies under a common protocol, model and operator. They are not three independent laboratories or independently trained models. This limits the promotion claim.

All 30 separate-process comparisons across three studies and ten arms had zero differing BF16 words and max absolute error 0 over 1,966,080,000 logits. Shuffling relative gains beat raw in only 1 of 24 windows. Reversing reliability beat the causal observer in 16 of 24, weakening the case for the chosen reliability model.

## Part 2: Paired zero-shock capacity birth

A compact harness pretrains a 64-hidden-unit GRU for 96 steps per source and seed, freezes it and caches features. Each arm receives the same 128 minibatches of 64 byte targets and 64 graph queries. The paired arm computes F + (B+ - B-) in FP64. Controls include unpaired, global cosine, reset cosine, df_eff, shuffled twin, static frozen and dead zero-output branches.

### Held-out results (pooled over 9 runs)

| Arm | Joint loss | Graph correct/9216 | W | J/target | targets/J | Wh |
|---|---|---|---|---|---|---|
| static | 1.4062081 | 8069 | 32.741 | 0.0000088 | 114306 | 0.00036 |
| unpaired | 1.3267606 | 8612 | 32.944 | 0.0000936 | 10684 | 0.00383 |
| global cosine | 1.3890714 | 8170 | 32.986 | 0.0001342 | 7453 | 0.00550 |
| reset cosine | 1.3248602 | 8626 | 32.958 | 0.0001351 | 7404 | 0.00553 |
| df_eff | 1.3694461 | 8304 | 33.046 | 0.0001317 | 7595 | 0.00539 |
| paired | 1.3005937 | 8839 | 33.238 | 0.0001359 | 7359 | 0.00557 |
| shuffled | 1.3026244 | 8828 | 33.192 | 0.0001365 | 7327 | 0.00559 |
| dead | 1.4062081 | 8069 | 33.247 | 0.0001620 | 6174 | 0.00663 |

### Key findings

Zero birth shock in 9 of 9 paired initializations. First-batch loss and held-out logits preserved exactly. Every branch gradient was nonzero with exact opposite signs. First-step descent bounds passed in all cases (largest deviation from linear term 2.26e-10, within the curvature bound).

Paired joint held-out loss 1.3005937 beats reset cosine (1.3248602), unpaired (1.3267606), df_eff (1.3694461) and global cosine (1.3890714). Paired beat reset on loss in 9 of 9 runs.

### Honest limitations

Graph accuracy was 8839/9216 (95.91%), falling short of the exact promotion gate (1024/1024 per seed). No seed met the exact graph gate, so promotion fails for all three sources even though the zero-shock identity passes. Only 5 of 9 comparisons were within the 5% wall-time band. The shuffled twin was close at 1.3026244 and won one seed on loss.

The graph branch receives the full transitive closure computed independently by Boolean Floyd-Warshall and checked against BFS. This measures how a learned readout uses an exact graph lane. It cannot establish learned graph reasoning.

## Verdicts

| Part | Verdict | Summary |
|---|---|---|
| 1. Frozen local covariance | PARTIAL | M2 wins on KL in all three sources. U7 superiority claim falsified. Tokenizer merging reduces lineages to 1. |
| 2. Paired zero-shock birth | PARTIAL | Zero shock and descent claims pass. Promotion claim falsified by imperfect graph accuracy. |

## Files

| File | Purpose |
|---|---|
| `verify_covariance_and_birth.py` | Stdlib-only exact verifier |
| `PREREGISTRATION.json` | Frozen registration (public redacted) |
| `LINEAGE_RECEIPT.json` | Upstream lineage gate replay |
| `plans/` | Source manifests and evaluation plans |
| `receipts/` | Sealed warm/cold/birth JSON receipts and run logs |
| `R4.txt` | Three-mode parity record |
| `SHA256SUMS` | Integrity manifest |

## Reproduce

```bash
cd studies/lfm3-local-covariance-and-paired-birth
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_covariance_and_birth.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B verify_covariance_and_birth.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error verify_covariance_and_birth.py
```

All three modes return 0 with empty stderr and byte-identical stdout. See `R4.txt`.

## Hardware and measurement context

Receipts were collected on an NVIDIA GeForce RTX 3080 Laptop GPU with PyTorch 2.15.0+cu132 and Triton 3.9.0. Power was read directly from NVML at nominal 100 Hz with trapezoidal integration and synchronized endpoints.

No idle subtraction or control of thermals, clock policy or competing CPU load was attempted. Short head-only trials can span few independent power readings. Interpret energy numbers as receipts, not as controlled measurements.

## Cross-reference

The companion kernel fix for the fused LUT4 decode path is in PR #91 on the Moissanite-Labs/kernels repository.
