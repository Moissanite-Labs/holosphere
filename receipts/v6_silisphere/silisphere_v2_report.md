# SiliSphere-2.0 (`HoloSphere-V6 15M`) Verification Report

- **HF Release:** [`ahrazzle/SiliSphere-2.0`](https://huggingface.co/ahrazzle/SiliSphere-2.0) (Apache-2.0)
- **Decision:** `KILL_FALSIFIED` (`overall_pass=false` — partial-gate research checkpoint; `4/5` gate groups pass)
- **Spec SHA-256:** `46818e4516f12668bf44a0081b06b140a0b813785c145f87e70f8c9a4bdffc37`
- **Telemetry Scope:** Uncontrolled laptop NVML telemetry is stored strictly in machine-readable JSON receipts tagged `UNCONTROLLED_LAPTOP_NOT_CLAIMED` and is not claimed as a controlled efficiency result.

## 1. Gate Outcomes

| Gate Group | Result |
|---|---|
| `gate_1_quality_ortho_and_v3_v6_cosine` | `true` |
| `gate_2_parity_secded_iris_and_sass` | `true` |
| `gate_3_woodbury_and_b16_imma_speedup` | `true` |
| `gate_4_throughput_vram_and_100hz_nvml` | `false` |
| `gate_5_hygiene_r5_staging_and_dryrun` | `true` |

## 2. Quality & From-Scratch Training (`1,200` steps, `39.32M` tokens)

- **Held-out `eval.bin` (`T=8192`, `tail=1024`):** `NLL=1.756756`, **`BPB=2.534463`** (V5 `2.735044`, V4 `2.741195`), **`PPL=5.7936`**, paired bootstrap `p=0.000000`.
- **Quantization (`Had.16.3 * D * H_16`):** `SQNR=17.58 dB`, `syndrome_errors=0` across `54` `A_16` layers (`936,960` blocks).
- **Peak Training VRAM:** `4.080 GiB` (`B=4, T=8192` GC — missed `<= 3.50 GiB` initial target); **Train Speed:** `19,945.6 tok/s` (`1,971.4 s`).

## 3. Bare-Metal `sm_86` Kernel Fixes, Parity & Safety

- **SASS Audit (`bench` / `.o` / `.so` + `train_ext`):** `17/17` inference kernels `max_reg=40` (`<= 40`), `4/4` `train_ext` kernels `max_reg=128` (`<= 128`), `stack=0 B`, `local=0 B`, `spill=0 B`, `LDL/STL=0`.
- **Closing V5 Kernel Failures:** `woodbury_overhead_pct=2.4569%` (`<= 2.50%`, vs V5 `3.245%`), **`b16_speedup_vs_b1=7.6824x`** (`>= 4.50x`, vs V5 `3.92x`), `dynamic_alloc_1k_bytes=0 B`.
- **Throughput & Inference VRAM:** `B=1 wb=1` `2,634.02 tok/s` (missed `>= 3,500.0 tok/s` initial target); `B=16 wb=1` `20,235.54 tok/s` (passed `>= 16,500 tok/s`); inference static arena `28.98 MiB` (`<= 512 MiB`).
- **Parity & Safety:** `B=1 K=1 max_err=2.98e-04` (`32/32`), `B=1 K=2 (loopcd_w=0.0/0.15) max_err=4.21e-04/4.54e-04`, `B=16 K=1 max_err=3.80e-04` (`256/256`), SECDED `3/3` B1 SEC, `4/4` B16 SEC, `1/1` ECC, `3/3` DED + `1/1` odd-MBE (`syn7>71`) rollback, IRIS `1/1`, BOS/OOB `1/1`.

## 4. Value/Key Cosine & Spectral-Rank Telemetry (`eval.bin`, `SeqLen=512`, `Seed=235026`)

Measured read-only (`0` gradient, `0` loss term) across 6 layers x 16 heads (`4` chunks of `512` bytes):

| Model | Mean Value Pairwise Cos | Value Common-Mode Ratio | Mean Key Pairwise Cos | Key Common-Mode Ratio | Readout Norm Fraction | Passive `S_epi_cov` | Passive `r_eff` |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 (`holosphere-v3-unified-sm86-15m`) | `0.0044` | `0.0063` | `0.0072` | `0.0072` | `0.1025` | `3.0290` | `21.52` |
| V6 (`SiliSphere-2.0`) | `0.0134` | `0.0154` | `0.0191` | `0.0191` | `0.1595` | `3.0180` | `20.88` |
