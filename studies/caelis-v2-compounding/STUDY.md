# Caelis-v2: Ancestry-First Geometric Compounding over Zero-Cholesky Faddeev–LeVerrier Resolvents, Chiral $SO(4)$ Invariants, and Schmitt–Cayley Hysteresis

Replacing a working geometric checkpoint from scratch throws away hard-won invariances and invites silent regressions across earlier regimes, whereas compounding new algebraic operators directly onto the frozen published weights lets every gain be measured against the exact prior flagship on identical held-out splits. This study builds [`ahrazzle/caelis-v2`](https://huggingface.co/ahrazzle/caelis-v2) directly on top of the downloaded [`ahrazzle/caelis-v1`](https://huggingface.co/ahrazzle/caelis-v1) checkpoint (`commit 88efa4facc68c3401d5384920265330a03f58f19`, `174,999` parameters, `109` state-dict keys, `model.safetensors` SHA-256 `21c18a41948060ecd0e7fe5614118c9e7aaf28ec3a1f0c3f3fa97da1cb908169`). All `109` parent tensors remain frozen at `0.000000` maximum weight drift while `66,892` newly initialised zero-gated parameters (`241,891` total parameters, `148` keys, `1,042,668` bytes, `model.safetensors` SHA-256 `486c2ef6aa620b5d5a03dba9c717752b7955257c6d6fc350a90d0efb777c6ac8`, Hub commit `05d61f8d4857f91048f1187c0d4fca14e84ad870`) add three algebraic capabilities: a Zero-Cholesky Faddeev–LeVerrier $O(N d^2)$ resolvent head, an $SO(4)$-invariant chiral Krylov–Jacobian lift with parity-even gating, and an $SU(2)$ rational Cayley transport paired with a dual-threshold Schmitt–Cayley hysteresis guard.

Every gate in `prereg_caelis_v2.json` passed (`6/6`, verdict `GO`). On the three inherited out-of-distribution tasks (`E1`, `E2`, `E3`), `caelis-v2` reproduces the downloaded `caelis-v1` flagship across all three seeds (`101`, `202`, `303`) with zero variance (`0.9750`, `1.0000`, `0.9969`; mean `0.990625`, `0.00 pp` regression). On the new 2-body-blind and spectral-blind chiral 24-cell stress benchmark (`E5`, `n = 640` OOD under Haar $SO(4) \times \mathbb{R}_{>0} \times S_8$), both the Euclidean transformer (`0.2526 ± 0.0273`) and the 2-body Gram/spectral baseline (`0.2531 ± 0.0044`) collapse to 4-class chance (`0.25`), the $O(4)$-invariant parent `caelis-v1` plateaus at `0.4823 ± 0.0078` even after fine-tuning because it cannot see orientation, and `caelis-v2` reaches `1.0000 ± 0.0000` (`640/640`, exact binomial upper tail $p = 0.25^{640} \approx 1.48 \times 10^{-386}$, underflowing IEEE-754 `float64` to `0.0`). On `200` degenerate and near-singular point clouds where raw Cholesky factorisation fails `98%–100%` of the time, the Faddeev–LeVerrier resolvent records `0.0%` failures with maximum algebraic residual `2.78e-15`; at `N = 512` on an `NVIDIA L4`, the relational path runs `4.42x` faster in `3.62x` less peak VRAM than `caelis-v1`, while the linear $O(N d^2)$ resolvent path runs `56.02x` faster in `119.46x` less peak VRAM.

---

## 1. Algebraic Operators Compounded onto `caelis-v1`

Three concrete limitations in `caelis-v1` motivate the `v2` extension, each rooted in an exact linear-algebraic or symmetry bottleneck rather than parameter count.

### 1.1 Zero-Cholesky Faddeev–LeVerrier $O(N d^2)$ Resolvent

Forming an explicit $N \times N$ Gram matrix or $(B, L, L, L)$ triple tensor scales as $O(N^3)$ in time and memory, and factorising covariance or Gram systems via Cholesky breaks whenever a point cloud collapses onto a lower-dimensional subspace or contains duplicate points. For any normalised cloud $\{u_j\}_{j=1}^N \subset S^{d-1}$ with weighted second-moment matrix $S = \sum_{j=1}^N w_j u_j u_j^\top \in \mathbb{R}^{d \times d}$ ($w_j \ge 0$, $\sum_j w_j = 1$) and ridge parameter $\lambda > 0$, the Cauchy–Binet identity reduces weighted $p$-volume sums to elementary symmetric polynomials of $S$,

$$\frac{1}{p!}\sum_{i_1,\dots,i_p} w_{i_1}\cdots w_{i_p}\,\det G(u_{i_1},\dots,u_{i_p}) = e_p(S) = [\lambda^p]\det(I_d + \lambda S),$$

and the adjugate recursion of Faddeev–LeVerrier computes the exact unnormalised resolvent without matrix inversion, eigendecomposition, or Cholesky factorisation:

$$\det(I_d + \lambda S)\,u^\top(I_d + \lambda S)^{-1} u = \sum_{m=0}^{d-1} \lambda^m\, u^\top B_m(S)\, u,$$

with $B_0 = I_d$, $e_k = \frac{1}{k}\operatorname{tr}(S B_{k-1})$, and $B_k = e_k I_d - S B_{k-1}$ for $k = 1,\dots,d-1$. Because $S$ is positive semidefinite and $\lambda > 0$, $\det(I_d + \lambda S) = \sum_{k=0}^d \lambda^k e_k(S) \ge 1$ holds unconditionally even when $\operatorname{rank}(S) = 1$, eliminating singularities while dropping per-cloud cost from $O(N^3)$ to $O(N d^2)$ (and $O(N)$ per point once $B_m(S)$ is formed).

### 1.2 Exact $SO(4)$ Chiral Krylov–Jacobian Lift and the Parity-Even Gate Discovery

An $O(4)$-invariant architecture cannot distinguish a 4-dimensional point configuration from its mirror reflection ($Q \in O(4)$ with $\det Q = -1$). To preserve exact $SO(4) \times \mathbb{R}_{>0} \times S_N$ invariance while resolving chirality, `CaelisV2Model` constructs an equivariant $4 \times 4$ moment matrix $M(X) = \frac{1}{N}\hat{U}^\top F(X)$ from normalised vectors $\hat{U}$ and equivariant nonlinear polynomial fields $F(X)$ built from powers of the Gram matrix, whose determinant transforms strictly as a pseudoscalar:

$$\det M(X Q^\top) = \det(Q)\,\det M(X) \qquad \forall\, Q \in O(4).$$

Integrating signed pseudoscalar channels onto a frozen $O(4)$-trained parent surfaced an unexpected symmetry interaction that had to be diagnosed at the operator level rather than papered over with tuning. In an earlier pre-release run, `caelis-v2` missed exactly one `E2` OOD sample (`319/320`, `0.9969`) across every seed. Tracing the logits revealed three coupled causes:

1. the learned extension gate `v2_gate` ingested the signed pseudoscalar node channels (`10, 11`), breaking exact $O(4)$ parity of the scalar gate itself;
2. `caelis-v1`'s frozen `in_node_proj` interpreted signed channels `10..11` as non-negative eigenvalues, creating a `5.0234` logit parity gap at step 0; and
3. `E2` training batches lacked exact $O(4)$ reflection symmetrisation.

Restricting `v2_gate` strictly to parity-even channels (`node_features[..., :10]` plus `edge_features`), adding a zero-initialised `alpha_chiral_mask` that smoothly attenuates `ch10..11` into `in_node_proj` as `v2_gate` opens, and applying exact $O(4)$ reflection symmetrisation exclusively on `E2` training minibatches eliminated the parity leak cleanly (`v2_gate` reflection delta `0.000000` in exact unit verification) and restored `1.0000 ± 0.0000` (`320/320`) on `E2` across all three seeds while keeping `E5` at `1.0000 ± 0.0000` (`640/640`).

### 1.3 $SU(2)$ Rational Cayley Transport and Schmitt–Cayley Hysteresis Guard

For sequential orientation updates on $S^3 \cong SU(2)$, the rational Cayley map $q(\omega) = \frac{1 + \frac{1}{2}\omega}{1 - \frac{1}{2}\omega}$ avoids trigonometric transcendental drift and preserves exact unit norm $\|q\|_2 = 1$ over $\mathbb{Q}$. When noisy boundary trajectories oscillate near a switching threshold, raw sign decisions chatter; wrapping the signed chiral state in a dual-threshold Schmitt–Cayley guard (`theta_low = 0.30`, `theta_high = 0.80`, step stiffness `h = 5.0`) enforces a provable Lipschitz dwell bound (exact minimum dwell `3` steps on unit-bounded increments) before a transition can reverse.

---

## 2. The `E5` 24-Cell $S^3(\mathbb{Q})$ 2-Body-Blind & Spectral-Blind Chiral Benchmark

Two-body cosine similarity and full covariance spectra are strong enough to solve many geometric classification tasks, which makes it easy to overstate the need for higher-order operators unless the benchmark provably blinds them. `E5` uses an exact rational 8-point pair drawn from the 24-cell on $S^3(\mathbb{Q})$:

- **Class 0 (`A+`):** indices `(0, 1, 2, 4, 8, 11, 14, 16)`
- **Class 1 (`A-`):** mirror reflection of `A+` (`det = -1`)
- **Class 2 (`B+`):** indices `(0, 1, 2, 4, 8, 9, 14, 18)`
- **Class 3 (`B-`):** mirror reflection of `B+` (`det = -1`)

Verified over exact `fractions.Fraction` arithmetic in `exact_q_oracle.py`, all four canonical classes share the exact same per-node multiset of pairwise inner products and the exact same covariance spectrum ($\operatorname{tr} G^2 = 39/2$, $\operatorname{tr} G^3 = 53$). Consequently, no permutation-invariant function of pairwise angles or covariance eigenvalues can exceed `0.25` chance on `E5`. Separating Axis 1 (`A` vs `B`) requires 3-body cubic order, where $T_{ppp}(A) = 49/2$ versus $T_{ppp}(B) = 101/4$ (exact gap `3/4`; positive/negative signed equilateral triangle counts `(2, 0)` vs `(3, 1)`). Separating Axis 2 (`+` vs `-`) requires orientation sensitivity under $SO(4)$ rather than $O(4)$, as every $O(4)$-invariant model is mathematically bounded by `0.50` on the 4-class task even if it solves Axis 1 perfectly. Out-of-distribution evaluation (`n = 640`, `sigma_ood = 0.015`) applies independent Haar $SO(4)$ rotations, extreme radial rescaling in $[10^{-3}, 10^{-1}] \cup [10, 10^3]$, and random $S_8$ permutations.

---

## 3. Experimental Results (`NVIDIA L4`, 3 Seeds: `101`, `202`, `303`)

The flagship checkpoint (`seed = 101`) was selected strictly on in-distribution validation (`val_id_mean + 0.25 * val_id_min = 1.2500`, zero OOD peeking); in fact all three seeds attained identical OOD accuracy across all four tasks (`std = 0.0000`).

### 3.1 Head-to-Head: Downloaded `ahrazzle/caelis-v1` vs Compounded `ahrazzle/caelis-v2`

| Task | `n` (OOD) | Downloaded `caelis-v1` | `caelis-v2` (3-Seed Mean ± Std) | `caelis-v2` Flagship (`seed 101`) | Delta vs `v1` | `v2` Flagship Orbit TV Mean | `v2` Pred Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` (Radix / Symbol Perm) | 320 | `0.9750` (`312/320`) | `0.9750 ± 0.0000` | `0.9750` (`312/320`) | `+0.00 pp` | `1.03e-8` | `0.0` |
| `E2` ($O(4)$ + Scale + Radial Warp) | 320 | `1.0000` (`320/320`) | `1.0000 ± 0.0000` | `1.0000` (`320/320`) | `+0.00 pp` | `6.65e-5` | `0.0` |
| `E3` ($S_6$ + Monotone Signed Balance) | 320 | `0.9969` (`319/320`) | `0.9969 ± 0.0000` | `0.9969` (`319/320`) | `+0.00 pp` | `4.26e-9` | `0.0` |
| **`E1–E3` Inherited Mean** | **960** | **`0.990625`** | **`0.990625 ± 0.0000`** | **`0.990625`** | **`+0.00 pp`** | — | **`0.0`** |
| **`E5` (24-Cell $S^3$ Chiral / 3-Body)** | **640** | **`0.2500`** (`160/640`, zero-shot) | **`1.0000 ± 0.0000`** | **`1.0000`** (`640/640`) | **`+75.00 pp`** | `1.30e-2` | **`0.0`** |
| **All-4 Mean** | **1,600** | **`0.805469`** | **`0.992969 ± 0.0000`** | **`0.992969`** | **`+18.75 pp`** | — | **`0.0`** |

On `E5`, the exact binomial upper-tail $p$-value of `640/640` against `0.25` chance is $0.25^{640} \approx 1.48 \times 10^{-386}$ (`0.0` in IEEE-754 `float64`), with Axis 1 (3-body `A` vs `B`) at `1.0000` ($p = 2.19 \times 10^{-193}$) and Axis 2 (chiral `+` vs `-`) at `1.0000` ($p = 2.19 \times 10^{-193}$).

### 3.2 `E5` 6-Arm 3-Seed Ablation (`n = 640` OOD)

| Arm | 4-Class OOD (Mean ± Std) | Axis 1 (3-Body) | Axis 2 (Chiral) | Structural Diagnosis |
| --- | ---: | ---: | ---: | --- |
| `EuclideanTransformerBaseline` | `0.2526 ± 0.0273` | `0.5312` | `0.4802` | Fails Haar $SO(4) \times \mathbb{R}_{>0}$ gauge shift |
| `TwoBodyGramBaseline` | `0.2531 ± 0.0044` | `0.4990` | `0.5000` | Provably blinded by matched 2-body / spectral witness |
| `ahrazzle/caelis-v1` (Fine-Tuned on `E5`) | `0.4823 ± 0.0078` | `1.0000` | `0.4823` | Solves 3-body Axis 1; hits $O(4)$ ceiling on chirality |
| `Caelis-v2` (`chiral_scale = 0.0` ablation) | `0.5005 ± 0.0128` | `0.9995` | `0.5010` | Disabling signed 4-volume collapses Axis 2 to chance |
| `Caelis-v2` (Shuffled-Label Train Null) | `0.2979 ± 0.0656` | `0.5568` | `0.5698` | No shortcut memorisation under destroyed labels |
| **`Caelis-v2` (Ancestry-Compounded)** | **`1.0000 ± 0.0000`** | **`1.0000`** | **`1.0000`** | **Separates both 3-body and chiral axes cleanly** |

### 3.3 `E4` Quotient-Safe Matched Nulls & Pure Haar $SO(d)$ Invariance

Because single-seed label shuffles suffer $\Theta(1/K^2)$ variance, `E4` averages over all `24` exact permutations in $S_4$ alongside `16` independent feature-scrambled OOD seeds:

| Task | 24-Perm $S_4$ OOD Null Mean | 16-Seed Feature-Scrambled OOD Null (Mean ± Std) |
| --- | ---: | ---: |
| `E1` | `0.250000` | `0.2537 ± 0.0254` |
| `E2` | `0.250000` | `0.2434 ± 0.0268` |
| `E3` | `0.250000` | `0.2467 ± 0.0249` |
| `E5` | `0.250000` | `0.2516 ± 0.0129` |

Under `32` independent Haar $SO(d)$ rotations (`seq_len = 12`), flagship `caelis-v2` maintains machine-level gauge invariance:
- **$SO(4)$:** max logit diff `1.43e-6`, embedding diff `1.02e-7`, total-variation diff `3.38e-8`;
- **$SO(8)$:** max logit diff `9.54e-7`, embedding diff `8.20e-8`, total-variation diff `1.90e-9`.

### 3.4 Zero-Cholesky Near-Singular Stability (`200` Clouds = `50 × 4` Regimes)

| Regime (`50` clouds each) | Raw Cholesky Failure Rate | Faddeev–LeVerrier Failure Rate | Max FL Algebraic Residual | `CaelisV2Model` Finite Outputs |
| --- | ---: | ---: | ---: | ---: |
| `rank1` | `100.0%` | `0.0%` | `0.0` | `100%` |
| `rank2` | `100.0%` | `0.0%` | `4.44e-16` | `100%` |
| `duplicate_pair` | `100.0%` | `0.0%` | `2.00e-15` | `100%` |
| `near_singular_1e-10` | `98.0%` | `0.0%` | `2.78e-15` | `100%` |

### 3.5 Large-$N$ Latency & Peak VRAM Scaling (`NVIDIA L4`)

| Sequence Length `N` | `caelis-v1` Latency / Peak VRAM | `caelis-v2` Relational (`v2_rel`) | `v2_rel` Speedup / VRAM Ratio | `caelis-v2` Linear Resolvent (`v2_lin`) | `v2_lin` Speedup / VRAM Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | `9.29 ms` / `24.52 MB` | `14.85 ms` / `24.54 MB` | `0.63x` / `1.00x` | `6.26 ms` / `23.57 MB` | `1.48x` / `1.04x` |
| `64` | `10.02 ms` / `41.73 MB` | `15.71 ms` / `39.50 MB` | `0.64x` / `1.06x` | `6.34 ms` / `23.79 MB` | `1.58x` / `1.75x` |
| `128` | `13.00 ms` / `112.31 MB` | `15.27 ms` / `91.26 MB` | `0.85x` / `1.23x` | `6.34 ms` / `24.33 MB` | `2.05x` / `4.62x` |
| `256` | `54.83 ms` / `568.97 MB` | `18.32 ms` / `294.12 MB` | `2.99x` / `1.93x` | `6.33 ms` / `26.26 MB` | `8.67x` / `21.67x` |
| **`512`** | **`352.42 ms` / `3,999.93 MB`** | **`79.67 ms` / `1,104.23 MB`** | **`4.42x` / `3.62x`** | **`6.29 ms` / `33.48 MB`** | **`56.02x` / `119.46x`** |

At short lengths (`N <= 128`), the relational `v2` path carries a modest constant overhead (`~5 ms`) from computing the Zero-Cholesky resolvent and chiral lift alongside the inherited `v1` backbone; by `N = 256` and `N = 512`, removing the $O(N^3)$ tensor path dominates both latency and VRAM, while the pure $O(N d^2)$ linear resolvent path stays flat near `6.3 ms` across the entire `32x` sequence-length sweep.

### 3.6 Schmitt–Cayley Hysteresis & Exact-$\mathbb{Q}$ / Mutation Verification

- **Deterministic boundary chatter (`theta_low = 0.30`, `theta_high = 0.80`, `h = 5.0`):** `16 -> 1` flip, exact Lipschitz dwell `3`, quaternion unit-norm error `2.66e-15` (`0` exact error over $\mathbb{Q}$).
- **100-seed noisy trajectory benchmark:** `13.35 -> 2.23` flips (`5.99x` chatter reduction).
- **Exact-$\mathbb{Q}$ rational oracle (`exact_q_oracle.py`):** 4 independent families pass (`12` exact Faddeev–LeVerrier checks including 2 singular clouds, exact Schmitt–Cayley dwell/unit-norm check, exact 24-cell `E5` 2-body/spectral blindness + 3-body gap `3/4` + $SO(4,\mathbb{Q})$ invariance, and discrete Weyl $U^2$ flatness over primes `7, 13`).
- **Mutation suite & 3-mode parity (`test_caelis_v2_r4.py`):** `36/36` targeted mathematical and architectural mutants killed (`100%`), `0` bare `assert` statements across all `.py` files, identical execution under `-I -B`, `-I -O -B`, and `-I -B -W error`, and cold-reload parity from the live Hugging Face snapshot (`AutoModel.from_pretrained(..., trust_remote_code=True)` vs `CaelisV2Model.from_pretrained`) of `logits = 0.000000`, `emb = 0.000000`, `resolvent = 0.000000`.

---

## 4. Provisional Cloud Hardware NVML Telemetry (`NVIDIA L4`)

> **Disclaimer (verbatim from `nvml_telemetry.json`):** *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

All measurements below were logged on shared cloud hardware (`NVIDIA L4`, `~50 Hz` NVML polling, `160–161` samples per window, `throttle_mask = 4`, GPU temperature `61.2–63.0 °C`) and are reported strictly as **provisional cloud NVML telemetry (`PROVISIONAL_CLOUD_GPU_NVML`)**, not as certified controlled-environment energy benchmarks.

| Workload | Avg Power (`W`) | Poll Rate (`Hz`) | Energy / Sample (`J`) | Energy / Token (`J`) | Tokens / Joule | Run Energy (`Wh`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `caelis_v1_e1_L16` | `72.51` | `49.91` | `0.003823` | `0.000239` | `4,184.77` | `0.064573` |
| `caelis_v2_e1_L16` | `72.02` | `49.94` | `0.004507` | `0.000282` | `3,550.03` | `0.064100` |
| `caelis_v2_e5_L8` | `71.25` | `49.79` | `0.001497` | `0.000187` | `5,344.16` | `0.063604` |
| `caelis_v1_largeN_128` | `69.24` | `49.91` | `0.730139` | `0.005704` | `175.31` | `0.061656` |
| `caelis_v2_rel_largeN_128` | `71.73` | `49.83` | `0.314886` | `0.002460` | `406.50` | `0.064377` |
| `caelis_v2_lin_largeN_128` | `46.22` | `49.95` | `0.018617` | `0.000145` | `6,875.54` | `0.041122` |

---

## 5. Scope Limits & Open Questions

1. **Synthetic geometric benchmarks rather than downstream language tasks:** `E1–E5` isolate algebraic and symmetry invariants under extreme gauge shifts; transferring this Zero-Cholesky resolvent and chiral gating into general representation models remains an open experimental step rather than a demonstrated capability here.
2. **Exact chiral determinant lift dimension:** The closed-form $4 \times 4$ determinant lift targets $SO(4)$ point clouds (matching `E2` and `E5`), whereas higher-dimensional inputs ($d = 8$ and beyond) use the general $SO(d)$ Krylov–Jacobian resolvent path, whose parity-breaking behaviour on non-4D chiral witnesses has not yet been tested at scale.
3. **Small-$N$ relational overhead:** Because the `109` frozen parent weights are preserved verbatim and evaluated alongside the `v2` operator branch, `v2_rel` is slower than `v1` for $N \le 128$ (`14.85 ms` vs `9.29 ms` at `N = 16`) unless the linear $O(N d^2)$ path (`v2_lin`) is selected directly.

---

## 6. Reproducibility & Verification Commands

No weight files are stored in this repository (`model.safetensors` is published exclusively on Hugging Face at [`ahrazzle/caelis-v2`](https://huggingface.co/ahrazzle/caelis-v2)). Every script, preregistration file, and receipt in this directory is sealed by `SHA256SUMS` and verified in CI across Python `3.11`, `3.12`, and `3.13`:

```bash
cd studies/caelis-v2-compounding
sha256sum -c SHA256SUMS

# 3-mode isolated CPU verification (exact-Q oracles + 36/36 mutation suite + PyTorch checks)
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  CUDA_VISIBLE_DEVICES="" python3 $flags exact_q_oracle.py
  CUDA_VISIBLE_DEVICES="" python3 $flags test_caelis_v2_r4.py
done
```

To reproduce the full GPU training and evaluation run from the pinned parent checkpoint (`ahrazzle/caelis-v1`, verified fail-closed against `model.safetensors` SHA-256 `21c18a41948060ecd0e7fe5614118c9e7aaf28ec3a1f0c3f3fa97da1cb908169`), execute `python3 -I -B run_hf_job_caelis_v2.py` on a single `NVIDIA L4` (`577.1 s` compute wall time / `593 s` billed in the final verification run).
