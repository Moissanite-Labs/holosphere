# Track S131 (`EXP-Q29d` / `PREREG-W13`) — Rational Cayley Spherical Residual Steering, `W13-OBS-4b` Collateral Orthogonal Shrinkage, and `RampPublic` Architecture Metadata Audit

- **Protocol / Preregistration:** `PREREG-W13` (`EXP-Q29d` / `H21d`), locked SHA-256: `a3db34dbfd54fb4b081483b614f1a409434a35d009e84c09f7daa8d3deefa3cd`
- **Execution Mode:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`); zero GPU usage, zero uncontrolled laptop energy claims.
- **Pure-$\mathbb{Q}$ Oracle Verdict:** **`CERTIFIED (ALL PASS)`** (`verify_s131_cayley_steering.py`, `0` AST float literals, `0` bare `assert`s, `44/44 = 100.0%` `aletheia mutate` default & `--guards require_ok`, `11/11 = 100.0%` AST `BoolOp`, `certificate_sha256 = 239fd1b87474d2a5fe90b1ce63b367acaa6e89d853a53a90b71e80aaf5867a6c`, `payload_sha256 = faad3ef07366d3e226e07253ca669d07c6bb809e4cc9be62cdebad7ff3bc2c15`).
- **Controlled 3-Seed CPU Primary Preregistered Gate (`EXP-Q29d`, `>= 80%` matched flip on Pre-Norm backbone):** **`FALSIFIED`** (literal Law-4 grading; `result_sha256 = ec7f19ae95379e4ffc4611cf532cb0d55cd6f39f2700a6f94639aa06a64f656f`, bit-identical across `2×` CPU replays; `28/28 = 100.0%` `aletheia mutate` default & `--guards require_ok`).
- **Secondary `W13-OBS-4b` Strong-Steering Diagnostic (`alpha = 5.0`, `99.7%–100.0%` flip):** **`89.48×` lower collateral BPB drift** (`0.024111` vs `2.157406 BPB`, `100.0%` vs `95.08%` / `92.77%` / `2.35%` orthogonal accuracy, `t = +131.37`, `p_Holm = 0.0`) for **2D-Plane Rational Cayley Rotation (`span{mu_0, mu_1}`)** over Naive Additive, `splash#864` Projective Renorm, and State-Dependent Cayley Tangent.

---

## 1. `OWN_TERMS_FIRST` Steelman of Prior Art (`incoai/splash#864`, `#851`, & `RampPublic`)

Before testing our rational Cayley reformulation, we state the strongest version of the upstream mechanisms on their own terms:

1. **`incoai/splash#864` (`GLP steering: projective control vectors at the post-layer residual stream`, `Apache-2.0`):**
   - Standard contrastive activation addition (CAA), $h' = h + \alpha v$, violates spherical shell invariance (`H3b`, $\|h'\|_2 \neq \|h\|_2$), injecting radial scale distortion into downstream residual pathways.
   - Projective residual control steering restricts perturbations to the tangent plane $v_\perp = v - \frac{\langle v, h\rangle}{\|h\|_2^2} h$ (or post-renormalizes $(h + \alpha v) / \|h + \alpha v\|_2$), preserving exact residual shell radius $\|h'\|_2 = \|h\|_2$ across intervention layers.
2. **`incoai/splash#851` (`Add opt-in LoopCD for Inkling-2-Mini`) & `#850` (`Inkling2LoopSteps`):**
   - `LoopCD` contrasts recurrent depth iterates on weight-tied loop steps (`Inkling2LoopSteps`), which explains our `Track S121` finding (`W11-OBS-18` / `W13-OBS-4`): recurrent fixed-point stacks gain at full depth whereas distinct-layer stacks (`HoloSphere-V3` `L=6`) gain strongly at truncated early exits (`L=3`: `-0.3365 BPB`, `L=4`: `-0.2005 BPB`) while remaining neutral at `L=6` (`+0.0011 BPB`).
3. **Verified Read-Only Architecture Metadata Diff (`RampPublic/portal-inkling` vs `RampPublic/portal-qwen3-1.7b`):**
   - Inspecting the canonical Hugging Face `config.json` metadata directly (read-only) revealed an important architectural distinction:

| Field | `RampPublic/portal-inkling` | `RampPublic/portal-qwen3-1.7b` |
|---|---|---|
| `config.json` Size / SHA-256 | `29,281` B / `8809ba3432426b63a315ddf27698ceda0008e5c78aa7b6f7d9c0bf96ebb8948e` | `12,486` B / `d854e8ca600b97901a24c5e6e0655822dcd21a326569f54480743155921a8160` |
| Base Model / Revision | `thinkingmachines/Inkling` (`828496ee...`) | `Qwen/Qwen3-1.7B` (`70d244cc...`) |
| Layers / Hidden Size | `66` layers / `hidden_size = 6144` (`model.language_model.layers`) | `28` layers / `hidden_size = 2048` (`model.layers`) |
| `projection_targets` | `132` (`66` `q: 6144->8192`; `55` `v: 6144->2048`; `11` `v: 6144->1024`) | `56` (`28` `q: 2048->2048`; `28` `v: 2048->1024`) |
| Layer Heterogeneity | **5:1 periodic hybrid attention** (`v__out_1024` global layers at `[5,11,17,23,29,35,41,47,53,59,65]`; `55` SWA `kv=16` local layers; `256` routed top-6 + `2` shared MoE; `sconv_kernel_size=4`) | Homogeneous dense transformer (`28` identical GQA layers) |
| Shared `portallib` Hypernet | `d_core=1024, d_layer=32, d_z=256, hidden=512, rank=8, alpha=16, 14 tasks` | Identical frozen `portallib` core & `14` tasks |

   - **Law-4 Precision Note:** `RampPublic/portal-inkling` adapts `thinkingmachines/Inkling` (a `66`-layer non-looped 5:1 hybrid SWA+Global MoE model), **not** `Inkling-2-Mini`'s weight-tied `Inkling2LoopSteps` architecture targeted by `incoai/splash#850/#851`.

---

## 2. Pure-$\mathbb{Q}$ Exact Algebraic Certification (`verify_s131_cayley_steering.py`)

All three theorems are certified strictly over `int` and `fractions.Fraction` (`0` square roots, `0` trig, `0` IEEE-754 floats in AST), verified both by closed-form rational expressions and explicit $d \times d$ Gauss–Jordan linear solves over $\mathbb{Q}$:

### 2.1 Theorem `T1` — Exact $S^{d-1}$ Norm Conservation (`H3b`) & Exact $SO(d, \mathbb{Q})$ Linear Solve
For unit state $h \in S^{d-1} \cap \mathbb{Q}^d$ ($\|h\|^2 = 1$), tangent projection $v_\perp = v - \langle v, h\rangle h$, and rank-2 skew-symmetric generator $A = \alpha(v_\perp h^\top - h v_\perp^\top)$ ($A^\top + A = 0$):
- **Midpoint Cayley Convention ($\mathcal{C}_{1/2}(A) = (I - \frac{1}{2}A)^{-1}(I + \frac{1}{2}A)$):**
  $$c^2 = \frac{\alpha^2}{4}\|v_\perp\|^2, \qquad h'_{\mathrm{cayley}} = \frac{(1 - c^2) h + \alpha v_\perp}{1 + c^2}.$$
- **Full-Step Convention ($\mathcal{C}_1(A) = (I - A)^{-1}(I + A)$):** exact factor-of-2 reparameterization $\mathcal{C}_1(\frac{\alpha}{2} A_{\mathrm{unit}}) \equiv \mathcal{C}_{1/2}(\alpha A_{\mathrm{unit}})$ with $\tilde{c}^2 = \alpha^2\|v_\perp\|^2$ and numerator $(1 - \tilde{c}^2)h + 2\alpha v_\perp$.
- Across 4D (`s3_pure_tangent`, `s3_non_tangent`) and 8D (`s7_non_tangent`) rational unit spheres: explicit matrix solves certify $Q^\top Q = I_d$, $\det(Q) = 1$, $Q h = h'_{\mathrm{cayley}}$, and $\|h'_{\mathrm{cayley}}\|^2 = 1/1$ (`0/1` radial error), plus exact radial-parallel immunity ($v = 2h \implies h'_{\mathrm{cayley}} = h$, whereas $\|h + \frac{1}{2}v\|^2 = 4/1$). Naive additive steering inflates $\|h + \alpha v\|^2 = 1 + 2\alpha\langle v, h\rangle + \alpha^2\|v\|^2 > 1$ (`13/4`, `557/147`, `543/160`).

### 2.2 Theorem `T2` — Monotonicity, Peak-at-$c=1$ Anti-Wraparound, `splash#864` Equivalence & `LoopCD` Link
Sweeping $c \in \{1/4, 1/2, 3/4, 1, 3/2, 2, 4\}$ ($\alpha = 2c$ on unit tangent $v_\perp$):
- **Strict monotonicity & peak:** $\langle h', v_\perp\rangle = \frac{2c}{1+c^2}$ increases strictly on $c \in [0, 1]$, achieves exact global peak `1/1` at $c = 1$ ($\langle h', h\rangle = 0/1$, $\theta = \pi/2$), and remains bounded ($\|h'-h\|^2 = \frac{4c^2}{1+c^2} < 4$) for all $c > 1$.
- **Exact SFU-free equivalence to `splash#864` projective tangent steering:** For every $0 \le c < 1$, setting $\alpha_{\mathrm{eff}} = \frac{\alpha}{1 - c^2} \in \mathbb{Q}$ makes the projective normalizer an **exact rational square**:
  $$1 + \alpha_{\mathrm{eff}}^2 \|v_\perp\|^2 = \left(\frac{1 + c^2}{1 - c^2}\right)^2 \implies \frac{h + \alpha_{\mathrm{eff}} v_\perp}{\sqrt{1 + \alpha_{\mathrm{eff}}^2 \|v_\perp\|^2}} \equiv h'_{\mathrm{cayley}}(\alpha)$$
  component-by-component with **zero `sqrt`/`rsqrt` calls** (e.g. at $c = 1/2$: $\alpha_{\mathrm{eff}} = 4/3$, alignment `4/5`, $\langle h', h\rangle = 3/5$).
- **Exact `Track S121` `LoopCD` chord damping:** Damping $c \mapsto \gamma c$ ($\gamma = 1/2$) contracts squared chord displacement $\|h' - h\|^2 = 2(1 - \cos\theta)$ by exact rational ratio $\frac{\gamma^2(1+c^2)}{1+\gamma^2 c^2} < 1$ (`5/17` at $c = 1/2$).

### 2.3 Theorem `T3` — Orthogonal-Subspace Invariance & `W13-OBS-4b` Collateral Orthogonal Shrinkage Obstruction
On $S^7$ with superposition state $h = (3/5, 0, 12/25, 16/25, 0, 0, 0, 0)$ ($\|h\|^2 = 1$), attribute plane $(e_0, e_1)$, encoded orthogonal concept $u_{\mathrm{enc}} = (0, 0, 3/5, 4/5, 0, 0, 0, 0)$ ($\langle u_{\mathrm{enc}}, h\rangle = 4/5 \neq 0$, $u_{\mathrm{enc}} \perp \operatorname{span}\{e_0, e_1\}$), and unencoded complement $u_{\mathrm{zero}} = e_4$:
1. **Unencoded complement ($u_{\mathrm{zero}} \perp \operatorname{span}\{h, v\}$):** $Q_{\mathrm{tan}} u_{\mathrm{zero}} = u_{\mathrm{zero}}$ and $\langle u_{\mathrm{zero}}, h'_{\mathrm{tan}}\rangle = 0/1$ (exact zero leakage).
2. **`W13-OBS-4b` Collateral Orthogonal Shrinkage:** For the **encoded** orthogonal concept $u_{\mathrm{enc}}$ ($\langle u_{\mathrm{enc}}, h\rangle = 4/5$), BOTH post-renormalized additive (`splash#864` at matched $\beta = 4/3$) AND state-dependent Cayley tangent ($Q_{\mathrm{tan}}$ at $\alpha = 1$, $c = 1/2$) shrink $\langle u_{\mathrm{enc}}, h'\rangle$ from `4/5` to `12/25`, yielding squared retention **`9/25 < 1`**. Moreover, for $c > 1$, state-dependent Cayley tangent sends $\frac{1-c^2}{1+c^2} < 0$, **inverting the sign** of every orthogonal concept!
3. **2D-Plane Rational Cayley Rotation ($Q_{\mathrm{plane}}(e_0, e_1; \alpha)$):** Verified via explicit $8 \times 8$ solve ($Q_{\mathrm{plane}}^\top Q_{\mathrm{plane}} = I_8$, $\det = 1$), preserves $\|Q_{\mathrm{plane}} h\|^2 = 1/1$, steers $\langle e_1, Q_{\mathrm{plane}} h\rangle = 12/25$, AND preserves $\langle u_{\mathrm{enc}}, Q_{\mathrm{plane}} h\rangle = 4/5$ (**exact `1/1` squared retention, `0/1` `W13-OBS-4b` shrinkage**).

---

## 3. Controlled 3-Seed CPU Benchmark (`bench_s131_cayley_steering.py`)

We trained a 2-layer Pre-Norm spherical residual multi-task backbone (`d_in=64, d_model=48`, Pre-Norm skip `h_res = h_mid + 0.5 * MLP(RMSNorm(h_mid))`, final `RMSNorm`, binary attribute head + 16-way orthogonal classification head) across `3` seeds (`42, 137, 2026`; `N = 932` pooled held-out `y_attr == 0` samples). Steering directions $v = \widehat{\mu_1 - \mu_0}$ and 2D plane $\operatorname{span}\{\mu_0, \mu_1\}$ were extracted strictly from training attribute means (`100%` blind to Task B).

### 3.1 Primary Preregistered Gate (`EXP-Q29d`: `>= 80%` Matched Target Flip Rate) — **`FALSIFIED`**

| Method | Matched Flip Rate | Mean `|ΔBPB|` (Orth) | Mean Signed `ΔBPB` | Orth Acc | Max `|‖h'‖-1|` | Ratio vs Naive | `paired t` | `p_Holm` | Gate (`>=2.0×, p<0.01`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Naive_Additive` | `94.57%` | `0.012631` | `-0.009897` | `100.0%` | `0.339404` | `1.0000×` | — | — | Baseline |
| `Projective_Renorm_Splash864` | `94.14%` | `0.012599` | `-0.009954` | `100.0%` | `1.2e-7` | `1.0025×` | `+1.3463` | `0.1782` | **FAIL** |
| `Rational_Cayley_Tangent` | `91.93%` | `0.013288` | `-0.010995` | `100.0%` | `1.8e-7` | `0.9506×` | `-5.5912` | `6.77e-8` | **FAIL** |
| `Rational_Cayley_2DPlane` | `82.65%` | `0.016260` | `+0.006955` | `100.0%` | `1.8e-7` | `0.7768×` | `-2.8740` | `8.11e-3` | **FAIL** |
| `Random_Orthogonal_Control` | `0.00%` | `0.159969` | — | — | `1.8e-7` | — | — | — | Causal control OK |

**Per-Seed Breakdown (`>= 80%` matched flip):**
- Seed `42` (`n=328`, base BPB `0.028522`): Naive `0.016625` ($\alpha=0.75$), Splash864 `0.016611` ($\alpha=0.75$), Cayley-Tan `0.017498` ($\alpha=0.75$), Cayley-2D `0.023231` ($\alpha=2.0$).
- Seed `137` (`n=307`, base BPB `0.020192`): Naive `0.011659` ($\alpha=0.50$), Splash864 `0.011678` ($\alpha=0.50$), Cayley-Tan `0.011739` ($\alpha=0.75$), Cayley-2D `0.009403` ($\alpha=1.75$).
- Seed `2026` (`n=297`, base BPB `0.020849`): Naive `0.009224` ($\alpha=0.75$), Splash864 `0.009119` ($\alpha=0.75$), Cayley-Tan `0.010240` ($\alpha=0.75$), Cayley-2D `0.015649` ($\alpha=3.0$).

**Why the primary low-$\alpha$ Pre-Norm gate is honestly `FALSIFIED`:**
1. On a Pre-Norm Transformer block with downstream `RMSNorm`, small radial perturbations ($\alpha \in \{0.5, 0.75\}$, max radial error `0.25–0.34`) are absorbed by the model's own `RMSNorm`, making `Projective_Renorm_Splash864` (`0.012599 BPB`) statistically indistinguishable from `Naive_Additive` (`0.012631 BPB`, `1.0025×`, `p_Holm = 0.178`).
2. Because `v` opposes the `y_attr == 0` component of `h`, low-$\alpha$ additive/tangent steps briefly *reduce* the attribute norm before crossing zero, causing downstream `RMSNorm` to sharpen orthogonal logits (`mean_signed_bpb_drift < 0`), while `Rational_Cayley_2DPlane` preserves the attribute-plane norm identically (`mean_signed_bpb_drift = +0.006955`).

### 3.2 Secondary Strong-Steering `W13-OBS-4b` Diagnostic (`alpha = 5.0`, `99.7%–100.0%` Flip)

When steering strength is pushed into the strong-steering regime (`alpha = 5.0`, `N = 932` pooled across seeds `42, 137, 2026`), our pure-$\mathbb{Q}$ **`W13-OBS-4b` obstruction** manifests dramatically:

| Method (`alpha = 5.0`) | Target Flip Rate | Mean `|ΔBPB|` (Orth) | Mean Orth Acc | Max `|‖h'‖-1|` | Drift Reduction vs Naive | `paired t` | `p_Holm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Naive_Additive` | `100.00%` | `2.157406` | `95.08%` | `4.030164` | `1.00×` | — | — |
| `Projective_Renorm_Splash864` | `100.00%` | `2.202535` | `92.77%` | `1.8e-7` | `0.98×` (worse) | `-4.3788` | `1.19e-5` |
| `Rational_Cayley_Tangent` | `100.00%` | `7.460190` | **`2.35%`** | `1.2e-7` | `0.29×` (collapse) | `-75.8221` | `0.0` |
| **`Rational_Cayley_2DPlane`** | **`99.66%`** | **`0.024111`** | **`100.00%`** | `2.4e-7` | **`89.48×`** (`91.35×` vs Splash) | **`+131.3666`** | **`0.0`** |

- **Scientific Takeaway:** Simply projecting/renormalizing steering vectors onto $S^{d-1}$ (`splash#864` or state-dependent `Rational_Cayley_Tangent`) does **not** protect orthogonal tasks under strong steering: `Projective_Renorm_Splash864` suffers `W13-OBS-4b` global orthogonal shrinkage (`2.20 BPB` drift, `92.77%` acc, worse than additive), and state-dependent `Rational_Cayley_Tangent` enters $c > 1$ antipodal sign-inversion (`7.46 BPB` drift, `2.35%` acc!). Only **2D-Plane Rational Cayley Rotation** in $\operatorname{span}\{\mu_0, \mu_1\}$ eliminates `W13-OBS-4b`, sustaining **`100.0%` orthogonal accuracy and `0.0241 BPB` drift (`89.48×` lower than Naive Additive, `91.35×` lower than `splash#864`)** even at $\alpha = 5.0$!

---

## 4. Verification & Artifact Manifest

- **3-Mode `-I` Parity (`-I -B`, `-I -O -B`, `-I -B -W error`):** `9/9 OK ×3` (`test_s131_cayley_steering_r5.py`) & `7/7 OK ×3` (`test_bench_s131_r5.py`), `--selftest-stdlib PASS`, `--check PASS` on both JSON artifacts.
- **Mutation Testing (`aletheia mutate --max-mutants 0 --add-cwd`):**
  - `verify_s131_cayley_steering.py`: **`44/44 = 100.0%`** (default) & **`44/44 = 100.0%`** (`--guards require_ok`), plus **`11/11 = 100.0%`** exhaustive AST `BoolOp` sweep (`0` survivors).
  - `bench_s131_cayley_steering.py`: **`28/28 = 100.0%`** (default) & **`28/28 = 100.0%`** (`--guards require_ok`).
- **2× Deterministic CPU Replay:** Bit-identical `result_sha256 = ec7f19ae95379e4ffc4611cf532cb0d55cd6f39f2700a6f94639aa06a64f656f` (excluding `wall_seconds`: `4.9189 s` vs `4.9928 s`).
- **Hygiene (`aletheia audit-check --strict-ancestors --safety-scan --strict-unseeded`):** `PASS` (`0` leaks, `0` bare `assert`s, `0` unseeded RNG, `PYC=0`, `ELF=0`, `WEIGHTS=0`, `0644` permissions).

| Artifact | Purpose | Key Digest / Binding |
|---|---|---|
| `verify_s131_cayley_steering.py` | Pure-$\mathbb{Q}$ exact oracle (`T1`–`T3`, `0` AST floats) | `44/44` mutate, `11/11` `BoolOp` |
| `test_s131_cayley_steering_r5.py` | Assertion-free R5 + tamper-refusal + monkeypatch suite | `9/9 OK ×3 -I` |
| `s131_cayley_steering_certificate.json` | Canonical pure-$\mathbb{Q}$ certificate | `certificate_sha256: 239fd1b87474d2a5fe90b1ce63b367acaa6e89d853a53a90b71e80aaf5867a6c` |
| `bench_s131_cayley_steering.py` | 3-seed CPU Pre-Norm steering benchmark & Law-4 grader | `28/28` mutate (`default` & `--guards require_ok`) |
| `test_bench_s131_r5.py` | Assertion-free R5 stdlib guard/grader test suite | `7/7 OK ×3 -I` |
| `s131_cayley_steering_bench_results.json` | Canonical 3-seed CPU benchmark + `RampPublic` diff JSON | `result_sha256: ec7f19ae95379e4ffc4611cf532cb0d55cd6f39f2700a6f94639aa06a64f656f` |
| `REPORT_S131_RATIONAL_CAYLEY_STEERING.md` | Full Law-4 discovery & obstruction report | Self-contained (`0` external paths) |
