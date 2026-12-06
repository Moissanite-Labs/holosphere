# Track S131 — Rational Cayley Spherical Residual Steering & `W13-OBS-4b` Collateral Orthogonal Shrinkage

Projecting or renormalizing residual-stream steering vectors onto the unit sphere $S^{d-1}$ removes radial norm blow-up, but it does not protect encoded orthogonal concepts once steering strength enters the strong-steering regime. Both post-renormalized additive steering (`splash#864`) and state-dependent rational Cayley tangent steering act inside $\operatorname{span}\{h, v_\perp\}$, which shrinks any orthogonal concept $u_{\mathrm{enc}} \perp \operatorname{span}\{e_0, e_1\}$ carried in superposition with $h$ ($\langle u_{\mathrm{enc}}, h'\rangle$ drops by $\frac{1 - c^2}{1 + c^2}$, reversing sign for $c > 1$). Replacing the state-dependent tangent generator with a fixed **2D-Plane Rational Cayley Rotation** in $\operatorname{span}\{\mu_0, \mu_1\}$ eliminates this `W13-OBS-4b` obstruction exactly over $\mathbb{Q}$, keeping $\|Q_{\mathrm{plane}} h\|^2 = 1$ and $\langle u_{\mathrm{enc}}, Q_{\mathrm{plane}} h\rangle = \langle u_{\mathrm{enc}}, h\rangle$ with zero `sqrt`/`rsqrt` calls.

### Certified Pure-$\mathbb{Q}$ Theorems & Honest Law-4 Benchmark (`PREREG-W13`)

1. **Pure-$\mathbb{Q}$ Exact Algebraic Certification (`verify_s131_cayley_steering.py`, `CERTIFIED ALL PASS`, `0` AST floats, `44/44` `aletheia mutate`, `11/11` AST `BoolOp`):**
   - `T1` (`H3b` norm conservation & $SO(d, \mathbb{Q})$ linear solve): midpoint $\mathcal{C}_{1/2}(A)$ and full-step $\mathcal{C}_1(\frac{\alpha}{2}A)$ satisfy $Q^\top Q = I_d$, $\det Q = 1$, and exact radial-parallel immunity across $S^3$ and $S^7$.
   - `T2` (`splash#864` equivalence & `LoopCD` chord damping): for $0 \le c < 1$, $\alpha_{\mathrm{eff}} = \frac{\alpha}{1 - c^2} \in \mathbb{Q}$ makes $1 + \alpha_{\mathrm{eff}}^2 \|v_\perp\|^2 = \left(\frac{1+c^2}{1-c^2}\right)^2$ a rational square, giving SFU-free componentwise equivalence to projective tangent steering; damping $c \mapsto \gamma c$ contracts squared chord displacement by exact ratio $\frac{\gamma^2(1+c^2)}{1+\gamma^2 c^2}$.
   - `T3` (`W13-OBS-4b` obstruction): on $S^7$ with encoded orthogonal concept $u_{\mathrm{enc}}$ ($\langle u_{\mathrm{enc}}, h\rangle = 4/5$), both projective renorm and state-dependent Cayley tangent cut squared retention to `9/25 < 1` at $c = 1/2$ (and invert sign for $c > 1$), whereas 2D-plane Cayley rotation retains exact `1/1`.
2. **Controlled 3-Seed CPU Primary Preregistered Gate (`EXP-Q29d`, `>= 80%` matched flip on Pre-Norm backbone) — Honestly `FALSIFIED`:**
   - At low $\alpha \in \{0.5, 0.75\}$ (`N = 932` pooled held-out samples across seeds `42, 137, 2026`), downstream `RMSNorm` absorbs small radial error (`0.25–0.34`), leaving `Projective_Renorm_Splash864` (`0.012599 BPB`, `1.0025×`, `p_Holm = 0.178`) indistinguishable from `Naive_Additive` (`0.012631 BPB`) and `Rational_Cayley_2DPlane` (`0.016260 BPB`) below the preregistered `>= 2.0×` gate.
3. **Secondary Strong-Steering `W13-OBS-4b` Diagnostic (`alpha = 5.0`, `99.7%–100.0%` flip):**
   - `Naive_Additive`: `2.157406 BPB` drift, `95.08%` orthogonal accuracy.
   - `Projective_Renorm_Splash864`: `2.202535 BPB` (`0.98×`, worse than naive), `92.77%` acc.
   - `Rational_Cayley_Tangent`: `7.460190 BPB` (`0.29×` antipodal collapse), `2.35%` acc.
   - **`Rational_Cayley_2DPlane`:** **`0.024111 BPB` (`89.48×` lower drift than Naive, `91.35×` lower than `splash#864`, `paired t = +131.37`, `p_Holm = 0.0`)** at **`100.00%` orthogonal accuracy** and `99.66%` target flip rate.

### Offline Verification (`CUDA_VISIBLE_DEVICES=""`, `3× -I` Parity, `WEIGHTS=0`)

```bash
python3 -I -O -B -W error verify_s131_cayley_steering.py --check s131_cayley_steering_certificate.json
python3 -I -O -B -W error test_s131_cayley_steering_r5.py
python3 -I -O -B -W error bench_s131_cayley_steering.py --check s131_cayley_steering_bench_results.json
python3 -I -O -B -W error bench_s131_cayley_steering.py --selftest-stdlib
python3 -I -O -B -W error test_bench_s131_r5.py
```
