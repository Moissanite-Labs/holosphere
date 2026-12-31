# Spinor-Barrington Commutator Gate Stability (`SU(2)`, `Spin(4)`, and `2I`)

This study analyzes the first-order stability of conjugate-commutator Boolean `AND` gates `Phi(u, v) = [P u P^{-1}, Q v Q^{-1}]` in `SU(2)`, `Spin(4) = SU(2)_L x SU(2)_R`, and the binary icosahedral group `2I = SL(2, 5)`. It gives exact algebraic proofs, a pure-`Init` Lean `v4.36.0` library with zero axioms, a zero-float C++20 dyadic interval prover, and an exact Python verification oracle.

The results resolve the tangential error growth bottleneck (`rho = phi = (1 + sqrt(5))/2`) observed in `Moissanite-Labs/holosphere` issue #2 (`Track S119`). They separate monotone formula error growth, single-path tree contraction, common quadratic Lyapunov stability, fan-out stability, and minimum self-refresh depth.

## Main Results (`THEOREM_AND_PROOFS.md`)

| Theorem | Statement | Exact Receipt |
|---|---|---|
| **H1.1** | Closure window `2(1-c)(1+c)^2 >= 1` (`c in [c_-, c_+]`), Cayley `(1+u)^3 <= 16 u`, `SU(n)` Lipschitz `Delta^2 >= 2(1-Re mu)/(1-|mu|^2) > 1`, finite subgroups | `c_- = -0.4030317...`, `c_+ = +0.8546376...`, `2 s >= 1.038449...`, `2I` classes `{ord 6, C10+, C10-}` |
| **H1.2** | Universal gauge-independent monotone formula instability across all `SU(2)` gates and every nontrivial `Spin(4)` factor | For all `z`, `||U^T z|| + ||V^T z|| >= ||z|| / cos(theta/2)`. For `z != 0`, `> (1038449/1000000) ||z||` |
| **H1.3a** | Four-way separation: contracting single-path tree JSR `rho_*(U, V) < 1` coexisting with no common quadratic norm | `C10+ d=+1/sqrt(5)`: `1,936` `Q(s_5)` polygon checks `< 99999/100000`, `3x3` dual `> 109/100`. `d=-1/sqrt(5)`: `< 95/100` |
| **H1.3b** | Universal period-2 fan-out and 5-corner obstruction across all admissible `(c, +-d, t, u)` | `max(U,V,S,UV,US,VS) > 128/127` (`4,251,259` boxes, `0` unresolved). `max(U,V,S,K,L) > 32/31` (`8,863,586` boxes, `0` unresolved) |
| **H1.4** | Universal depth-2 refresh impossibility (`rank(S) >= 2`, `S^2 != 0`), exact depth-3 nilpotent refresh (`S^3 = 0, S^2 != 0`), and interior contraction set bounded away from `c_-, c_+` | `IsGate.ker_step` closes depth-2 impossibility. Exact `Q(s_8)` witness at `c = 0` achieves `D(f^3)(I) = D(f^3)(g) = 0` |
| **H1.5** | Complete exact `Q(sqrt(5))` discrete `2I = SL(2, 5)` dichotomy across all projective `A_5` and spinor `2I` conjugators | `C10+`: `0/250` proj (`0/1,000` spinor) stable, `S119` has root `phi`. `ord 6`: `3/54` (`12/216`) hit `X^2(X + 1/phi)`, `54/54` `E(U), E(V)` force `rho >= 1`. `C10-`: `5/250` (`20/1,000`) hit `X^2(X + 1/phi)` |

## Verification Stack (Part E Exact vs Part I Empirical)

1. **Pure-`Init` Lean `v4.36.0` (`lean/`):** Six proof modules (`SpinorBarrington/Algebra.lean`, `WindowAndFormula.lean`, `RefreshAndDepth2.lean`, `TreeContraction.lean`, `Discrete2I.lean`, `IntervalSchur.lean`) plus `SpinorBarrington.lean`, `VerifyAxioms.lean`, and `CheckSignatures.lean` total `8,051` LOC (with separate meta-audit script `KernelAudit.lean`).
   - The six proof modules contain `590` handwritten `theorem` declarations. The `716`-line `VerifyAxioms.lean` receipt (`lean/spinor_barrington_axioms_receipt.txt`) covers `667` theorem-kind entries (`610` non-projection theorems + `57` theorem projections), and `CheckSignatures.lean` pins `149` headline signatures.
   - `KernelAudit.lean` structurally pins all `11` prerequisite definitions, all `6` prerequisite class/structure/inductive constructors (`CSemi`, `CRing`, `ORing`, `IsRot`, `IsGate`, `RootsInDisk`), and all `3,059` constants (`3,017` fresh-replay-eligible + `3` `ctorIdx._impl` + `39` `_unsafe_rec`, every single one with literally `[]` axioms). `lake env leanchecker --fresh` exits `0` on `SpinorBarrington`, `VerifyAxioms`, and `CheckSignatures`.
2. **Zero-Float C++20 Dyadic Interval Prover (`src/verify_h1_interval_cover.cpp`):** Uses exact canonical rank-2 `2 x 2` and `3 x 3` factorizations with outward-rounded `__int128` arithmetic at dyadic scale `2^34`, applying all five necessary closed-unit-disk Vieta and Schur-Cohn inequalities (`|D| <= 1, |T| <= 3, |E| <= 3, |T + D| <= 1 + E, |E - T D| <= 1 - D^2`). Compiles cleanly under `-std=c++20 -O3 -Wall -Wextra -Werror` with zero floating-point types or operations, reproducing `data/h1_interval_receipt.json` (`4,251,259` and `8,863,586` boxes, `0` unresolved).
3. **Exact Algebraic Python Oracle (`src/verify_h1_stability.py`):** Pure standard-library arithmetic over `Q`, `Q(sqrt(5))`, `Q(s_5)`, and `Q(s_8)` with zero floats, zero `ast.Div`, zero `ast.Pow`, zero bare `assert`s, exact AST/doc/Lean/vendor SHA-256 pinning, and `25/25` distinct kind-pinned fault tests plus `25/25` clean twins returning structured receipts. Produces `data/h1_exact_receipts.json` identically across `-I -B`, `-I -O -B`, and `-I -B -W error`.
4. **Vendored Counterfactual Grader (`vendor/counterfactual_harness/`):** All `12/12` files from `Foundation-0/counterfactual-harness` (including `LICENSE` and `py.typed`) are SHA-256 pinned and executed directly via `-I -B` CLI against `data/h1_counterfactual_verdict.json` (`frame_parity == 24` class-balanced frames across `3` slices, `3` representation-level equivariance perturbations, genuine math-evaluated decoys on all `24/24` frames, `4` hard-zeroing gates, `9261/8000` scale). Exact grade: `final_score = 1.000000000000`, `all_gates_passed = true` (`data/h1_counterfactual_grade.json`).
5. **Separated Part I Empirical Demo (`src/run_h1_fp32_demo.py`):** Strictly tagged `oracle_class = fp32_numerical` (`data/h1_part_i_fp32_demo.json`). Under IEEE-754 single-precision rounding, the Hurwitz `ord 6` contracting witness heals an initial `0.005` rad axis error to `8.43e-8` rad by depth `64`, the exact `C10+ S119` witness (`T = (3 sqrt(5) - 1)/2, E = 5 - sqrt(5), D = sqrt(5) - 1`, root `phi`) blows up to `0.6283` rad (`pi/5`), and the `c = 0` depth-3 refresh map `f^3` exhibits `O(eps^2)` contraction (`err / eps^2 = 2.147` in IEEE-754 binary32 and `1.964` in the binary64 reference at `eps = 1e-3`).

## Reproduce Everything

Run the self-contained verification runner from this directory:

```bash
./r4.sh
```

`r4.sh` verifies symlink absence, strict `39/39` `SHA256SUMS` bidirectional manifest integrity before and after execution, Lean source hygiene, C++20 zero-float compilation and live interval replay, 3-mode `-I` Python oracle parity with `25/25` kind-pinned faults, vendored `counterfactual-harness` CLI replay, `Part I` FP32 receipt parity, cold single-threaded Lean `v4.36.0` build, `CheckSignatures.lean`, `KernelAudit.lean`, byte-exact `VerifyAxioms.lean` diff (`716/716`), and `leanchecker --fresh` on all three pure-`Init` targets.

## Prior-Art Citations and Scope Boundaries

This study builds on Barrington (1989), Boneh (2013), Ablayev, Moore, and Pollett (`arXiv:quant-ph/0201139`, 2002), Dawson and Nielsen (`arXiv:quant-ph/0505030`, 2005), Fricke, Klein, and Vogt, Gotô (1949), Goldman (`arXiv:0901.1404`), Guglielmi and Protasov (`arXiv:1502.01192`), Pippenger (1988), and Evans and Schulman (1999).

Lean theorems are proved over ordered commutative rings (`ORing K`, with `Int`, `Z[sqrt(5)]`, and `Z[phi]` verified instances) rather than constructing `R`. Section 7 of `THEOREM_AND_PROOFS.md` details the exact certification boundary across Lean (`H1.1`, `H1.2`, `H1.3a` neg-branch & quadratic dual, `H1.3b` `RootsInDisk -> schurStable3 / ivSchurReject`, `H1.4`, `H1.5` `129/100`), C++20 (`H1.3b` 5-test covers), and exact Python (`H1.3a` polygon, `H1.5` `E(U), E(V)`).

All empirical FP32 checks remain strictly separated from Part E exact proofs.

## Repository Layout

- `THEOREM_AND_PROOFS.md`: Complete proof text for Theorems H1.1 through H1.5 and proof-engine boundaries.
- `r4.sh`: Cold end-to-end verification script (`39/39` `SHA256SUMS`).
- `lean/`: Pure-`Init` Lean `v4.36.0` formalization (`SpinorBarrington/*.lean`, `VerifyAxioms.lean`, `CheckSignatures.lean`, `KernelAudit.lean`, `spinor_barrington_axioms_receipt.txt`).
- `src/`: Exact Python oracle (`verify_h1_stability.py`), zero-float C++20 dyadic prover (`verify_h1_interval_cover.cpp`), and separated Part I FP32 demo (`run_h1_fp32_demo.py`).
- `data/`: Frozen receipts (`h1_exact_receipts.json`, `h1_interval_receipt.json`, `h1_counterfactual_verdict.json`, `h1_counterfactual_grade.json`, `h1_ant_router_log.json`, `h1_part_i_fp32_demo.json`).
- `vendor/counterfactual_harness/`: Digest-pinned `12/12` files from `Foundation-0/counterfactual-harness`.
