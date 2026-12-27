# Higher-rank Spinor-Barrington commutator stability

A commutator gate takes a unitary matrix `g`, conjugates it in two ways, and forms the commutator of the two results. Some gates give back `g` itself. We always assume `g != I`, because at the identity the error map below is zero. This study asks what such a gate does to a small error in `g`. It gives exact answers in `SU(2)` and `SU(3)`, and one bound for all `SU(n)`.

The error moves by a linear map `S = U + V`, one part for each copy of `g`. If all eigenvalues of `S` lie inside the unit disc, repeating the gate removes the error. If `S^k = 0`, then `k` repeats remove it to first order. We call the least such `k` the refresh index.

This work extends Track H1, `Moissanite-Labs/holosphere#35`, which is in `studies/spinor-barrington-stability/` and treats `SU(2)`. Full statements and proofs are in `THEOREM_AND_PROOFS.md`.

## Results

| Theorem | Result | Key numbers |
|---|---|---|
| H2.1 | Every `SU(2)` gate with `S^3 = 0`, and the exact range where some gauge contracts | 12 gates, counted as pairs of rotations, the roots of `N_9`, and the open intervals `(-0.382754..., 0.844740...)` and `(-0.354737..., 0.617381...)` |
| H2.2 | For every gate in `SU(n)` with `g != I`, both halves have norm at least `sec(theta_+/2)`, while the pointwise `SU(2)` bound fails in `SU(3)` | norm above `1038449/1000000`, and squared norms `189/1024` at `c = 1/8` |
| H2.3 | No gate with `g != I` in `A_5`, `PSL(2,7)` or `3.A_6` contracts on `su(3)` | 7,080 gates, 27,552 gates, and 31,356 gates for one `g` in each of the five classes of `3.A_6` that yield closed gates (out of 16 nonidentity classes) |
| H2.4 | Least refresh index in `SU(3)` is 4 for half turns and 5 for irreducible swap gates | rank 4 rational gate, `S^5 = 0` with `S^4 != 0`, and rank bounds outside the swap family |

**How the 12 gates are counted.** Only the action of the conjugators on errors matters, so we count pairs of rotations in `SO(3)`, up to a common rotation. Each pair has four lifts to `SU(2) x SU(2)`, one for each choice of the two signs. The lifts stay distinct, since only the identity rotation fixes two nonparallel axes.

A swap gate is one where the two conjugators differ by a matrix `W` with `W^2` central. Irreducible means that the two conjugates share no invariant subspace.

## What is proved, and by what

| Part | Lean | C++20 | exact Python | Still open or written only |
|---|---|---|---|---|
| H2.1 algebra and four roots | yes | | yes | |
| H2.1 contraction intervals | | yes, 1,972 + 18,470 cells | endpoint polynomials | reduction to cells is written |
| H2.2 | scalar inequality, `SU(3)` failure | | yes | arc argument is written |
| H2.3 | integrality lemma, doublets, root sizes | | full scans | other finite subgroups are open |
| H2.4 witnesses | scaled matrix identities, index 4, rank 4, `rank S^2 = 2` | | yes, plus the index 5 box | step to unitary, irreducible gates is written |
| H2.4 exclusions | minors, quartic, root isolation | | full elimination | geometric reductions are written |
| General `W` with three eigenvalues | | | | open, index at least 2, no upper bound known |

The least index over all irreducible `SU(3)` gates lies in `[2, 5]`. The value 5 is reached by a swap gate. It says nothing about gates outside the swap family whose `W` has three distinct eigenvalues.

`THEOREM_AND_PROOFS.md` has the detailed version in section 5.

**Limits.** The finite group result covers the three named groups. Blichfeldt's list contains more groups, and we make no claim for them. The existence of the index 5 gate rests on a computer-checked box, not on a closed formula. Lean checks the algebra over ordered rings and does not construct `SU(n)`.

## The checkers

**Lean 4.36.0, core library only.** The folder `lean/` has 29 modules with 371 theorems. They use no Mathlib, no choice axiom and no unproved placeholder. Of the 801 audited declarations, 691 use no axiom at all, 92 use `propext`, and 18 also use `Quot.sound`.

`CheckSignatures.lean` restates every theorem and definition and compares each with the library by exact structure. It also lists all 1,906 constants with their kinds and axioms, and checks the list in both directions. The restatements are generated from the library source, so they detect later change. They are not an independent formalization.

The same file pins the name, priority and argument order of all 69 registered instances. It also reads `VerifyAxioms.lean` as text and requires the 801 print commands in their pinned order. All three Lean targets refuse undeclared implicit variables.

**C++20.** `src/verify_h2_phase_cover.cpp` uses 128-bit integers with outward rounding and no floating-point type. It covers the whole parameter range for H2.1. Its self test runs 1,355 checks on rounding, rejections and overflow guards.

**Exact Python.** `src/verify_h2_higher_rank.py` uses the standard library only. It works with integers, fractions, number fields and integer intervals over `2^320`. It scans its own syntax tree against a closed list of allowed names, and it checks every file in `data/` against fresh results or pinned facts.

The oracle is strictly read-only. It creates no file or folder, not even a temporary one. It also requires `SHA256SUMS` to match the files on disk one to one, so a missing or extra file is an error. Delete `lean/.lake` after a manual Lean build, or this check fails.

**Fault tests.** The oracle injects 58 faults of 42 kinds into its own validators and requires each to be caught with the right error. Each fault has a repaired twin that must pass. The vendored `counterfactual-harness` grades 24 frames of the oracle and returns `1.000000000000`.

Each frame is also graded under three changes of representation that must not alter the answer. If a change leaves any frame as it was, its score is set to 0. Nine of the faults replace a change by the identity, and the vendored grader then returns `0.000000000000`.

The grader has a self test of its own, which writes scratch files to `TMPDIR`. Only `r4.sh` runs it, through the vendored command line. The oracle never calls it.

## Run it

```bash
./r4.sh
```

You need `python3`, a C++20 compiler with the address and undefined-behaviour sanitizers, and Lean through `elan`. The script checks every file hash first and last. It then runs the C++ cover, the oracle in three Python modes, the vendored grader, a cold Lean build, the signature check and `leanchecker --fresh` on all three targets.

To run single parts:

```bash
python3 -I -B src/verify_h2_higher_rank.py
python3 -I -B src/verify_h2_higher_rank.py --fault-test
```

## Files

| Path | Content |
|---|---|
| `THEOREM_AND_PROOFS.md` | statements, proofs, engine table, failed drafts |
| `lean/` | proof library, axiom audit and receipt, signature check |
| `src/` | the C++20 cover and the Python oracle |
| `data/h2_exact_receipts.json` | output of the oracle |
| `data/h2_phase_cover_receipt.json` | output of the C++20 cover |
| `data/h2_deg37_polys.json` | the two endpoint polynomials |
| `data/h2_counterfactual_verdict.json`, `data/h2_counterfactual_grade.json` | grader input and output |
| `data/h2_ant_router_log.json` | log of the model routing check, with the SHA-256 of the task text |
| `data/h2_tandem_provenance.json` | record of the discovery runs that came before this build |
| `vendor/counterfactual_harness/` | 12 vendored files under the MIT license |

The routing log records `ROUTE_AMBER_FAIL_CLOSED`. The router flagged the word "commutator" and did not give the task a green light. We ship the log as it was written. The task text is not part of this bundle. The log holds its hash in the field `task_sha256`.

## Prior work

The commutator idea is from D. A. Mix Barrington (1989, `10.1016/0022-0000(89)90037-8`). M. Gotô showed that every element of a compact semisimple group is a commutator (1949, `10.2969/jmsj/00130270`).

The finite subgroups of `SU(3)` were classified by H. F. Blichfeldt (1917). Later lists are by W. M. Fairbairn, T. Fulton and W. H. Klink (1964, `10.1063/1.1704204`), W. Grimus and P. O. Ludl (`arXiv:1006.0098`, `arXiv:1110.6376`, `arXiv:1310.3746`), and P. O. Ludl (2011, `10.1088/1751-8113/44/25/255204`, `arXiv:1101.2308`).

Commutator norm bounds are due to A. Böttcher and D. Wenzel (2008, `10.1016/j.laa.2008.05.020`), Z. Lu (2011, `10.1016/j.jfa.2011.05.002`, `arXiv:0803.0502`), and R. Bhatia and F. Kittaneh (2008, `10.7153/oam-02-09`).

On gate compilation and short commutators, see G. Kuperberg (`arXiv:2306.13158`), A. Bouland and T. Giurgica-Tiron (`arXiv:2112.02040`), C. M. Dawson and M. A. Nielsen (`arXiv:quant-ph/0505030`), A. W. Harrow, B. Recht and I. L. Chuang (2002, `10.1063/1.1495899`), and A. Thom (2013, `10.4153/CMB-2011-155-3`, `arXiv:1003.4093`).

On programs over groups, see F. Ablayev, C. Moore and C. Pollett (`arXiv:quant-ph/0201139`) and E. D. Zermeño (`10.5281/zenodo.24212029`, `10.62056/a69qdkmol`).

A prior-art review before this build cleared the four theorems for a novelty claim against these sources. That is a literature finding, not a proof that no earlier source exists.
