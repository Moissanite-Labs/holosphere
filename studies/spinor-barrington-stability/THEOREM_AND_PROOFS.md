# Stability Separation, Universal Formula Instability, and Minimum Refresh Depth in Spinor-Barrington Commutator Gates

This document proves a five-part exact stability theorem for conjugate-commutator Boolean `AND` gates `Phi(u, v) = [P u P^{-1}, Q v Q^{-1}]` in `SU(2)`, two-sided `Spin(4) = SU(2)_L x SU(2)_R`, and the binary icosahedral group `2I = SL(2, 5)`. It resolves the tangential growth bottleneck (`rho = phi = (1 + sqrt(5))/2`) observed in `Moissanite-Labs/holosphere` issue #2 (`Track S119`) and separates monotone formula stability, single-path tree stability, quadratic Lyapunov stability, fan-out stability, and self-refresh depth.

## 1. Setup and Linearized Operators

Fix a nontrivial element `g = c + s z in SU(2)` with `c = cos(theta) in (-1, 1)`, `s = sin(theta) = sqrt(1 - c^2) > 0`, and unit axis `z in S^2`. Encode `FALSE = +I` and `TRUE = +g`. Choose conjugators `P, Q in SU(2)` setting `a = P g P^{-1} = c + s A` and `b = Q g Q^{-1} = c + s B` (unit axes `A, B in S^2`, inner product `d = A . B = cos(psi)`, orthogonal component `e = sin(psi) = sqrt(1 - d^2)`) such that the group commutator closes on `+g`:

```text
[a, b] = a b a^{-1} b^{-1} = +g.
```

Write `R_x = Ad_x in SO(3)` for the adjoint action of `x in SU(2)` on `su(2) ~= R^3`. Expanding `Phi(g exp(X), g exp(Y)) = g exp(U X + V Y + O(|X|^2 + |Y|^2))` in right-trivialized tangent coordinates gives the four nonzero partial Jacobians across `{I, g}^2`:

```text
At (g, g):  U = R_{ba} (R_{b^{-1}} - I) R_P,   V = R_b (R_a - I) R_Q,   S = U + V.
At (I, g):  K = (I - R_b) R_P.
At (g, I):  L = (R_a - I) R_Q.
```

All other partial derivatives at `(I, I)`, `(I, g)`, and `(g, I)` vanish identically. Replacing `(P, Q)` by `(P exp(t_a z / 2), Q exp(t_b z / 2))` leaves `a`, `b`, and the Boolean truth table unchanged while right-multiplying `U, K` by the planar rotation `R_z(t_a)` and `V, L` by `R_z(t_b)`.

## 2. Theorem H1.1: Closure Window, Higher-Rank Lipschitz Bound, and Finite Subgroups

**Theorem H1.1.**
1. **Continuous `SU(2)` closure window:** A nontrivial element `g = c + s z in SU(2)` admits conjugates `a, b ~ g` with `[a, b] = +g` if and only if
   ```text
   2 (1 - c) (1 + c)^2 >= 1   <=>   c in [c_-, c_+],
   ```
   where `c_- = -0.403031716763...` and `c_+ = +0.854637679718...` are the two roots of `2 c^3 + 2 c^2 - 2 c - 1 = 0` inside `(-1, 1)`. In rational Cayley radius `u = (1 - c)/(1 + c)`, this condition is `(1 + u)^3 <= 16 u`. Inside `(c_-, c_+)`, there are two geometric branches `d = +-sqrt(1 - 1 / (2 (1 - c)(1 + c)^2))`.
2. **Higher-rank `SU(n)` Lipschitz obstruction:** For every `n >= 2` and every nontrivial `g = [a, b]` with `a, b ~ g` in `SU(n)`, put `Delta = ||Ad_g - I||_2 = max_{i,j} |lambda_i(g) - lambda_j(g)|` and `mu = tr(g)/n`. Then
   ```text
   Delta^2 >= 2 (1 - Re(mu)) / (1 - |mu|^2) > 1.
   ```
   In `SU(2)`, `||U||_2 = ||V||_2 = ||K||_2 = ||L||_2 = 2 s >= 2 sqrt(1 - c_+^2) = 1.038449683722... > 1`.
3. **Finite subgroups of `SU(2)`:** Every solvable finite subgroup (`C_n, 2D_n, 2T, 2O`) has no nontrivial self-conjugate commutator because the normal closure `N = <g^G>` must satisfy `N = [N, N]`. In `2I = SL(2, 5)`, classes `ord 3` (`c = -1/2 < c_-`) and `C5-` (`c = -phi/2 < c_-`) fall outside `[c_-, c_+]`, Galois conjugation in `Gal(Q(sqrt(5))/Q)` eliminates `C5+`, `ord 4` requires `d^2 = 1/2` outside `Q(sqrt(5))`, and central `-I` fixes the exact surviving positive conjugacy classes: `ord 6` (`6` pairs), `C10+` (`10` pairs), and `C10-` (`10` pairs).

**Proof.** Direct quaternion expansion gives `Re([a, b]) = 1 - 2 s^4 (1 - d^2)`. Setting `Re([a, b]) = c` yields `2 s^4 e^2 = 1 - c`, so `e^2 = 1 / (2 (1 - c)(1 + c)^2) <= 1` if and only if `2 (1 - c)(1 + c)^2 >= 1`. Substituting `c = (1 - u)/(1 + u)` gives `(1 + c)^3 (16 u - (1 + u)^3) = 8 (2(1 - c)(1 + c)^2 - 1)`.

For `SU(n)`, multiplying `g = a b a^{-1} b^{-1}` on the right by `b a` gives `(g - I) b a = a b - b a = a (b - mu I) - (b - mu I) a`. Because right multiplication by the unitary matrix `b a` preserves Frobenius norm, evaluating in an eigenbasis of `a` (where off-diagonal entries of `b - mu I` scale by `|a_i - a_j| <= Delta`) yields `||g - I||_F^2 = ||(g - I) b a||_F^2 <= Delta^2 ||b - mu I||_F^2`. Since `a, b, g` share eigenvalues, `||g - I||_F^2 = 2 n (1 - Re(mu))` and `||b - mu I||_F^2 = n (1 - |mu|^2)`. Because `2 (1 - Re(mu)) - (1 - |mu|^2) = |1 - mu|^2 > 0` for every `|mu| < 1`, this gives `Delta^2 >= 2 (1 - Re(mu))/(1 - |mu|^2) > 1`. In `2I`, exact `Q(sqrt(5))` enumeration confirms `0` pairs on `ord 3, ord 4, C5+, C5-` and `6, 10, 10` pairs on `ord 6, C10+, C10-`. QED.

## 3. Theorem H1.2: Universal Gauge-Independent Monotone Formula Instability

**Theorem H1.2.** For every admissible gate in `SU(2)`, every choice of centralizer gauge `(P, Q)`, and every covector `z_vec in R^3`:

```text
||U^T z_vec|| + ||V^T z_vec|| >= ||z_vec|| / cos(theta / 2) >= ||z_vec|| / cos(theta_+ / 2),
```

with exact equality at `z_vec = R_{ba} A` and `z_vec = R_{ba} B`. Whenever `z_vec != 0`, the strict lower bound holds:

```text
||U^T z_vec|| + ||V^T z_vec|| > (1038449 / 1000000) ||z_vec||.
```

**Proof.** Set `y = R_{ba}^{-1} z_vec` so `||y|| = ||z_vec||`. By `SO(3)` orthogonality of `R_P, R_Q, R_a, R_b`, we have `||U^T z_vec|| = ||(R_b - I) y|| = 2 s ||B x y||` and `||V^T z_vec|| = ||(R_a - I) y|| = 2 s ||A x y||`. Because `||B x y|| = ||y|| sin(delta_B)` and `||A x y|| = ||y|| sin(delta_A)` where `delta_A, delta_B in [0, pi/2]` are the acute line angles from `y` to `A` and `B`, the spherical triangle inequality gives `delta_A + delta_B >= min(psi, pi - psi)`. Concavity of sine on `[0, pi/2]` gives `sin(delta_A) + sin(delta_B) >= sin(psi) = e`.

Equivalently, in pure polynomial form (zero trig functions): writing `a_1 = A . y`, `b_1 = B . y`, `X = ||y||^2 - a_1^2`, `Y = ||y||^2 - b_1^2`, and `E^2 = e^2 ||y||^2`, the Gram determinant inequality `e^2 ||y||^2 >= a_1^2 + b_1^2 - 2 d a_1 b_1` implies `X + Y >= E^2` or `4 X Y >= (E^2 - X - Y)^2`, proving `(||A x y|| + ||B x y||)^2 >= e^2 ||y||^2`. Multiplying by `4 s^2` and substituting closure `4 s^2 e^2 = 2 / (1 + c) = 1 / cos^2(theta / 2)` yields the non-strict inequality for all `z_vec` and the strict rational bound whenever `z_vec != 0` because `2 / (1 + c_+) > (1038449 / 1000000)^2`.

Every complete depth-`D` monotone `AND` tree on all-TRUE inputs (even with varying conjugacy classes and gauges at every node) therefore amplifies worst-case independent leaf perturbations of size `eps` by at least `(1 / cos(theta_+ / 2))^D > (1.038449)^D`. Because componentwise commutators in `Spin(4) = SU(2)_L x SU(2)_R` split as `U_L (+) U_R`, `V_L (+) V_R`, every nontrivial factor obeys the identical bound (on any factor encoded as `+I`, both transpose images vanish). QED.

## 4. Theorem H1.3: Four-Way Stability Separation

Naive intuition from Theorem H1.2 might suggest that the single-path joint spectral radius `rho_*(U, V)` must exceed `1`. We prove this fails, establishing a sharp four-way separation between tree stability, quadratic Lyapunov stability, and fan-out stability.

### 4.1 Canonical Rank-2 Factorization

Up to simultaneous orthogonal similarity (`F = Z R_a(-theta / 2) R_b^{-1}`), set `h = c/(1 + c)`, `r = sqrt(1 - h^2)`, `j = d sqrt(2 (1 - c))`, `f = c sqrt(2 / (1 + c))`, and

```text
Z = [[0, -f/r, j/r], [r, h j/r, h f/r], [-h, j, f]] in SO(3).
```

With vectors `p = 2 s Z (-c e, c^2 d + s^2, c s (d - 1))^T`, `q = 2 s Z (-s e, s c (d - 1), s^2 d + c^2)^T`, `v = 2 s Z (0, -1, 0)^T`, `w = 2 s Z (0, 0, 1)^T`, and `2 x 3` rows `L_0(t) = [[cos t, -sin t, 0], [d sin t, d cos t, e]]`, `L_1(u) = [[cos u, -sin u, 0], [-d sin u, -d cos u, e]]`, every gate takes the exact rank-2 form `U = E_0 L_0(t)` and `V = E_1 L_1(u)` (`E_0 = [p, q]`, `E_1 = [v, w]`). Likewise `K = E_K L_0(t)` and `L = E_L L_1(u)` via `p_K = 2 s Z (-c e, c^2 d - s^2, -c s (d + 1))^T`, `q_K = 2 s Z (-s e, c s (d + 1), c^2 - s^2 d)^T`, and `v_L, w_L = Z Ad(c, -s d, -s c e, s^2 e)(v_pre, w_pre)`.

### 4.2 Theorem H1.3a: Contracting Trees vs Common Quadratic Obstruction

**Theorem H1.3a.** Single-path tree JSR `rho_*(U, V)` can contract strictly below `1`, even while admitting no common quadratic Lyapunov norm below `109/100`:

1. **Endpoint `c = c_+`, `d = 0`:** Choosing the common kernel vector leaves `z^perp` invariant with rank-1 couplings `< 0.83`, giving exact `rho_*(U, V) = rho_*(K, L) = 2 c_+ / (1 + c_+) < 922/1000 < 1`.
2. **Acute `C10+` positive branch (`c = phi / 2`, `d = +1 / sqrt(5)`, `tan(t/2) = -72729/100000`, `tan(u/2) = 324227/1000000`):** Every matrix entry lies in the single degree-4 number field `Q(s_5)` (`s_5 = sin(pi/5)`, `16 s_5^4 - 20 s_5^2 + 5 = 0`, `sqrt(5) = 5 - 8 s_5^2`).
   - **Exact invariant polygon (`rho_*(U, V) < 99999/100000`):** Setting `W_{ij} = (100000/99998) L_i E_j`, `q_k = W_{11}^k (1, 0)^T`, `a_k = W_{01} q_k`, and `b = W_{10} a_{14}`, the centrally symmetric polygons `P_0` (`10` vertices) and `P_1` (`34` vertices) are strictly convex with the origin in their interior, and all `1,936` exact oriented half-plane determinants in `Q(s_5)` verify `L_i E_j P_j subset int((99999/100000) P_i)` (`i, j in {0, 1}`).
   - **Exact quadratic Lyapunov obstruction (`> 109/100`):** For integer matrices `A = [[0,0,2],[1,4,6],[18,48,33]]` and `B = [[-47,48,3],[11,-19,0],[31,14,-7]]` with `X = A A^T`, `Y = B B^T`, all three leading principal minors of `U X U^T + V Y V^T - (109/100)^2 (X + Y)` are strictly positive in `Q(s_5)`. Multiplying any quadratic inequality `U^T H U <= lam^2 H`, `V^T H V <= lam^2 H` by `X, Y` and taking traces proves `inf_{H > 0} max(||U||_H, ||V||_H) > 109/100`.
3. **Acute `C10+` negative branch (`d = -1 / sqrt(5)`, `tan(t/2) = 1/2`, `tan(u/2) = -2`):** `U` and `V` share the exact kernel `(4 e / 5, 3 e / 5, -d)^T`. On the orthonormal quotient `J = [[4d/5, 3d/5, e], [3/5, -4/5, 0]]` with `B = [[10, 2], [0, 3]]`, exact `Q(s_5)` Sylvester minors confirm `(95/100)^2 B^T B - M^T B^T B M > 0` for both `M = J U J^T` and `M = J V J^T`, proving `rho_*(U, V) < 95/100`.

### 4.3 Theorem H1.3b: Universal Period-2 Fan-Out & Five-Corner Obstruction

**Theorem H1.3b.** For every admissible `(c, +-d, t, u)` across `SU(2)` and every nontrivial factor of `Spin(4)`:

```text
max{ rho(U), rho(V), rho(S), sqrt(rho(U V)), sqrt(rho(U S)), sqrt(rho(V S)) } > 128/127,
max{ rho(U), rho(V), rho(S), rho(K), rho(L) } > 32/31.
```

**Proof (Zero-Float Dyadic Interval Cover).** Using the exact rank-2 factorization, the nonzero spectra of `U, V, U V, U S, V S, K, L` are exact `2 x 2` matrices (`L_0 E_0`, `L_1 E_1`, `L_0 E_1 L_1 E_0`, `(L_0 E_0)^2 + L_0 E_1 L_1 E_0`, `L_1 E_0 L_0 E_1 + (L_1 E_1)^2`, `L_0 E_K`, `L_1 E_L`), and `S = E_0 L_0 + E_1 L_1` is `3 x 3`.

Covering `c in [-26/64, 55/64] superset [c_-, c_+]` across both `+-d` branches and all four half-angle charts `x_t, x_u in [-1, 1]` with provably outward-rounded `__int128` arithmetic at scale `2^34` (`src/verify_h1_interval_cover.cpp`, zero floating-point operations) proves every admissible box violates a necessary closed-unit-disk Vieta or Schur-Cohn inequality.

Every `2 x 2` (`D = 0`) test checks `|E| <= 1, |T| <= 1 + E`. Every `3 x 3` test checks all five necessary closed-unit-disk inequalities for `X^3 - T X^2 + E X - D = (X - lambda_1)(X - lambda_2)(X - lambda_3)` with `|lambda_i| <= 1`:

```text
|D| <= 1,   |T| <= 3,   |E| <= 3,   |T + D| <= 1 + E,   |E - T D| <= 1 - D^2.
```

The elementary triangle bounds `|T| = |lambda_1 + lambda_2 + lambda_3| <= 3` and `|E| = |lambda_1 lambda_2 + lambda_2 lambda_3 + lambda_3 lambda_1| <= 3` are strictly necessary for all roots to lie in the closed unit disk and are needed to close the `32/31` cover. For example, `(T, E, D) = (10/3, 10/3, 1)` satisfies `|D| <= 1`, `|T + D| <= 1 + E`, and `|E - T D| <= 1 - D^2` yet has a real root exceeding `1`.

Inside Lean, `SpinorBarrington/IntervalSchur.lean` proves soundness of the three core Schur-Cohn inequalities `schurStable3` (`|D| <= 1, |T + D| <= 1 + E, |E - T D| <= 1 - D^2`) from `RootsInDisk`, together with counterexamples showing `schurStable3` is not sufficient (`(T, E, D) = (5, 5, 1)`) and that rank-2 tests require `D = 0`. The C++20 cover adds the two elementary Vieta bounds `|T| <= 3` and `|E| <= 3`.

The exact counts are `4,251,259` boxes (`max_depth = 24`, `0` unresolved) for the 6-word `128/127` cover and `8,863,586` boxes (`max_depth = 25`, `0` unresolved) for the 5-corner `32/31` cover. Consequently, no single-commutator gate can simultaneously stabilize both single-wire paths and fan-out-2 diagonals, nor all five active corners of `{I, g}^2`. QED.

## 5. Theorem H1.4: Depth-2 Refresh Impossibility and Exact Depth-3 Nilpotent Refresh

**Theorem H1.4.**
1. **Universal depth-2 impossibility:** For every admissible gate and gauge in `SU(2)`, `rank(S) >= 2` and `S^2 != 0`. No 1-step or 2-step self-composition `f^2` (`f(x) = Phi(x, x)`) can ever annihilate first-order error at `g`.
2. **Exact depth-3 nilpotent attainment:** At `c = 0`, `g = k`, `A = (cos(-67.5 deg), sin(-67.5 deg), 0)`, `B = (cos(67.5 deg), sin(67.5 deg), 0)`, the orthogonal gauges `R_P = [dir(-157.5 deg), -k, A]` and `R_Q = [dir(-22.5 deg), -k, B]` over `Q(s_8) = Q[s]/(s^4 - 4 s^2 + 2)` (`s_8 = sqrt(2 + sqrt(2))`) satisfy `S^2 != 0` and `S^3 = 0` identically. Hence `D(f^3)(I) = D(f^3)(g) = 0`, providing exact quadratic self-healing (`O(eps^2)`) with zero threshold refresh.
3. **Endpoint divergence:** At both window endpoints `c_-, c_+`, `z` is a gauge-independent left eigenvector of `S` with eigenvalue `4 c / (1 + c)` (`< -27/10` at `c_-`, `> +18/10` at `c_+`). Combined with interior contracting witnesses (such as `c = 0` with `S^3 = 0` and Hurwitz `c = 1/2` with `rho(S) = 1/phi`), this proves the diagonal contraction set `{c in (c_-, c_+) : min rho(S) < 1}` is a nonempty interior subset bounded away from both endpoints `c_-` and `c_+`.

**Proof.** Let `n_u = R_{ba} B` (normal to `im(U)`) and `n_v = R_{ba} A = R_b A` (normal to `im(V)`), with `n_u . n_v = d in (-1, 1)` and `z_2 = (n_u x n_v) / e`. Suppose for contradiction that `rank(S) <= 1`, so `adj(S) = 0` and `(S^T u) x (S^T v) = adj(S) (u x v) = 0` for all `u, v in R^3`.

Taking `u = n_v` and `v = n_u` shows `S^T n_v` and `S^T n_u` are parallel. Taking the vector triple product with `z` and substituting the gauge-independent identities `n_u . S z = +1/(1 + c)` and `n_v . S z = -1/(1 + c)` forces `S^T n_v = -S^T n_u` (equivalently `U^T n_v = -V^T n_u`), with squared norm `||S^T n_v||^2 = 2/(1 + c) > 0`.

Next put `t = S^T z_2` and `p_1 = S^T n_v`. By `adj(S) = 0`, `t x p_1 = 0`, so `t` is parallel to `p_1`. Using `U^T n_v = -V^T n_u` together with `SO(3)` orthogonality of `R_P, R_Q` and the identities `((R_b - I)(A x B)) . ((R_b - I) A) = 0` and `((R_a - I)(A x B)) . ((R_a - I) B) = 0` yields `t . p_1 = 0`, so `t` is also orthogonal to `p_1`. Because `||p_1||^2 = 2/(1 + c) > 0`, this forces `t = S^T z_2 = 0` (`U^T z_2 = -V^T z_2`), repairing the parallel-vs-kernel step (`IsGate.ker_step` in Lean). Comparing the 3D cross products `(U^T n_v) x (U^T z_2) = +4 s^2 e R_P^T B` (right-handed) and `(-V^T n_u) x (-V^T z_2) = -4 s^2 e R_Q^T A` (left-handed) forces `R_P^T B = -R_Q^T A`. Taking inner products with `z` yields `d = -d`, hence `d = 0` (`c in {c_-, c_+}`). At `d = 0`, `{n_u, n_v, z_2}` is orthonormal with `z . n_u = h`, `z . n_v = -h`, and `z . S z = 4 h`, giving

```text
(z . z_2)(z_2 . S z) = 4 h - 2 h / (1 + c) = 2 c (1 + 2 c) / (1 + c)^2 != 0
```

because `1 + 2 c > 0` and `c != 0` at both `c_-` and `c_+`. Thus `S^T z_2 != 0`, a contradiction. Therefore `rank(S) >= 2`, and by Sylvester's rank inequality `rank(S^2) >= 2 rank(S) - 3 >= 1`, so `S^2 != 0`. Exact `Q(s_8)` matrix arithmetic (and `Quartic` in Lean) verifies `R_P^T R_P = R_Q^T R_Q = I`, `det R_P = det R_Q = 1`, `S^2 != 0`, and `S^3 = 0` for the depth-3 witness. QED.

## 6. Theorem H1.5: Complete Discrete `2I = SL(2, 5)` Stability Dichotomy

**Theorem H1.5.** Across all discrete conjugator pairs `(P, Q) in 2I x 2I` (equivalently `A_5 x A_5` up to the 4-fold central lift `(+-P, +-Q)`):

1. **`C10+` (`Track S119` class, `250` projective / `1,000` spinor gates, `45` distinct characteristic polynomials):** Every single gate is unstable (`0/250` satisfy `rho(S) <= 1`). The `Track S119` witness has exact characteristic polynomial `(X - phi)(X^2 - (sqrt(5) - 1) X + 3 - sqrt(5))` with dominant root `phi`.
2. **Hurwitz `ord 6` (`g = (1, -1, -1, -1)/2`, `54` projective / `216` spinor gates, `16` distinct characteristic polynomials):** Exactly `3` projective (`12` spinor) gates are strictly contracting, all achieving the exact reciprocal golden characteristic polynomial `X^2(X + 1/phi)` (`rho(S) = 1/phi`). Explicit witness: `P = (-1/phi, 0, 1, phi)/2`, `Q = (1, 1, -1, 1)/2`.
3. **`C10-` (`250` projective / `1,000` spinor gates, `45` distinct characteristic polynomials):** Exactly `5` projective (`20` spinor) gates achieve `X^2(X + 1/phi)`.
4. **Universal `ord 6` single-wire obstruction:** For all `54/54` projective (`216/216` spinor) discrete `ord 6` gates, both quadratic coefficients `E(U)` and `E(V)` (products of the two generically nonzero eigenvalues of `U` and `V`) lie in `{-1, +1, -sqrt(5), +sqrt(5)}`, forcing `rho(U) >= 1` and `rho(V) >= 1` for every discrete `ord 6` gate.

**Proof.** Exact exhaustive enumeration over `Q(sqrt(5))` in `src/verify_h1_stability.py` (and pure-`Init` Lean `v4.36.0`) checks every conjugator pair against the exact Schur-Cohn criterion over `Q(sqrt(5))` with integer-squaring sign decisions. QED.

## 7. Prior-Art Positioning and Exact Proof-Engine Coverage

This study separates classical `N0` baselines, `N1` adaptations, and new `N2` results. Under `N0` baselines, we cite Barrington (1989) for width-5 non-solvable branching programs, Boneh (2013) for conjugate-commutator criteria, Ablayev, Moore, and Pollett (`arXiv:quant-ph/0201139`, 2002) for `2I subset SU(2)` quantum branching programs, and Dawson and Nielsen (`arXiv:quant-ph/0505030`, 2005) for Solovay-Kitaev commutator constructions.

For classical `SL(2)` and `SU(2)` trace and commutator geometry (`N0` / `N1`), we cite Fricke, Klein, and Vogt (classical trace identities), Gotô (1949), and Goldman (`arXiv:0901.1404`). For invariant polytope JSR methods and noisy Boolean formula bounds (`N0`), we cite Guglielmi and Protasov (`arXiv:1502.01192`), Pippenger (1988), and Evans and Schulman (1999).

The exact certification boundary across our three Part E verification engines and the separated Part I empirical companion is tabulated below:

| Component | Pure-`Init` Lean `v4.36.0` (`[]` axioms) | Zero-Float C++20 (`__int128`, `2^34`) | Exact Stdlib Python (`Q`, `Q(sqrt(5))`, `Q(s_5)`, `Q(s_8)`) |
|---|---|---|---|
| **H1.1 & H1.2** | Closure, Cayley, brackets, Lipschitz, `2I` classes, root-free & quaternion formula bound | Not required | Rational brackets, Cayley, `SU(n)` grid, exact attainment & `1038449/1000000` |
| **H1.3a** | `C10+` neg-branch word bound (`||w x||^2 <= 105 (93/100)^(2 n) ||x||^2` for words of length `n + 1`, plus `19/20` Sylvester) and pos-branch quadratic obstruction (`> 109/100`) | Not required | `c_+` endpoint JSR `< 922/1000`, `1,936`-check `Q(s_5)` polygon `< 99999/100000`, `> 109/100` dual, `< 95/100` neg branch |
| **H1.3b** | Ordered-ring dyadic interval arithmetic and `RootsInDisk -> schurStable3 / ivSchurReject` soundness (`|D|<=1, |T+D|<=1+E, |E-TD|<=1-D^2`) | Complete canonical rank-2 covers across all 5 closed-disk tests (`|D|<=1, |T|<=3, |E|<=3, |T+D|<=1+E, |E-TD|<=1-D^2`): `4,251,259` & `8,863,586` boxes (`0` unresolved) | Strict receipt verification & `counterfactual-harness` integration |
| **H1.4** | Universal `rank(S) >= 2` / `S^2 != 0` (`IsGate.ker_step`), endpoint left-eigenvector, and exact `Quartic` `S^3 = 0, S^2 != 0` witness | Not required | Endpoint identity checks and exact `Q(s_8)` `S^3 = 0, S^2 != 0` verification |
| **H1.5** | Complete `2I` enumeration (`ord 6`, `C10+`, `C10-`), `C10+` radius `129/100` transport, `ord 6` single-wire bound | Not required | Full `Q(sqrt(5))` enumeration, `E(U)` & `E(V)` on `54/54` `ord 6` gates, `S119` root `phi`, `12/12` vendored `counterfactual-harness` |

Four explicit scope limits apply:
1. **Exact Part E vs empirical Part I:** Lean counts distinguish `590` handwritten `theorem` declarations in the `6` proof modules, `667` theorem-kind entries (`610` non-projection theorems + `57` theorem projections) inside the `716`-line `VerifyAxioms.lean` receipt, `149` verbatim signatures in `CheckSignatures.lean`, and `3,059` total kernel-audited constants (`3,017` fresh-replay-eligible + `3` `ctorIdx._impl` + `39` `_unsafe_rec`, all literally `[]` axioms). The empirical FP32 demo (`src/run_h1_fp32_demo.py`, `data/h1_part_i_fp32_demo.json`) is strictly isolated as `oracle_class = fp32_numerical`.
2. **Real-analysis bridges outside Lean:** Lean theorems are proved over ordered commutative rings (`ORing K`, with `Int`, `Z[sqrt(5)]`, `Z[phi]` verified instances) without constructing `R`. Applying `RootsInDisk` to real matrices invokes the standard fact that every real cubic factors into three real roots or one real root and a complex conjugate pair (over `Int` alone, `X^3 - 2` has no integer real root). Local `O(eps^2)` contraction of `f^3` from `D(f^3)(g) = 0` invokes standard smoothness on `SU(2)`.
3. **Killed alternative portals:** Two-sided `SO(4)` Clifford-Hopf torus factorization (`SiliSphere-2.0`), `H_256 x bent4` warp coherence, Gegenbauer/Mobius boosts, Construction-A `[16, 11, 4]` lattices, and our initial naive universal pathwise-JSR-`>1` conjecture were falsified or reduced to classical baselines and excluded.
4. **Tree vs fan-out:** Contracting single-path JSR (`rho_*(U, V) < 1`) bounds one perturbed leaf along selectable paths, whereas Theorem H1.2 bounds aggregate amplification from independent perturbations on all leaves.
