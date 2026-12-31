# Higher-rank Spinor-Barrington commutator stability: theorems and proofs

This file states and proves four theorems about how small errors move through a commutator gate that reproduces its own input. The gates live in the matrix groups `SU(n)`. Section 5 says which program checks which step, and which steps are written proofs only.

Every claim carries one of three labels. *Exact* means exact arithmetic or a kernel proof. *Enclosure* means outward-rounded integer intervals. *Written* means a proof on this page that no program checks in full.

## 0. Setup

Fix `g` in `SU(n)` with `g != I`. A **gate** is a pair `P, Q` in `SU(n)` such that `a = P g P^-1` and `b = Q g Q^-1` satisfy `a b a^-1 b^-1 = g`. So the commutator of two conjugates of `g` is `g` again. We also say the gate is **closed**.

Replace `g` by a nearby input and take the commutator again. To first order the error moves by a linear map `S = U + V` on the Lie algebra `su(n)`. Here `U` is the response through `a` and `V` is the response through `b`:

```text
U = Ad(b a b^-1 P) - Ad(b a P)        V = Ad(b a Q) - Ad(b Q)
```

The gate **contracts** when the spectral radius `rho(S)` is below one. Its **refresh index** is the least `k` with `S^k = 0`, when such a `k` exists. The gate is **irreducible** when `a` and `b` have no common invariant subspace.

Write `T_x = I - Ad(x^-1)` and `W = P Q^-1`, so `b = W^-1 a W`. A **swap gate** is a gate with `W^2` central. The gauge freedom replaces `P` and `Q` by `P k` and `Q l` with `k, l` commuting with `g`.

**Sign and frame.** In `SU(2)` write `c = cos(theta)` for the half-angle scalar of `g`, `s = sin(theta) > 0`, and `d` for the dot product of the two rotation axes. The gauge angles are `t` for the first input and `u` for the second.

## 1. Theorem H2.1: the SU(2) picture

**Statement.** A closed `SU(2)` gate exists exactly when `2 (1 - c)(1 + c)^2 >= 1`, with `2 (1 - c)(1 + c)^2 (1 - d^2) = 1`. Call this interval `[c_-, c_+]`. On it the following three claims hold.

(a) `det S = (8 c s / (1 + c)) sin(t - u)`.

(b) For `c != 0`, `S^3 = 0` holds for some gauge exactly when `c` is one of four roots of the irreducible polynomial below, on the stated branch. The gauge is then unique and has `u = t + pi`. At `c = 0` there are four gauges on each branch. This gives 12 nilpotent gates up to conjugacy, all of index 3.

Here a gauge means the pair of rotations `(Ad P, Ad Q)` in `SO(3) x SO(3)`, since `S` depends on nothing else. The count is therefore one modulo the centre of `SU(2)`. A gauge has four lifts `(P, Q)` to `SU(2) x SU(2)`, because the two signs are free. No conjugation identifies two lifts. It would have to fix both nonparallel axes, and only the identity rotation does.

```text
N_9(c) = 64 c^9 - 96 c^8 - 124 c^7 + 260 c^6 + 20 c^5 - 200 c^4 + 44 c^3 + 28 c^2 - 3 c - 1
```

| Root of `N_9` | Bracket in thousandths | Sign of `d` |
|---|---|---|
| `-0.2707591...` | `(-271, -270)` | plus |
| `-0.1832136...` | `(-184, -183)` | minus |
| `0.2523206...` | `(252, 253)` | minus |
| `0.6084997...` | `(608, 609)` | plus |

(c) On each branch, some gauge has `rho(S) < 1` exactly on one open interval. Its ends are roots of two irreducible polynomials of degree 37, listed in `data/h2_deg37_polys.json`.

| Branch | Left end, where `chi_S = (X + 1)^3` | Right end, where `chi_S = (X - 1)^3` |
|---|---|---|
| plus | `-0.382754379193009...` (`j = -12542`) | `0.844740811832850...` (`j = 27680`) |
| minus | `-0.354737618450089...` (`j = -11624`) | `0.617381814558189...` (`j = 20230`) |

Each end is the only root of its polynomial between `(j - 1)/32768` and `(j + 1)/32768`. Decimals are rounded.

### 1.1 Proof of (a) and (b)

Put the two axes in a plane with half-angle coordinates `(P, Q)`, so `d = P^2 - Q^2`. Multiply out `U` and `V` as rotation matrices. Reduce with `c^2 + s^2 = 1`, `P^2 + Q^2 = 1` and closure. This gives closed forms for trace, second symmetric function and determinant, each linear in the gauge vectors apart from one bilinear term.

If `S^3 = 0` then `det S = 0`. For `c != 0` this forces `u = t` or `u = t + pi`. In the first case the trace and second function have parallel coefficient rows, and they cannot vanish together.

In the second case, write `T` and `E` for trace and second function. Then `E` is a nonzero multiple of `s cos t - c sin t`. On the unit circle `E = 0` leaves two points, `(cos t, sin t) = r (c, s)` with `r = 1` or `r = -1`. There the trace is

```text
T = 4 c / (1 + c) + 4 r Q s (1 - c) d (2 (1 + c) d + 1 + 2 c)
```

So `T = 0` can hold for at most one sign `r`, and it need not hold for either. At both ends of the closure window `d = 0`, so `T = 4 c / (1 + c)`, which is not zero. The two equations then have no common solution.

Lean proves the exact criterion for unit vectors. Both equations hold if and only if `c sin t = s cos t`, `cos t = Q s G` and `A(c) d + B(c) = 0`. Here `G = (1 + d)(2 c^3 - 2 c - 1) + c^2 (d + 2)`. The coefficients are `A = [1, 2, -3, -4, 2, 2]` and `B = [1, 2, -9, 0, 6, -2]`, constant term first.

Squaring the last relation and using closure for `d^2` gives `N_9(c) = 0`. The sign of `d` on each bracket follows from the signs of `A` and `B`.

At `c = 0` the determinant vanishes for every gauge. The cube vanishes on two families. The first has equal gauges at `t = +-pi/2`. The second turns the gauge by the angle with cosine `d` and sine `s d` and puts it on one line. Each family gives two gauges on each branch.

An operator on a space of dimension 3 with `S^3 = 0` and rank at least 2 has index exactly 3. The rank bound for `SU(2)` gates is Theorem H1.4 of Track H1, cited in section 6.

### 1.2 Proof of (c)

Write `chi_S = X^3 - T X^2 + E X - D`. For `|D| < 1` the Schur test says all roots lie inside the unit disc exactly when `E > T + D - 1`, `E > -T - D - 1` and `E < 1 + D T - D^2`. For fixed `D` this is an open triangle in the `(T, E)` plane.

For fixed `t - u` the point `(T, E)` runs over an ellipse as `u` turns. Pull the three corners of the triangle back through the ellipse map and record the six pairwise products minus the squared determinant. If all six are positive the ellipse misses the closed triangle. If two corner entries have opposite signs, the ellipse meets the open triangle.

At an end of the interval the ellipse touches a corner of the triangle with `D = -1` or `D = 1`. The product of the active entry over all sign choices is an explicit nonzero factor times a degree-37 polynomial in `c`. The exact Python oracle proves this identity, the irreducibility of both polynomials, and that each has one root in each bracket given by `j`.

The C++20 program covers the rest. It proves a sign change across each bracket, a contracting gauge between the brackets, and no contracting gauge outside them. The plus branch needs 1,972 cells and the minus branch 18,470. No cell is left undecided. The reduction from the theorem to these cells is written, as given above.

## 2. Theorem H2.2: a universal norm bound and its limit

**Statement.** Let `theta_+` be the angle with `cos(theta_+) = c_+`. For every gate in `SU(n)` with `n >= 2`, `||U|| = ||V|| = diam spec(g) >= sec(theta_+/2) > 1038449/1000000` in operator norm. Equality holds at the `SU(2)` end `c_+`. It never holds for an irreducible gate with `n > 2`.

The matching pointwise bound from `SU(2)` fails in `SU(3)`. There are irreducible gates and unit vectors `Z` with `||U^T Z|| + ||V^T Z|| = 4 sqrt(3) |c| sqrt(1 - c^2)`. At `c = 1/8` each squared term is `189/1024`, the sum of squares is `189/512`, and the sum of norms is `sqrt(189)/16 < 1`. As `c` goes to 0 the sum goes to 0.

### 2.1 Proof of the bound

The map `X -> b X b^-1 - X` acts on matrix units by differences of eigenvalues of `b`. The other factors are unitary. So both norms equal the largest distance between two eigenvalues of `g`.

Let `phi` be the length of the shortest arc of the unit circle that contains the spectrum. If `phi >= pi`, the origin lies in the convex hull of the spectrum. Then two eigenvalues are opposite, or three form a triangle with an angular gap of at least 120 degrees. The largest distance is at least `sqrt(3)`.

If `phi < pi`, subtract from `a` and from `b` the midpoint of the chord of the arc. The remainders have norm `sin(phi/2)`. Hence `||g - I|| = ||a b - b a|| <= 2 sin^2(phi/2)`.

In the other direction, an arc centred at 1 that contains the spectrum has length at least `phi`. So some eigenvalue sits at angle at least `phi/2` from 1, and `||g - I|| >= 2 sin(phi/4)`. With `x = sin(phi/4)` the two estimates give `4 x (1 - x^2) >= 1`.

The least such `x` is `sin(theta_+/2)`, because `c = 1 - 2 x^2` turns the inequality into the `SU(2)` window. The distance `2 sin(phi/2)` satisfies `(2 sin(phi/2))^2 = 16 x^2 (1 - x^2)`. It increases with `x` on this range. At equality `16 x^2 (1 - x^2)^2 = 1`, which is the secant value.

### 2.2 Proof that equality fails for irreducible gates with n > 2

Suppose equality holds. Then the arc is centred at 1. Let `E` be the span of the two end eigenspaces of `g`, and let `E_a` and `E_b` be the same spaces for `a` and `b`. They have equal dimension.

Take `v` in `E` and set `w = a^-1 b^-1 v`. Equality in the commutator estimate forces both shifted factors to reach their norm on `w`. So `w` lies in both `E_a` and `E_b`. Counting dimensions gives `E_a = E_b`, and this space is invariant under `a` and `b`.

If the space is proper, the gate is reducible. If it is everything, `a` and `b` are linear in two orthogonal projections. Two projections always share an invariant subspace of dimension one or two. For `n > 2` the gate is again reducible.

### 2.3 Proof of the pointwise failure

Embed the `SU(2)` gate in `SU(3)` through the real rotation group `SO(3)`. Let `n` be the unit normal of the plane of the two axes and `H = i sqrt(3/2) (n n^T - I/3)`, a unit vector. Take `Z = Ad(ba) H`.

The orthogonal factors cancel in the two transposed maps. The norms that remain are `||Ad(b) H - H||` and `||Ad(a) H - H||`. Tilting `n` by an angle with sine `w` moves the matrix `diag(1, 1, -2)` by squared distance `18 w^2`, and that matrix has squared length 6. So each squared norm is `3 w^2 = 12 c^2 (1 - c^2)`.

For `c != 0` both rotations have three distinct eigenvalues. A common invariant line would give a shared real axis, which `|d| < 1` excludes. So the embedded gate is irreducible.

**The vector must be transported.** The first draft of this result used `H` itself. That vector does not work. At `c = 1/8` one of its squared norms is `8085/16384`, and the sum of norms is above one on both branches. The failure is kept as a fault test.

## 3. Theorem H2.3: three finite groups give no contracting gate

**Statement.** No gate with entries in `A_5`, in `PSL(2,7) = Sigma(168)` or in `3.A_6 = Sigma(1080)`, embedded irreducibly in `SU(3)`, contracts on all of `su(3)`. The table counts gates for one fixed `g` in each class.

| Group | Order of `g` | Gates for fixed `g` | Outcome on `su(3)` |
|---|---|---|---|
| `A_5` | 3, 5, 5 | 54, 250, 250 (7,080 in total) | radius at least `sqrt(3)` whenever spin one contracts |
| `PSL(2,7)` | 2, 3, 4 | 512, 108, 256 (27,552 in total) | 144 gates per involution have radius 1, all others at least `1001/1000` |
| `3.A_6` | 2, 3, 3, 5, 5 | 4,608, 4,374, 4,374, 9,000, 9,000 | 1,008 gates per involution have radius 1, all others at least `1001/1000` |

The reducible group `2I x U(1)` also fails. Every gate that contracts on the `so(3)` block has an unstable doublet block, whatever the central phase.

### 3.1 Proof

`S` is a signed sum of four group elements, so it has integer entries on any integral form. Suppose a monic polynomial with integer coefficients has all roots inside the open unit disc. The product of its nonzero roots is then a nonzero integer with modulus below one, unless there are none. So all roots are zero. An integral `S` contracts only if it is nilpotent.

The spin-one block of `A_5` and the block of `3.A_6` have entries in `Q(sqrt(5))`, and there the scan decides directly.

**A_5.** On `su(3)` the group acts as spin one plus spin two. There are two such embeddings, exchanged by `sqrt(5) -> -sqrt(5)`. The scan finds 120 gates that contract on spin one in each of the two embeddings, so 240 across both. Each has spin-two polynomial `X^3 (X^2 - X + 3)`, whose nonzero roots have squared modulus 3.

The spin-two part is the same for both embeddings. The scan finds 120 gates with spin-two polynomial `X^5`. In both embeddings each has spin-one polynomial `X (X^2 - 4)`, with a root of modulus 2.

**PSL(2,7).** No gate is nilpotent on the eight-dimensional representation. For each involution the 144 gates of radius one have the polynomials `X^2 (X^6 - 1)`, `X^2 (X^2 - 1)^3` and `X^2 (X^2 - 1)^2 (X^2 + 1)`, in counts 64, 64 and 16.

**3.A_6.** The program builds all 1,080 matrices with entries in `Z[phi, omega]`, where `phi^2 = phi + 1` and `omega^2 + omega + 1 = 0`. It scans the quotient of order 360. A Schur recursion with exact signs decides each characteristic polynomial.

**2I x U(1).** On the doublet block the operator has trace `tau` and determinant `D`. The Schur test needs `|tau - conj(tau) D| < 1 - |D|^2`. For unit phases `mu, nu` the two cases are below.

| Class of `g` | `tau` | `D` | Consequence |
|---|---|---|---|
| order 6 | `+-phi mu` | `mu^2 + nu^2` | the left side has modulus `phi > 1` |
| order 10 | `+-phi mu` | `phi^2 (mu^2 + nu^2)` | the left side has modulus at least `phi > 1` |

### 3.2 Scope of the group theorem

Blichfeldt classified the finite subgroups of `SU(3)` in 1917. Fairbairn, Fulton and Klink, and later Grimus and Ludl, listed them with generators. The table above covers the three named groups and their products with central cube roots of unity.

**What is not proved.** The other finite subgroups are not covered. They include the imprimitive families, the groups of order 108, 216 and 648, and subgroups that meet the named groups only up to the normalizer. We state no theorem for "every finite subgroup" here.

## 4. Theorem H2.4: how many refreshes SU(3) needs

**Statement.**

(a) For every gate in every `SU(n)`, `S = Ad(b a)(T_a Ad Q - T_b Ad P)`. So `rank S = rank(T_a - T_b Ad W)`.

(b) Gates in `SU(3)` with a repeated eigenvalue of `g` are half turns. Their least refresh index is exactly 4.

(c) Closed irreducible swap gates in `SU(3)` have `rank S = 4`, and their least refresh index is exactly 5.

(d) If `W` has two distinct eigenvalues and `W^2` is not scalar, an irreducible gate has `rank S >= 6`. If `W^2` is not scalar and permutes the eigenlines of `a`, it has `rank S >= 5`.

(e) There are irreducible gates of rank 5 with `W` a rotation by 60 degrees and `cos(theta) = (-1 +- 3 sqrt(5))/8`.

(f) The case where `W` has three distinct eigenvalues and `W^2` is not of the kinds above is open. The least index over all irreducible gates lies in `[2, 5]`, and the value 5 comes from a swap gate. For the open family alone only the lower bound 2 is proved.

### 4.1 Factorisation

`U = b a (b^-1 - 1) P = -b a T_b P`, reading each letter as its adjoint action. In the same way `V = b (a - 1) Q = b a (1 - a^-1) Q = b a T_a Q`. Adding the two gives (a). The identity uses only `a a^-1 = 1`, and Lean proves it over any associative ring.

### 4.2 Repeated spectrum: the witness

Lean and Python check one explicit gate over the field `Q(x)` with `x^4 = 4 x^2 - 2`, so `x = sqrt(2 + sqrt(2))`. Its conjugators have entries such as `x/2`. The file `lean/HigherRankBarrington/Depth.lean` clears denominators and works in `Z[x]`, with 4 times each conjugator and 16 times `S`.

The gate satisfies closure, `S^4 = 0` and `S^3 != 0`. The oracle finds that `S`, `S^2` and `S^3` have ranks 5, 3 and 1.

Moving `c` from 0 to `1/1000` gives an irreducible gate near this one. For it, integer intervals prove `||S^32|| < 10^-14` in Frobenius norm. So it contracts all eight dimensions of `su(3)`.

### 4.3 Repeated spectrum: three refreshes are not enough

If `g` has a repeated eigenvalue then `a` and `b` share an eigenline, and closure forces a half turn. Work with traceless Hermitian matrices. Let `a, b, g` fix the lines `A, B, w`, and let `L = w^perp`, the plane orthogonal to `w`. For a line `x` let `X(x)` be the four-dimensional space of Hermitian blocks between `x` and its complement, with orthogonal projection `Pi_x`.

With `x = P^-1 B` and `z = Q^-1 A` one gets `-S/2 = Ad(baP) Pi_x + Ad(bQ) Pi_z`. The two output spaces belong to distinct lines in `L` that are not orthogonal. They span dimension 7 and meet in dimension 1. Every output has zero `ww` entry.

**Lines x and z distinct, not orthogonal.** Then `rank S >= 6`. A cube-zero operator in dimension 8 has rank at most 5.

**Lines x and z orthogonal.** Then `rank S >= 5`. Cube zero would need Jordan type `(3, 3, 2)`, hence `ker S` inside `im S`. Both lines make angle `pi/4` with `w`, so `w` lies in their span. For a unit vector `r` orthogonal to both, `r r* - I/3` lies in `ker S` and has `ww` entry `-1/3`. That contradicts the zero entry.

**Lines x and z equal.** Factor `-S/2 = M Pi_x`. Write `x = (w + v)/sqrt(2)` and `y = (w - v)/sqrt(2)` with `v` a unit vector in `L`, and let `r` in `L` be orthogonal to `v`. On the `xy` slot of `X(x)` the map `M` sends the two basis elements to two blocks on `L`:

```text
H = [-1 1]      i J = i [0 -2]
    [ 1 1]              [2  0]
```

These satisfy `H^2 = 2 I`, `(iJ)^2 = 4 I` and `H (iJ) + (iJ) H = 0`. So `(e H + f iJ)^2 = (2 e^2 + 4 f^2) I` for real `e, f`, and every nonzero real combination is invertible on `L`.

On the `xr` slot `M` maps onto the blocks between `w` and one nonzero vector `m` of `L`. So `M` is injective, and `S^3 = 0` would force `R^2 = 0` for `R = Pi_x M` on the four-dimensional space `X(x)`.

The images of the `xy` slot stay independent after projection, since no invertible block on `L` that kills `w` can preserve `x`. So `rank R >= 2`, and `R^2 = 0` needs equality. The `xy` coordinate of each of these images is real.

If `v* m != 0`, the `xr` slot adds an output whose `xy` coordinate is not real. Then `rank R >= 3`. If `v* m = 0`, then `m` is parallel to `r` and `R` maps the `xr` slot onto itself without loss. Both cases contradict `R^2 = 0`, which proves (b).

### 4.4 Swap gates have rank four and nonzero square

Rescale so that `W = 2 w w* - I`. Then `T_b = W T_a W` gives `S = Ad(ba)(1 - Ad W) T_a Ad Q`. Let `k` and `p` be the `+1` and `-1` spaces of `Ad W`, each of dimension 4. The space `p` consists of the matrices `v w* + w v*` with `v` orthogonal to `w`.

Let `A` be the diagonal algebra of `a`. A nonzero diagonal element of `p` would have simple spectrum, and its kernel line would be a common eigenline of `a` and `b`. So `A` meets `p` only in zero. The image of `T_a` is the complement of `A`, of dimension 6, and it meets `k` in dimension `8 - 6 = 2`. So `(1 - Ad W) T_a` has rank 4 and image `p`. Hence `rank S = 4` and `im S = Ad(ba) p`. The factor `Ad(ba)` moves the image and does not change any rank.

**S^2 is not zero.** If it were, `(1 - Ad W) T_a Ad(Q)` would vanish on `Ad(ba) p`. So `T_a` would send the space `p' = Ad(Q b a) p`, which is of the same kind as `p`, into the part of `k` orthogonal to `A`. That part has dimension 2. Two commuting elements of `p'` are real multiples of each other. So `p'` meets `A` in dimension at most 1, and `T_a(p')` has dimension at least 3. That is a contradiction.

**Rank four occurs with rational data.** Take `cos(theta) = -3/5` and `|w|^2 = (25, 5, 2)/32`. Lean checks integer-scaled identities: `W^2 = I`, equal traces of `a b a^-1 b^-1` and `a`, and rank exactly 4. It also checks that `a` has three distinct eigenvalues and that `b` links its first eigenline to the other two.

**From these identities to a gate.** This step is a matrix-group argument on this page. A diagonal change of basis makes `a` and `W` unitary with determinant 1. A matrix in `SU(3)` has characteristic polynomial `X^3 - T X^2 + conj(T) X - 1` with `T` its trace. So equal traces make `a b a^-1 b^-1` conjugate to `a` by some unitary `P`. With `Q = W^-1 P` the gate is closed.

By the linking facts, a matrix that commutes with `a` and `b` is scalar. Lean proves this as the lemma `commutant_scalar`. The projection onto a common invariant subspace of a unitary pair commutes with both, so the pair is irreducible. Hence the guess that every irreducible gate has `rank S >= 5` is false.

**The square can have rank two.** Take `u = i`, `x = 1/4`, `y = (2 - sqrt(3))/4` and gauge phase `-pi/4`. Lean checks the scaled conjugacy relations `P g P^-1 = a` and `Q g Q^-1 = b`, the same linking facts, and `rank S^2 = 2`. The diagonal change of basis makes `a` and `W` unitary, and the projection argument above gives irreducibility.

The conjugators need one more step. In the new basis the rows of `P` are orthogonal, but their squared norms are 2, 2 and 16. Divide the third row by `2 sqrt(2)` and put `Q = W P`. Then both are multiples of unitary matrices, and they still conjugate `g` to `a` and to `b`, since `a` is diagonal.

The rescaling keeps both ranks. By the formula for `S` above, `rank S` does not depend on the conjugators, and `rank S^2` depends on them only through the space `Ad(Q b a) p`. That space is fixed by the vector `Q b a w` and the row `w* (Q b a)^-1`. The vector `P b a w` and the row `w* (P b a)^-1` both have third entry 0, so dividing the third row changes neither. This gives a closed irreducible gate in `SU(3)` with `rank S^2 = 2`. So the guess `rank S^2 >= 3` is false too.

### 4.5 Swap gates: four refreshes are not enough

Write `a = diag(u, 1/u, 1)` with `u = e^{i theta}` and `C = cos(theta)`. Write `(x, y, z)` for the squared entries of `w`, with `s = x + y` and `q = x y`. Closure is the single equation

```text
(1 - C) [ 8 s (1 - s)(1 - 2 s)^2 + 128 (1 + C) s^2 q - 64 (1 + C)(3 - C) s q
          + 32 (1 + C)(3 - C) q - 128 (1 + C)^2 q^2 ] = 1
```

**Reduction to rank two.** By 4.4, `Ad(ba)^-1 S Ad(ba)` has image `p`. Let `L` be its restriction to `p`. Then `rank S^{j+1} = rank L^j`. If `S^4 = 0` then `L^3 = 0`. A cube-zero operator in dimension 4 has rank at most 2. So it is enough to study gates with `rank L <= 2` and show that trace and second coefficient of `L` never vanish together.

**The gauge vector.** After a diagonal change of basis the entries `w_j` of `w` are positive. Put `h = b a w`. From `b = W a W` one gets `g h = W h` and `W g W = g^-1`. So `W` swaps the eigenlines of `g` for `u` and `1/u` and preserves the third. Its trace is `-1`, so it acts as `-1` on the third.

Comparing components in `g h = W h` shows that `h` has no third component and that the other two have equal size. Thus `P h = r` with `r = (1, e^{i psi}, 0)/sqrt(2)` up to phase. Since `Q = W P` up to a central factor, `Q b a w = v` with `v = W r`.

**From rank to four equations.** Let `p_v` be the space of matrices `n v* + v n*` with `n` orthogonal to `v`. By the last formula `rank L = 4 - dim{Y in p_v : T_a Y in k}`. If no entry of `v` is zero, `p_v` has no nonzero diagonal element, so `T_a` is injective on it.

Let `k_0` be the zero-diagonal Hermitian matrices that commute with `W`, a space of dimension 2 by 4.4. Then `rank L >= 2`, with equality exactly when `T_a(p_v)` contains `k_0`. Let `R` invert `T_a` on zero-diagonal matrices. The condition says that `R E` lies in `p_v + A` for each `E` in `k_0`, with `A` now all real diagonal matrices.

The orthogonal complement of `p_v + A` is the space `k_v` of zero-diagonal Hermitian matrices with eigenvector `v`. It also has dimension 2. So `rank L = 2` holds exactly when `tr(F R E) = 0` for two basis elements `E` of `k_0` and two basis elements `F` of `k_v`. These are four real equations.

A basis is explicit. For `k_0` the entries at `(j, k)`, with `l` the third index and `(j, k, l)` cyclic, are `(1 - 2 w_l^2)/(2 w_j w_k)` and `i w_l`. For `k_v` replace `w` by the sizes `|v_j|` and multiply by the phase of `v_j conj(v_k)`. On the entry `(j, k)` the map `R` is multiplication by `(1 + i cot((theta_k - theta_j)/2))/2`, where `a = diag(e^{i theta_j})`.

Write `X_l = w_l^2`, `P_l = |v_l|^2` and `Z_l = w_j w_k conj(v_j) v_k (1 + i cot((theta_k - theta_j)/2))`. After clearing positive factors the four equations are

```text
sum P_l X_l Re Z_l = 0        sum P_l X_l (1 - 2 X_l)(1 - 2 P_l) Re Z_l = 0
sum P_l X_l (1 - 2 X_l) Im Z_l = 0        sum P_l X_l (1 - 2 P_l) Im Z_l = 0
```

**Elimination.** Put `m + i n = sqrt(q) e^{i psi}`, `A = s + 2 m` and `t = cot(theta/2)`. From here on `A` is this number. The four equations become polynomial in `A, s, q, n t, n/t, 1/t^2`. The oracle starts from them.

It eliminates with exact polynomials. It treats the special strata `s = 1/2`, `A = 1/2` and `x = y` apart. One curve is left: `A = 1/2` and `4 n t = 2 s - 1`. On this curve closure gives a rational parameter `d` with `-3/2 < d < 1/2`:

```text
b = 1 - 2 s = 1 / (2 d (2 d + 3))      C = 1 - 2 d^2 (2 d + 3)      q = b^2 / (8 (1 + C))
```

**Zero entries of v.** If the third entry vanishes, then `x = y`, the phase is `-1`, and `C = 1/s - 2`. Closure becomes `f_5(s) = 0`. If one of the first two vanishes, a reality argument leaves only two isolated points, given below.

```text
f_5(s) = 216 s^5 - 648 s^4 + 744 s^3 - 400 s^2 + 97 s - 8
```

The reality argument runs as follows. Rank at most two would need the ratio of two entries of a preimage to be real. That ratio is a nonzero real multiple of `1/(1 + 1/u)`, which is not real. The argument needs the two nonzero entries of `v` to have different sizes.

If the sizes agree, or two entries vanish, then `(x, y)` is `(1/6, 2/3)` or `(1/4, 1/4)`. At these points the oracle finds that the three-row minors have greatest common divisor `u^3` and `u^4`. So some minor is nonzero and the rank is above two.

**The last gauge on the curve.** The remaining gauge is one phase `lambda`. Trace and second coefficient, times `lambda`, are quadratics in `lambda`. Their Sylvester determinant is

```text
(4 d^2 + 6 d + 1)^2 f_12(d) f_13(d) / ((2 d + 3)^2 (d + 1)^3)
f_12 = [4096, 25600, 61440, 66304, 20736, -18176, -14336, -160, 1920, 224, -72, -7, 4]
f_13 = [2048, 15360, 47104, 73984, 57984, 11712, -13856, -8864, -512, 672, 98, 8, 9, 4]
```

with leading coefficients first. The quadratic factor would make the third weight `z` zero. Lean proves that `f_13` has no root for `-3/2 < d < 1/2`, and that every root of `f_12` there lies in `(-1.14, -1.13)`. On that bracket

```text
(x - y)^2 = (4 d^2 + 2 d - 1)(4 d^3 + 10 d^2 + 3 d - 4) / (16 d (2 d - 1)(2 d + 3)(d + 1)^2) < 0
```

so no real weights exist.

**The last gauge on the quintic.** There the determinant is `-1/288` times the quartic below. An integer identity shows that this quartic and `f_5` have no common root. This proves `S^4 != 0` for every closed irreducible swap gate.

```text
5760371736 s^4 - 16327627656 s^3 + 17141405032 s^2 - 7835725264 s + 1293586841
```

### 4.6 Swap gates: five refreshes are enough

The unknowns are `theta`, `x`, `y` and two gauge phases. The five equations are `tr g = tr a` and `tr S^k = 0` for `k = 1, 2, 3, 4`. Rank four and vanishing power sums force `S^5 = 0`.

The oracle runs a Krawczyk test. This test encloses the image of a small box under a Newton-type map. If the image lies inside the box, the box holds exactly one solution. All numbers are integers over `2^320` with outward rounding.

The box has radius `10^-45` around `(theta, x, y) = (1.6781655011..., 0.5189456606..., 0.3503907098...)`. The contraction factor is below `10^-36`. In the box some entry of `S^4` has modulus at least `3.552`, and all three weights are positive. So this gate is closed and irreducible, with `S^5 = 0` and `S^4 != 0`. Together with 4.5 this proves (c).

### 4.7 W with two distinct eigenvalues

Rescale to `W = I + (lambda - 1) w w*` with `|lambda| = 1` and `lambda != +-1`. This is possible because one of two distinct eigenvalues of `W` is simple, and a central factor changes neither `Ad W` nor `b`. Since `T_b = Ad(W^-1) T_a Ad(W)`, 4.1 gives `rank S = rank N` with `N = T_a Ad(W^2) - Ad(W) T_a`.

**Blocks.** Split the complexified directions into `E_0`, which commute with `W`, and `E_1`, the matrices `n w* + w m*` with `n, m` orthogonal to `w`. Both have dimension 4. On `E_0`, on `n w*` and on `w m*` the map `Ad W` is `1`, `1/lambda` and `lambda`. The block of `N` between parts with values `mu` (input) and `nu` (output) is `mu^2 - nu` times that block of `T_a`.

So the `E_0` to `E_0` block of `N` is zero. The two cross blocks are those of `Ad(a^-1)` times nonzero numbers, because `lambda^2 != 1`. For a block matrix `[0 B; C D]` the rank is `rank B + rank C + rank D'`. Here `D'` is `D` restricted to `ker B` and read modulo `im C`.

**Cross blocks.** Write `a^-1 w = alpha w + beta e` with `e` a unit vector orthogonal to `w` and `beta >= 0`. Here `beta > 0`, since `w` is not an eigenvector of `a`. Let `H` be the compression of `a^-1` to the plane orthogonal to `w`, and put `c_- = lambda^-2 - 1` and `c_+ = lambda^2 - 1`, which are nonzero conjugates. The lower plane block of `B(n w* + w m*)` is `-beta (c_- (H n) e* + c_+ e (H m)*)`, so `n w* + w m*` lies in `ker B` exactly when `c_- H n = kappa e` and `conj(c_+) H m = -conj(kappa) e` for some number `kappa`. Since `conj(c_+) = c_-`, the `(w, w)` entry vanishes automatically whenever the plane block does, and `|det H| = |alpha|`.

If `w` and `a w` are not orthogonal, `H` is invertible and `c_- != 0`, so `kappa` fixes both `n` and `m`, the kernel is a line, and `rank B = 3`. Let `R` be `Ad(W)` restricted to `E_1`, and let `B_a` be the block `B` with `a` in place of `a^-1`. Then `C* = B_a (R (R + I))^-1`, where `R (R + I)` is invertible since `lambda != -1`, so `rank C = rank B_a = 3` and `rank S >= 6`.

If they are orthogonal, `alpha = 0` and `e = a^-1 w`. The image of `H` is then a line orthogonal to `e`, so `kappa = 0`, `H n = H m = 0`, and `ker B` is spanned by `f w*` and `w f*` with `f = a w`. Since `R (R + I)` acts as a nonzero scalar on each of the subspaces `n w*` and `w m*`, `ker C* = R (R + I) ker B_a` is spanned by `e w*` and `w e*`, and `im C` is their orthogonal complement in `E_1`. So `rank B = rank C = 2` and `D'` is a 2 by 2 matrix.

**Lower block.** Put `sigma = e* f = w* a^2 w`. Then `T_a(f w*) = f w* - w e*` and `T_a(w f*) = w f* - e w*`. In the bases above, with `r = 1 + lambda + 1/lambda`,

```text
D' = [ (lambda^-2 - lambda^-1) sigma      -(lambda^2 - lambda^-1)       ]
     [ -(lambda^-2 - lambda)               (lambda^2 - lambda) conj(sigma) ]
det D' = (lambda - 1)^2 (r^2 - |sigma|^2) / lambda
```

So `rank S = 6` unless `|sigma| = |r|`. Suppose that `|sigma| = |r|`. Cayley-Hamilton for `a`, multiplied by `a^-1` and placed between `w*` and `w`, gives `sigma = -conj(tr a)`. Also `|sigma| < 1`. Otherwise `a^2 w` is a multiple of `w`, and the span of `w` and `a w` is invariant under `a` and `W`.

Expanding `W` in the trace gives `tr g = F(lambda)` with `F(l) = l^-2 + 2 l + (l - 1)^2 r^2`, and `conj(tr g) = F(1/lambda)`. Closure gives `|tr g| = |tr a| = |r|`, so

```text
0 = |tr g|^2 - r^2 = (r - 3)(r - 1)(2 r^4 - 4 r^3 - 4 r^2 + 4 r + 3)
```

Lean proves the factorisation and that the quartic is positive on `[-1, 1]`. So `rank S >= 6`, and in particular `S^3 != 0`.

### 4.8 W squared permuting the eigenlines of a

If `W^2` is diagonal in the eigenbasis of `a` and not scalar, one of its coordinate eigenlines is preserved by `W`. The gate is then reducible. Two cases are left. In both, put `D = W^-1` and study `T_{D^2 a D^-2} - Ad(D) T_a` in the entries of an explicit matrix. Diagonal changes of basis and central factors are free.

**Normal form for a transposition.** Scale `D^2` to swap the first two coordinates and to have eigenvalue `delta` on the third. If `delta` is not `1` or `-1`, then `D` preserves the third eigenline and the gate is reducible. A sign change of the second coordinate makes `delta = 1`. Now `D` acts on `(1, -1, 0)` as `i` or `-i`, and as an involution on the plane of `(1, 1, 0)` and the third coordinate.

That involution is not scalar, or `D` would preserve the third eigenline. So it has trace 0 and is a reflection. Its diagonal entry on `(1, 1, 0)` is a real number `h`, and `-1 < h < 1` for the same reason. Replacing `D` by `-D` fixes the sign of `i`.

**Transposition.** So `D` depends only on `h`. The value `h = 0` is excluded because it forces two equal eigenvalues of `a` in the first equation below. If the rank is at most 4, two minors of size five give

```text
h (x + y - 2 z) - i (x - y) = 0        h (2 x y - x z - y z) + i (x - y) z = 0
```

for the eigenvalues `x, y, z` of `a`. These force `x y = z^2` and fix the ratio `x : z`. A third minor is then a nonzero multiple of `h^3 (h^2 - 1)^3 (h^2 + 1)^4 (h - i)`. So the rank is at least 5.

**Three-cycle.** Scale `D^2` to a cyclic permutation `C^2`. Its eigenvalues are distinct, so `D = C E` with `E^2 = I` and `E` commuting with `C`. If `E` is scalar, then `a` and `b` are both diagonal and the gate is reducible. Otherwise `E` is a reflection along an eigenvector of `C`, up to sign.

A diagonal change of basis moves that eigenvector to `(1, 1, 1)`. So `D = C (2 J/3 - I)`, where `C` cycles the coordinates and `J` is the all-ones matrix. With `z = 1`, two minors of size five force `(x y - 1)(2 x^2 - x - y) = 0` and `(x - y^2)(x - 2 y^2 + y) = 0`. The eigenvalues are distinct unit numbers, so `x y = 1` and `x = y^2`. Then `y` is a primitive cube root of one. The commutator has trace `-1` and `a` has trace 0, so the gate is not closed.

### 4.9 Rank five with a 60 degree rotation

Take `W` the rotation by 60 degrees about `(1, 1, 1)` and `a = diag(u, 1/u, 1)`. For `u v = 1` Lean proves the trace identity

```text
81 (tr a - tr a b a^-1 b^-1) = (u + v - 2)(2 (u + v) + 5) v^2 (4 u^4 + 2 u^3 - 3 u^2 + 2 u + 4)
```

So the two traces agree when the quartic vanishes. Lean also proves that on the unit circle this says `(8 cos(theta) + 1)^2 = 45`. Equal traces give closure by the matrix-group argument in 4.4. The oracle proves `rank S = 5` in the field of `u`. This is (e).

The upper bound 5 in (f) comes from the gate in 4.6. The lower bound 2 holds because `S = 0` would make the output spaces of `U` and `V` equal. Then some nonzero element of `su(3)` would commute with both `a` and `b`.

## 5. Which engine checks what

| Claim | Lean 4 (`Init` only) | C++20 intervals | Exact Python | Written proof only |
|---|---|---|---|---|
| H2.1 trace, second function, `det S` | proved for all gauges | | same identities, second derivation | |
| H2.1 nilpotent gauges, `N_9`, four brackets, branch signs, `c = 0` split | proved | | Sturm counts, irreducibility mod 7 | gauge count from the solved equations |
| H2.1 contraction intervals | | full cover, 20,442 cells | degree-37 identities, irreducibility, root brackets | reduction to the cells |
| H2.2 scalar inequality and constant | proved | | same bound, sharp in the last digit | spectral arc argument, equality case |
| H2.2 failure at `c = 1/8` | proved over any ordered field | | both branches, with the raw vector as control | irreducibility of the embedded gate |
| H2.3 integrality lemma, doublets, `A_5` root sizes | proved | | doublets and root sizes | |
| H2.3 scans of the three groups | | | complete enumeration | extension to other groups is open |
| H2.4 factorisation | proved over any ring | | checked on every witness | |
| H2.4 index 4 witness | proved after clearing denominators | | same, plus contracting neighbour by intervals | |
| H2.4 no index 3 for half turns | plane identities, invertibility | | same identities | line and Jordan argument in 4.3 |
| H2.4 rank 4 gate, `rank S^2 = 2` gate | scaled trace, conjugacy and linking identities, both ranks | | same | unitary closure and irreducibility in 4.4 |
| H2.4 swap `S^2 != 0` | commuting elements are proportional | | on the rational gate | dimension count in 4.4 |
| H2.4 swap `S^4 != 0` | `f_12`, `f_13`, `f_5`, quartic, weight sign | | full elimination from the four equations | gauge vector and the four equations in 4.5 |
| H2.4 swap `S^5 = 0` | | | Krawczyk test on integers | rank 4 from 4.4 |
| H2.4 rank exclusions | five minors, quartic, both exclusions | | same minors | blocks in 4.7, normal forms in 4.8 |
| H2.4 rank 5 gates | trace identity and quartic | | rank 5 | unitary closure |
| General `W` with three eigenvalues | open | open | open | index at least 2, no general upper bound |

Lean proves its statements over ordered commutative rings, with the integers and the rationals as checked instances. It does not construct the real numbers or the groups `SU(n)`. The step from matrix groups to the stated equations is written.

## 6. Prior work

**Commutator gates.** D. A. Mix Barrington used commutators in bounded-width branching programs (*J. Comput. Syst. Sci.* 1989, `10.1016/0022-0000(89)90037-8`). M. Gotô proved that every element of a compact semisimple group is a commutator (*J. Math. Soc. Japan* 1949, `10.2969/jmsj/00130270`).

**Track H1.** The `SU(2)` closure window, the pointwise `SU(2)` bound, the scan of `2I` and the rank bound used in 1.1 are in `Moissanite-Labs/holosphere#35`, folder `studies/spinor-barrington-stability/`.

**Finite groups.** The classification is due to H. F. Blichfeldt (1917). Lists with generators are in W. M. Fairbairn, T. Fulton and W. H. Klink (*J. Math. Phys.* 5, 1038-1051, 1964, `10.1063/1.1704204`), and in W. Grimus and P. O. Ludl (`arXiv:1006.0098`, `arXiv:1110.6376`, `arXiv:1310.3746`).

P. O. Ludl treats the subgroups of `SU(3)` further in *J. Phys. A* 44, 255204, 2011 (`10.1088/1751-8113/44/25/255204`, `arXiv:1101.2308`).

**Commutator norms.** Sharp bounds are due to A. Böttcher and D. Wenzel (*Linear Algebra Appl.* 2008, `10.1016/j.laa.2008.05.020`), Z. Lu (*J. Funct. Anal.* 2011, `10.1016/j.jfa.2011.05.002`, `arXiv:0803.0502`), and R. Bhatia and F. Kittaneh (*Oper. Matrices* 2008, `10.7153/oam-02-09`).

**Gate compilation.** See G. Kuperberg (`arXiv:2306.13158`), A. Bouland and T. Giurgica-Tiron (`arXiv:2112.02040`), C. M. Dawson and M. A. Nielsen (`arXiv:quant-ph/0505030`), and A. W. Harrow, B. Recht and I. L. Chuang (*J. Math. Phys.* 2002, `10.1063/1.1495899`).

A. Thom studies short iterated commutators in unitary groups (*Canad. Math. Bull.* 2013, `10.4153/CMB-2011-155-3`, `arXiv:1003.4093`). Those works start near the identity, or do not fix the conjugacy class. Here the class is fixed and stays away from the identity.

**Branching programs over groups.** See F. Ablayev, C. Moore and C. Pollett (`arXiv:quant-ph/0201139`) and E. D. Zermeño (`10.5281/zenodo.24212029`, `10.62056/a69qdkmol`).

## 7. What failed on the way

| Draft claim | What went wrong | What replaced it |
|---|---|---|
| Only `c = 0` allows `S^3 = 0` in `SU(2)` | `N_9` has four more roots in the window | Theorem H2.1 (b) |
| The vector `H` breaks the pointwise bound | the raw vector gives a sum above one | the transported vector `Ad(ba) H` |
| Every irreducible `SU(3)` gate has `rank S >= 5` | the rational swap gate has rank 4 | Theorem H2.4 (c) |
| Low rank forces `W^2` central | the 60 degree gates have rank 5 | Theorem H2.4 (e) |
| Swap gates have `rank S^2 >= 3` | the gate in 4.4 has rank 2 | the elimination in 4.5 |
| The two equations for the turned gauge always have one solution | at the ends of the window `d = 0` and `T != 0` | the criterion in 1.1 |
| The gate operator of a swap gate has image `p` | the image is `Ad(ba) p` | the corrected frame in 4.4 |
| At `c = 0` the second function has no cross term | the cross term survives | the corrected second family in 1.1 |
