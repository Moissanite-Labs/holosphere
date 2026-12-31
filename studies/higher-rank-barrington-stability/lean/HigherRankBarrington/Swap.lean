import HigherRankBarrington.PointwiseSU3
import HigherRankBarrington.Complex
/-
Theorem H2.4, structural lemmas: the anticommuting plane, commuting elements of the off-diagonal space, the
scalar commutant, the sixty-degree closure and the repeated-eigenvalue exclusion.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-! ### Anticommuting plane -/

/-- Two by two matrix, row by row. -/
structure M2 (K : Type u) where
  a11 : K
  a12 : K
  a21 : K
  a22 : K

/-- Matrix product. -/
def M2.mul {K : Type u} [CRing K] (A B : M2 K) : M2 K :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,
    A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22⟩

/-- Entrywise sum. -/
def M2.add {K : Type u} [CRing K] (A B : M2 K) : M2 K :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

/-- Scalar multiple of the identity. -/
def M2.scalar {K : Type u} [CRing K] (k : K) : M2 K := ⟨k, 0, 0, k⟩

theorem M2.ext' {K : Type u} {A B : M2 K} (h1 : A.a11 = B.a11) (h2 : A.a12 = B.a12) (h3 : A.a21 = B.a21)
    (h4 : A.a22 = B.a22) : A = B := by
  cases A; cases B; cases h1; cases h2; cases h3; cases h4; rfl

/-- First plane direction. -/
def planeH {K : Type u} [CRing K] : M2 K := ⟨-1, 1, 1, 1⟩

/-- Second plane direction before multiplication by `i`. -/
def planeJ {K : Type u} [CRing K] : M2 K := ⟨0, -2, 2, 0⟩

section
variable {K : Type u} [CRing K]

/-- `H^2 = 2 I`, `J^2 = -4 I` and `H J + J H = 0`. -/
theorem plane_relations : (planeH : M2 K).mul planeH = M2.scalar 2 ∧
    (planeJ : M2 K).mul planeJ = M2.scalar (-4) ∧
    ((planeH : M2 K).mul planeJ).add ((planeJ : M2 K).mul planeH) = M2.scalar 0 := by
  refine ⟨M2.ext' ?_ ?_ ?_ ?_, M2.ext' ?_ ?_ ?_ ?_, M2.ext' ?_ ?_ ?_ ?_⟩
  · exact ring_eq (a := (-1 : K) * -1 + 1 * 1) (b := 2) []
  · exact ring_eq (a := (-1 : K) * 1 + 1 * 1) (b := 0) []
  · exact ring_eq (a := (1 : K) * -1 + 1 * 1) (b := 0) []
  · exact ring_eq (a := (1 : K) * 1 + 1 * 1) (b := 2) []
  · exact ring_eq (a := (0 : K) * 0 + -2 * 2) (b := -4) []
  · exact ring_eq (a := (0 : K) * -2 + -2 * 0) (b := 0) []
  · exact ring_eq (a := (2 : K) * 0 + 0 * 2) (b := 0) []
  · exact ring_eq (a := (2 : K) * -2 + 0 * 0) (b := -4) []
  · exact ring_eq (a := ((-1 : K) * 0 + 1 * 2) + (0 * -1 + -2 * 1)) (b := 0) []
  · exact ring_eq (a := ((-1 : K) * -2 + 1 * 0) + (0 * 1 + -2 * 1)) (b := 0) []
  · exact ring_eq (a := ((1 : K) * 0 + 1 * 2) + (2 * -1 + 0 * 1)) (b := 0) []
  · exact ring_eq (a := ((1 : K) * -2 + 1 * 0) + (2 * 1 + 0 * 1)) (b := 0) []

/-- Combination `x H + y (i J)` with real coefficients. -/
def planeComb (x y : K) : M2 (Cx K) :=
  ⟨⟨-x, 0⟩, ⟨x, -(2 * y)⟩, ⟨x, 2 * y⟩, ⟨x, 0⟩⟩

/-- **Anticommuting plane.** Every real combination squares to a scalar: `(x H + y i J)^2 = (2 x^2 + 4 y^2) I`. -/
theorem plane_square (x y : K) :
    (planeComb x y).mul (planeComb x y) = M2.scalar (⟨2 * (x * x) + 4 * (y * y), 0⟩ : Cx K) := by
  refine M2.ext' (Cx.ext' ?_ ?_) (Cx.ext' ?_ ?_) (Cx.ext' ?_ ?_) (Cx.ext' ?_ ?_)
  · exact ring_eq (a := (-x * -x - 0 * 0) + (x * x - -(2 * y) * (2 * y))) (b := 2 * (x * x) + 4 * (y * y)) [x, y]
  · exact ring_eq (a := (-x * 0 + 0 * -x) + (x * (2 * y) + -(2 * y) * x)) (b := 0) [x, y]
  · exact ring_eq (a := (-x * x - 0 * -(2 * y)) + (x * x - -(2 * y) * 0)) (b := 0) [x, y]
  · exact ring_eq (a := (-x * -(2 * y) + 0 * x) + (x * 0 + -(2 * y) * x)) (b := 0) [x, y]
  · exact ring_eq (a := (x * -x - 2 * y * 0) + (x * x - 0 * (2 * y))) (b := 0) [x, y]
  · exact ring_eq (a := (x * 0 + 2 * y * -x) + (x * (2 * y) + 0 * x)) (b := 0) [x, y]
  · exact ring_eq (a := (x * x - 2 * y * -(2 * y)) + (x * x - 0 * 0)) (b := 2 * (x * x) + 4 * (y * y)) [x, y]
  · exact ring_eq (a := (x * -(2 * y) + 2 * y * x) + (x * 0 + 0 * x)) (b := 0) [x, y]
end

/-- A nonzero real combination squares to a nonzero scalar, so it is invertible. -/
theorem plane_invertible {K : Type u} [ORing K] {x y : K} (h : x ≠ 0 ∨ y ≠ 0) :
    2 * (x * x) + 4 * (y * y) ≠ 0 := by
  have sq : ∀ {z : K}, z ≠ 0 → 0 < z * z := by
    intro z hz
    cases le_iff.1 (sq_nonneg z) with
    | inl k => exact k
    | inr k => exact absurd k.symm (mul_ne_zero hz hz)
  cases h with
  | inl h => exact ne_of_gt (add_pos (mul_pos (lit_pos 2) (sq h)) (mul_nonneg (le_of_lt (lit_pos 4)) (sq_nonneg y)))
  | inr h => exact ne_of_gt (add_pos' (mul_nonneg (le_of_lt (lit_pos 2)) (sq_nonneg x)) (mul_pos (lit_pos 4) (sq h)))

/-! ### Commuting elements of the off-diagonal space -/

/-- The Hermitian matrix `v w* + w v*` for `w = e3` and `v = (v1, v2, 0)`. -/
def offDiag {K : Type u} [CRing K] (v1 v2 : Cx K) : M3 (Cx K) := ⟨0, 0, v1, 0, 0, v2, v1.conj, v2.conj, 0⟩

section
variable {K : Type u} [ORing K]

/-- **Commuting elements are proportional.** If `v w* + w v*` and `u w* + w u*` commute, then
`|v|^2 u = r v` with the real number `r = Re <v, u>`. -/
theorem commuting_proportional (v1 v2 u1 u2 : Cx K)
    (h : (offDiag v1 v2).mul (offDiag u1 u2) = (offDiag u1 u2).mul (offDiag v1 v2)) :
    Cx.ofK (v1.normSq + v2.normSq) * u1
        = Cx.ofK (v1.re * u1.re + v1.im * u1.im + (v2.re * u2.re + v2.im * u2.im)) * v1 ∧
      Cx.ofK (v1.normSq + v2.normSq) * u2
        = Cx.ofK (v1.re * u1.re + v1.im * u1.im + (v2.re * u2.re + v2.im * u2.im)) * v2 := by
  cases v1 with
  | mk a b => cases v2 with
    | mk c d => cases u1 with
      | mk p q => cases u2 with
        | mk r s =>
          have h12r : (0 * 0 - 0 * 0) + (0 * 0 - 0 * 0) + (a * r - b * -s)
            = (0 * 0 - 0 * 0) + (0 * 0 - 0 * 0) + (p * c - q * -d) := congrArg (fun M => M.a12.re) h
          have h12i : (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (a * -s + b * r)
            = (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (p * -d + q * c) := congrArg (fun M => M.a12.im) h
          have h11i : (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (a * -q + b * p)
            = (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (p * -b + q * a) := congrArg (fun M => M.a11.im) h
          have h22i : (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (c * -s + d * r)
            = (0 * 0 + 0 * 0) + (0 * 0 + 0 * 0) + (r * -d + s * c) := congrArg (fun M => M.a22.im) h
          have e1 : a * r + b * s - (p * c + q * d) = 0 := lc1 [a, b, c, d, p, q, r, s] 1 h12r
          have e2 : b * r - a * s - (q * c - p * d) = 0 := lc1 [a, b, c, d, p, q, r, s] 1 h12i
          have e3 : b * p - a * q = 0 :=
            eq_zero_of_mul (lit_ne 2) (lc1 [a, b, c, d, p, q, r, s] 1 h11i)
          have e4 : d * r - c * s = 0 :=
            eq_zero_of_mul (lit_ne 2) (lc1 [a, b, c, d, p, q, r, s] 1 h22i)
          have g0 : ((a * a + b * b) + (c * c + d * d)) * p - 0 * q = (a * p + b * q + (c * r + d * s)) * a - 0 * b :=
            lcx4 [a, b, c, d, p, q, r, s] (-X 2) (X 3) (X 1) (-X 1) e1 e2 e3 e4
          have g1 : ((a * a + b * b) + (c * c + d * d)) * q + 0 * p = (a * p + b * q + (c * r + d * s)) * b + 0 * a :=
            lcx4 [a, b, c, d, p, q, r, s] (-X 3) (-X 2) (-X 0) (X 0) e1 e2 e3 e4
          have g2 : ((a * a + b * b) + (c * c + d * d)) * r - 0 * s = (a * p + b * q + (c * r + d * s)) * c - 0 * d :=
            lcx4 [a, b, c, d, p, q, r, s] (X 0) (X 1) (-X 3) (X 3) e1 e2 e3 e4
          have g3 : ((a * a + b * b) + (c * c + d * d)) * s + 0 * r = (a * p + b * q + (c * r + d * s)) * d + 0 * c :=
            lcx4 [a, b, c, d, p, q, r, s] (X 1) (-X 0) (X 2) (-X 2) e1 e2 e3 e4
          exact ⟨Cx.ext' g0 g1, Cx.ext' g2 g3⟩
end

/-! ### Scalar commutant -/

/-- A matrix commuting with a regular diagonal matrix and with a matrix that links its first eigenline to
both others is scalar. For a unitary pair this is irreducibility. -/
theorem commutant_scalar {R : Type u} [CRing R] (dom : ∀ x y : R, x * y = 0 → x = 0 ∨ y = 0)
    {l1 l2 l3 : R} (h12 : l1 - l2 ≠ 0) (h13 : l1 - l3 ≠ 0) (h23 : l2 - l3 ≠ 0) {b x : M3 R}
    (hb2 : b.a12 ≠ 0) (hb3 : b.a13 ≠ 0)
    (ha : x.mul ⟨l1, 0, 0, 0, l2, 0, 0, 0, l3⟩ = M3.mul ⟨l1, 0, 0, 0, l2, 0, 0, 0, l3⟩ x)
    (hb : x.mul b = b.mul x) : x = ⟨x.a11, 0, 0, 0, x.a11, 0, 0, 0, x.a11⟩ := by
  cases x with
  | mk p11 p12 p13 p21 p22 p23 p31 p32 p33 =>
    have cancel : ∀ {y z : R}, y ≠ 0 → y * z = 0 → z = 0 := fun hy h => (dom _ _ h).resolve_left hy
    have e12 : p11 * 0 + p12 * l2 + p13 * 0 = l1 * p12 + 0 * p22 + 0 * p32 := congrArg M3.a12 ha
    have e13 : p11 * 0 + p12 * 0 + p13 * l3 = l1 * p13 + 0 * p23 + 0 * p33 := congrArg M3.a13 ha
    have e21 : p21 * l1 + p22 * 0 + p23 * 0 = 0 * p11 + l2 * p21 + 0 * p31 := congrArg M3.a21 ha
    have e23 : p21 * 0 + p22 * 0 + p23 * l3 = 0 * p13 + l2 * p23 + 0 * p33 := congrArg M3.a23 ha
    have e31 : p31 * l1 + p32 * 0 + p33 * 0 = 0 * p11 + 0 * p21 + l3 * p31 := congrArg M3.a31 ha
    have e32 : p31 * 0 + p32 * l2 + p33 * 0 = 0 * p12 + 0 * p22 + l3 * p32 := congrArg M3.a32 ha
    have z12 : p12 = 0 := cancel h12 (lc1 [l1, l2, p11, p12, p13, p22, p32] (-1) e12)
    have z13 : p13 = 0 := cancel h13 (lc1 [l1, l3, p11, p12, p13, p23, p33] (-1) e13)
    have z21 : p21 = 0 := cancel h12 (lc1 [l1, l2, p11, p21, p22, p23, p31] 1 e21)
    have z23 : p23 = 0 := cancel h23 (lc1 [l2, l3, p13, p21, p22, p23, p33] (-1) e23)
    have z31 : p31 = 0 := cancel h13 (lc1 [l1, l3, p11, p21, p31, p32, p33] 1 e31)
    have z32 : p32 = 0 := cancel h23 (lc1 [l2, l3, p12, p22, p31, p32, p33] 1 e32)
    have b12 : p11 * b.a12 + p12 * b.a22 + p13 * b.a32 = b.a11 * p12 + b.a12 * p22 + b.a13 * p32 :=
      congrArg M3.a12 hb
    have b13 : p11 * b.a13 + p12 * b.a23 + p13 * b.a33 = b.a11 * p13 + b.a12 * p23 + b.a13 * p33 :=
      congrArg M3.a13 hb
    rw [z12, z13, z32] at b12
    rw [z12, z13, z23] at b13
    have q2 : p22 - p11 = 0 := cancel hb2 (lc1 [p11, p22, b.a11, b.a12, b.a13, b.a22, b.a32] (-1) b12)
    have q3 : p33 - p11 = 0 := cancel hb3 (lc1 [p11, p33, b.a11, b.a12, b.a13, b.a23, b.a33] (-1) b13)
    exact M3.ext' rfl z12 z13 z21 (lc1 [p11, p22] 1 q2) z23 z31 z32 (lc1 [p11, p33] 1 q3)

/-! ### Sixty-degree closure -/

/-- `4 u^4 + 2 u^3 - 3 u^2 + 2 u + 4`, constant term first. -/
def sixtyQ : List Int := [4, 2, -3, 2, 4]

section
variable {K : Type u} [CRing K]

/-- Three times the rotation by sixty degrees about `(1, 1, 1)`. -/
def sixty {K : Type u} [Ops K] : M3 K :=
  ⟨Ops.num 2, Ops.num 2, -Ops.num 1, -Ops.num 1, Ops.num 2, Ops.num 2, Ops.num 2, -Ops.num 1, Ops.num 2⟩

/-- `diag(u, v, 1)`. -/
def diagUV {K : Type u} [Ops K] (u v : K) : M3 K :=
  ⟨u, Ops.num 0, Ops.num 0, Ops.num 0, v, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1⟩

/-- `81 tr [a, W^-1 a W]` for `a = diag(u, v, 1)` with inverse `diag(v, u, 1)`. -/
def sixtyTrace {K : Type u} [Ops K] (u v : K) : K :=
  (((diagUV u v).mul ((sixty.tr.mul (diagUV u v)).mul sixty)).mul
    ((diagUV v u).mul ((sixty.tr.mul (diagUV v u)).mul sixty))).trace

/-- **Sixty-degree closure.** For `u v = 1` the closure defect is a multiple of
`4 u^4 + 2 u^3 - 3 u^2 + 2 u + 4`. -/
theorem sixty_closure {u v : K} (h : u * v = 1) :
    81 * (u + v + 1) - sixtyTrace u v = ((u + v - 2) * (2 * (u + v) + 5)) * (v * v * peval sixtyQ u) :=
  cert [u, v] (81 * (X 0 + X 1 + 1) - sixtyTrace (X 0) (X 1))
    ((X 0 + X 1 - 2) * (2 * (X 0 + X 1) + 5) * (X 1 * X 1 * pevEx sixtyQ (X 0)))
    [(pk 2 [0x1115, 0x2124, 0x1114, 0x1104, 0x1133, 0x1923, 0x3813, 0x1103, 0x932, 0x422, 0xe12,
      0x1902, 0xc31, 0x1321, 0x8f11, 0x5301, 0x930, 0x6920, 0x5310, 0x8300], X 0 * X 1, 1)] ⟨h, trivial⟩

/-- On the unit circle the quartic says `(8 cos t + 1)^2 = 45`, that is `cos t = (-1 +- 3 sqrt 5)/8`, where
`2 cos t = u + v`. -/
theorem sixty_cosine {u v : K} (h : u * v = 1) :
    v * v * peval sixtyQ u * 4 = (4 * (u + v) + 1) * (4 * (u + v) + 1) - 45 :=
  cert [u, v] (X 1 * X 1 * pevEx sixtyQ (X 0) * 4)
    ((4 * (X 0 + X 1) + 1) * (4 * (X 0 + X 1) + 1) - 45) [(pk 2 [0x2013, 0x1012, 0x2002, 0x1911, 0x1001, 0x1010, 0x5900], X 0 * X 1, 1)] ⟨h, trivial⟩

/-! ### Repeated eigenvalue of `W` -/

/-- Numerator of the closure defect when `W` has eigenvalues `l, 1, 1` and the rank drops below six. -/
def repeatedTrace {K : Type u} [Ops K] (l m r : K) : K :=
  m * m + Ops.num 2 * l + (l - Ops.num 1) * (l - Ops.num 1) * (r * r)

/-- **Repeated-eigenvalue identity.** With `l m = 1` and `r = 1 + l + m`, closure forces a quartic in `r`. -/
theorem repeated_identity {l m r : K} (h : l * m = 1) (hr : r = 1 + l + m) :
    repeatedTrace l m r * repeatedTrace m l r - r * r
      = (r - 3) * (r - 1) * (2 * r ^ 4 - 4 * r ^ 3 - 4 * r ^ 2 + 4 * r + 3) := by
  rw [hr]
  exact cert [l, m] (repeatedTrace (X 0) (X 1) (1 + X 0 + X 1) * repeatedTrace (X 1) (X 0) (1 + X 0 + X 1)
      - (1 + X 0 + X 1) * (1 + X 0 + X 1))
    ((fun r => (r - 3) * (r - 1) * (2 * r ^ 4 - 4 * r ^ 3 - 4 * r ^ 2 + 4 * r + 3)) (1 + X 0 + X 1))
    [(pk 2 [0x215, 0x505, 0x824, 0xd14, 0x1304, 0xc33, 0x1123, 0x3913, 0x842, 0x1132, 0x4d22,
      0x1012, 0x1c02, 0x251, 0xd41, 0x3931, 0x1021, 0x4011, 0x901, 0x550, 0x1340, 0x1c20, 0x910],
      X 0 * X 1, 1)] ⟨h, trivial⟩
end

/-- The repeated-eigenvalue quartic, constant term first. -/
def repeatedQ : List Int := [3, 4, -4, -4, 2]

section
variable {K : Type u} [ORing K]

/-- **Quartic positivity.** `2 r^4 - 4 r^3 - 4 r^2 + 4 r + 3 > 0` on `[-1, 1]`. -/
theorem repeated_quartic_pos {r : K} (h1 : -1 ≤ r) (h2 : r ≤ 1) : 0 < peval repeatedQ r :=
  posChain_sound (p := repeatedQ) (d := 16) (a := -16) [-11, 16] (fun e => nomatch e) (by decide +kernel)
    (le_shift [r] (mul_nonneg (le_of_lt (lit_pos 16)) (sub_nonneg h1)) : (ic (-16) : K) ≤ ic 16 * r)
    (le_shift [r] (mul_nonneg (le_of_lt (lit_pos 16)) (sub_nonneg h2)) : (ic 16 : K) * r ≤ ic 16)

/-- **Repeated-eigenvalue exclusion.** With `-1 < r < 1` the closure equation fails, so the rank is at least
six on this stratum. -/
theorem repeated_excluded {l m r : K} (h : l * m = 1) (hr : r = 1 + l + m) (h1 : -1 < r) (h2 : r < 1) :
    repeatedTrace l m r * repeatedTrace m l r ≠ r * r := by
  intro e
  have k := repeated_identity h hr
  have q := repeated_quartic_pos (le_of_lt h1) (le_of_lt h2)
  have z : (r - 3) * (r - 1) * peval repeatedQ r = 0 := by
    refine lcx2 [r, repeatedTrace l m r * repeatedTrace m l r] (-1) 1 k e
  have n1 : r - 1 ≠ 0 := ne_of_lt (lt_shift [r] h2)
  have n3 : r - 3 ≠ 0 := ne_of_lt (lt_trans (b := -2) (lt_shift [r] h2) (lt_shift [] (lit_pos 2)))
  exact mul_ne_zero (mul_ne_zero n3 n1) (ne_of_gt q) z
end
end HigherRankBarrington
