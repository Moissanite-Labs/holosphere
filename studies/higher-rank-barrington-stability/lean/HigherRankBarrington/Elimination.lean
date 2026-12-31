import HigherRankBarrington.N9
/-
Theorem H2.3, last elimination steps for the swap family of closed 3 x 3 gates: root isolation for the
degree 12 and 13 factors, the discriminant sign that removes the only real root, and the quintic branch.
Coefficient lists have the constant term first.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-- Factor `f_12` of the gauge resultant on the swap curve. -/
def curve12 : List Int := [4, -7, -72, 224, 1920, -160, -14336, -18176, 20736, 66304, 61440, 25600, 4096]

/-- Factor `f_13` of the gauge resultant on the swap curve. -/
def curve13 : List Int :=
  [4, 9, 8, 98, 672, -512, -8864, -13856, 11712, 57984, 73984, 47104, 15360, 2048]

/-- Closure quintic `f_5` on the branch of equal weights. -/
def quintic : List Int := [-8, 97, -400, 744, -648, 216]

/-- Numerator of the gauge resultant on the quintic branch. -/
def quartic : List Int := [1293586841, -7835725264, 17141405032, -16327627656, 5760371736]

/-- Numerator and denominator of `(x - y)^2` on the swap curve. -/
def gapNum : List Int := [4, -11, -20, 28, 48, 16]
def gapDen : List Int := [0, -48, -32, 144, 192, 64]

/-- Integer Bezout cofactors for `f_5` and the quartic. -/
def bezoutA : List Int :=
  [-357216811368447582421, 1758122497991847144680, -2735981354705153871104, 1399392235549944867336]
def bezoutB : List Int :=
  [-2209155504616, 24277206671933, -82881878007848, 111278427567936, -52473822303816]

section
variable {K : Type u} [ORing K]

/-- The open parameter interval `-3/2 < d < 1/2` of the swap curve. -/
def InWindow (d : K) : Prop := ic (-150) < ic 100 * d ∧ ic 100 * d < ic 50

/-- `f_13` has no root on the parameter interval. -/
theorem curve13_nonzero {d : K} (h : InWindow d) : peval curve13 d ≠ 0 :=
  ne_of_gt (posChain_sound (p := curve13) (d := 100) [-127, -118, -75, 22, 43, 50] (-150) (fun e => nomatch e) (by decide +kernel)
    (le_of_lt h.1) (le_of_lt h.2))

/-- Every root of `f_12` on the parameter interval lies strictly between `-1.14` and `-1.13`. -/
theorem curve12_bracket {d : K} (h : InWindow d) (e : peval curve12 d = 0) :
    ic (-114) < ic 100 * d ∧ ic 100 * d < ic (-113) := by
  cases lt_or_le (ic (-114)) (ic 100 * d) with
  | inr k => exact absurd e (ne_of_lt (peval_neg_of (posChain_sound (p := psmul (-1) curve12) (d := 100) [-127, -114]
      (-150) (fun e => nomatch e) (by decide +kernel) (le_of_lt h.1) k)))
  | inl k1 =>
  cases lt_or_le (ic 100 * d) (ic (-113)) with
  | inl k2 => exact ⟨k1, k2⟩
  | inr k => exact absurd e (ne_of_gt (posChain_sound (p := curve12) (d := 100) [-68, 15, 42, 50]
      (-113) (fun e => nomatch e) (by decide +kernel) k (le_of_lt h.2)))

/-- On that bracket the weight gap `(x - y)^2` would be negative. -/
theorem gap_signs {d : K} (h : ic (-114) < ic 100 * d ∧ ic 100 * d < ic (-113)) :
    peval gapNum d < 0 ∧ 0 < peval gapDen d :=
  ⟨peval_neg_of (posOn_sound (p := psmul (-1) gapNum) (by decide +kernel) (le_of_lt h.1) (le_of_lt h.2)),
    posOn_sound (p := gapDen) (by decide +kernel) (le_of_lt h.1) (le_of_lt h.2)⟩
end

/-- The isolated root of `f_12` exists: the factor changes sign on the bracket. -/
theorem curve12_sign_change : peval curve12 (mkQ (-114) 100 (by decide +kernel)) < 0 ∧
    0 < peval curve12 (mkQ (-113) 100 (by decide +kernel)) := by
  decide +kernel

section
variable {K : Type u} [CRing K]

/-- The swap curve `b = 1/(2 d (2 d + 3))`, `C = 1 - 2 d^2 (2 d + 3)` satisfies the closure equation. -/
theorem swap_curve_closure {b d C : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hC : C = 1 - 2 * (d * d) * (2 * d + 3)) :
    1 + C = 2 * ((d + 1) * (d + 1)) * (1 - 2 * d) ∧
      4 * ((1 - C) * (1 - C)) * (b * b * b) + 6 * (1 - C) * (b * b) = 1 := by
  subst hC
  refine ⟨ring_eq [d], ?_⟩
  exact lcx1 [b, d] (pk 2 [0x2042, 0x3032, 0x821, 0xc11, 0x200]) hb

/-- With `x + y = (1 - b)/2` and `x y = b^2/(8 (1 + C))`, the weight gap is `gapNum/gapDen`. -/
theorem swap_curve_gap {b d x y : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hs : 2 * (x + y) = 1 - b)
    (hq : x * y * (16 * ((d + 1) * (d + 1)) * (1 - 2 * d)) = b * b) :
    (x - y) * (x - y) * peval gapDen d = peval gapNum d :=
  lcx3 [b, d, x, y] (pk 4 [0x210051, 0x610041, 0x490031, 0x100021, 0x180011, 0x400150, 0x401050, 0x200050, 0xc00140, 0xc01040, 0x600040, 0x900130, 0x901030, 0x480030, 0x210120, 0x211020, 0x110020, 0x310110, 0x311010, 0x190010])
    (pk 4 [0x100020, 0x180010]) (pk 4 [0x80031, 0xc0021, 0x110030, 0x190020, 0x20010, 0x80000]) hs hq hb

/-- The third weight is `z = (4 d^2 + 6 d + 1) b / 2`. -/
theorem swap_curve_third {b d z : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hz : 2 * z = 1 + b) :
    2 * z = (4 * (d * d) + 6 * d + 1) * b :=
  lc2 [b, d, z] 1 hz (-1) hb

/-- Closure equation of a swap gate times `(T + 1)^3`, with `cos theta = (T - 1)/(T + 1)`, `s = x + y`
and `w = 4 x y`. -/
def swapClosure {K : Type u} [Ops K] (s w T : K) : K :=
  Ops.num 2 * (Ops.num 8 * s * (Ops.num 1 - s) * ((Ops.num 1 - Ops.num 2 * s) * (Ops.num 1 - Ops.num 2 * s)) * ((T + Ops.num 1) * (T + Ops.num 1))
      + Ops.num 64 * T * (T + Ops.num 1) * (s * s) * w - Ops.num 32 * T * (Ops.num 2 * T + Ops.num 4) * s * w
      + Ops.num 16 * T * (Ops.num 2 * T + Ops.num 4) * w - Ops.num 32 * (T * T) * (w * w))
    - (T + Ops.num 1) * (T + Ops.num 1) * (T + Ops.num 1)

/-- **Quintic branch.** On the branch `C = 1/s - 2`, that is `T = (1 - s)/(3 s - 1)`, with equal weights
`4 x y = s^2`, closure is `f_5(s) = 0` because `s` is not zero. -/
theorem quintic_closure {s r : K} (hr : r * (3 * s - 1) = 1) :
    swapClosure s (s * s) ((1 - s) * r) = -(8 * (s * s) * (r * r * r)) * peval quintic s :=
  cert [s, r] (swapClosure (X 0) (X 0 * X 0) ((1 - X 0) * X 1))
    (-(8 * (X 0 * X 0) * (X 1 * X 1 * X 1)) * pevEx quintic (X 0))
    [((pk 2 [0x48026, 0xc0125, 0x18015, 0xb8024, 0x38114, 0x8004, 0x48123, 0x2a013, 0x10103, 0x8622, 0x8112, 0xa002, 0x2111, 0x2101, 0x220, 0x410, 0x200]), X 1 * (3 * X 0 - 1), 1)] ⟨hr, trivial⟩

/-- Integer Bezout identity for `f_5` and the quartic. -/
theorem quintic_bezout : padd (pmul bezoutA quintic) (pmul bezoutB quartic) = [453608301312, 0, 0, 0, 0, 0, 0, 0, 0] := by
  decide +kernel
end

section
variable {K : Type u} [ORing K]

/-- **Swap curve exclusion.** No real weights on the swap curve make the gauge resultant vanish. -/
theorem swap_curve_excluded {b d x y : K} (h : InWindow d) (hb : b * (2 * d * (2 * d + 3)) = 1)
    (hs : 2 * (x + y) = 1 - b) (hq : x * y * (16 * ((d + 1) * (d + 1)) * (1 - 2 * d)) = b * b) :
    peval curve12 d ≠ 0 ∧ peval curve13 d ≠ 0 := by
  refine ⟨fun e => ?_, curve13_nonzero h⟩
  have g := gap_signs (curve12_bracket h e)
  have k := mul_nonneg (sq_nonneg (x - y)) (le_of_lt g.2)
  rw [swap_curve_gap hb hs hq] at k
  exact not_le_of_lt g.1 k

/-- **Quintic exclusion.** The quintic and the gauge numerator have no common root. -/
theorem quintic_coprime {s : K} (h : peval quintic s = 0) : peval quartic s ≠ 0 := by
  intro e
  have k : peval (padd (pmul bezoutA quintic) (pmul bezoutB quartic)) s = 0 := by
    rw [peval_padd, peval_pmul, peval_pmul, h, e]
    exact ring_eq [peval bezoutA s, peval bezoutB s]
  rw [quintic_bezout] at k
  have k2 : (453608301312 : K) = 0 := lc1 [s] 1 k
  exact (lit_ne 453608301312) k2
end
end HigherRankBarrington
