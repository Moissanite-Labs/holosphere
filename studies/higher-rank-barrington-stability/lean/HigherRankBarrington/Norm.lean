import HigherRankBarrington.Nilpotent3
/-
Theorem H2.2: the scalar inequality behind the universal operator-norm bound, and the exact pointwise
failure of contraction on an irreducible SU(3) gate.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [ORing K]

/-- **Short-arc bound.** Let `x = sin(phi/4)` for the shortest arc `phi`, so `0 <= x` and `2 x^2 <= 1`.
The closure inequality `1 <= 4 x (1 - x^2)` forces `(2 sin(phi/2))^2 = 16 x^2 (1 - x^2) >
(1038449/1000000)^2`. -/
theorem short_arc_bound {x : K} (h0 : 0 ≤ x) (h1 : 2 * (x * x) ≤ 1) (h : 1 ≤ 4 * x * (1 - x * x)) :
    (1038449 : K) * 1038449 < 1000000 * 1000000 * (16 * (x * x) * (1 - x * x)) := by
  have h0' : (0 : K) ≤ 10000000 * x := mul_nonneg (le_of_lt (lit_pos 10000000)) h0
  have hx : (2695944 : K) < 10000000 * x := by
    cases lt_or_le 2695944 (10000000 * x) with
    | inl k => exact k
    | inr k =>
      have k2 : ic 10000000 * x ≤ ic 2695944 := k
      have k1 : (ic 0 : K) ≤ ic 10000000 * x := h0'
      have p := posOn_sound (p := [1, -4, 0, 4]) (a := 0) (b := 2695944) (d := 10000000) (by decide +kernel) k1 k2
      have q : 4 * x * (1 - x * x) < 1 := lt_shift [x] p
      exact absurd h (not_le_of_lt q)
  have hx2 : 10000000 * x ≤ (7072000 : K) := by
    cases lt_or_le 7072000 (10000000 * x) with
    | inr k => exact k
    | inl k =>
      have m := mul_nonneg (add_nonneg h0' (le_of_lt (lit_pos 7072000))) (sub_nonneg (le_of_lt k))
      have n := mul_nonneg (le_of_lt (lit_pos 50000000000000)) (sub_nonneg h1)
      have z : (13184000000 : K) ≤ 0 := le_shift [x] (add_nonneg m n)
      exact absurd z (not_le_of_lt (lit_pos 13184000000))
  have k1 : (ic 2695944 : K) ≤ ic 10000000 * x := le_of_lt hx
  have k2 : (ic 10000000 : K) * x ≤ ic 7072000 := hx2
  have p := posChain_sound (p := [-1078376325601, 0, 16000000000000, 0, -16000000000000]) (d := 10000000)
    (a := 2695944) [7072000] (fun e => nomatch e) (by decide +kernel) k1 k2
  exact lt_shift [x] p

/-- **Wide-arc bound.** If the shortest covering arc exceeds a half turn, some pair of eigenvalues has
squared distance at least three, which is larger than the same constant. -/
theorem wide_arc_bound : (1038449 : K) * 1038449 < 1000000 * 1000000 * 3 :=
  lt_shift [] (lit_pos 1921623674399)

/-- **Closure identity.** With `c = 1 - 2 x^2` the closure margin is `(4 x (1 - x^2))^2`, so the arc inequality
is the SU(2) window. -/
theorem closure_margin (x : K) :
    2 * (1 - (1 - 2 * (x * x))) * ((1 + (1 - 2 * (x * x))) * (1 + (1 - 2 * (x * x))))
      = 4 * x * (1 - x * x) * (4 * x * (1 - x * x)) := ring_eq [x]

/-- **Endpoint value.** At closure equality `4 x (1 - x^2) = 1` the squared norm `D^2 = 16 x^2 (1 - x^2)`
satisfies `D^2 (1 - x^2) = 1`, that is `D = sec(theta/2)` at the endpoint. -/
theorem endpoint_value {x : K} (h : 4 * x * (1 - x * x) = 1) :
    16 * (x * x) * (1 - x * x) * (1 - x * x) = 1 :=
  lcx1 [x] (4 * X 0 * (1 - X 0 * X 0) + 1) h
end

/-! ### Pointwise failure on SU(3) -/
section
variable {K : Type u} [CRing K]

/-- The dual matrix `diag(1, 1, -2)`. -/
def hMat {K : Type u} [Ops K] : M3 K :=
  ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, -Ops.num 2⟩

/-- Its squared norm is six. -/
theorem hMat_normSq : (hMat : M3 K).normSq = 6 :=
  ring_eq (a := (1 : K) * 1 + 0 * 0 + 0 * 0 + (0 * 0 + 1 * 1 + 0 * 0) + (0 * 0 + 0 * 0 + -2 * -2)) []

/-- Rotation about a horizontal axis with cosine `v` and sine `w`. -/
def tiltM {K : Type u} [Ops K] (v w : K) : M3 K :=
  ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, v, -w, Ops.num 0, w, v⟩

/-- **Displacement law.** Conjugating `diag(1, 1, -2)` by a rotation that tilts its axis by the angle with
sine `w` moves it by squared distance `18 w^2`. -/
theorem displacement_law {v w : K} (h : v * v + w * w = 1) :
    ((((tiltM v w).mul hMat).mul (tiltM v w).tr).sub hMat).normSq = 18 * (w * w) :=
  cert [v, w] ((((tiltM (X 0) (X 1)).mul hMat).mul (tiltM (X 0) (X 1)).tr).sub hMat).normSq (18 * (X 1 * X 1))
    [(5*X 0 ^ 2 + 5*X 1 ^ 2 - 5, X 0 * X 0 + X 1 * X 1, 1)] ⟨h, trivial⟩
end
end HigherRankBarrington
