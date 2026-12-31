import SpinorBarrington.Algebra
/-
Theorems H1.1 and H1.2: the closure window, its rational brackets, the single-input Lipschitz
bound, universal formula instability, the axial invariants, and the solvable-group obstruction.

All statements hold in an arbitrary ordered commutative ring `K` (for example the reals). Square
roots never appear: where a norm is needed it is a nonnegative element with prescribed square.
-/
universe u
set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace SpinorBarrington
open V3 Mat3

/-! ## The scalar window -/

section Window
variable {K : Type u} [ORing K]

/-- `2 c³ + 2 c² - 2 c - 1`; the window is `winPoly c ≤ 0`. -/
def winPoly (c : K) : K := 2 * (c * c * c) + 2 * (c * c) - 2 * c - 1

theorem winPoly_eq (c : K) : winPoly c = 1 - 2 * (1 - c) * ((1 + c) * (1 + c)) := by
  unfold winPoly; exact ring_eq [c]

/-- `c² ≤ 1` gives `-1 ≤ c ≤ 1`. -/
theorem abs_le_one {c : K} (h : c * c ≤ 1) : 0 ≤ 1 + c ∧ 0 ≤ 1 - c := by
  have h0 : c * c ≤ 1 * 1 := le_of_diff (sub_nonneg h) (ring_eq [c])
  have h1 := le_of_sq (.inl one_pos) h0
  have h2 : -c ≤ 1 := le_of_sq (.inl one_pos) (le_of_diff (sub_nonneg h) (ring_eq [c]))
  exact ⟨nn_of_eq (sub_nonneg h2) (ring_eq [c]), sub_nonneg h1⟩

/-- From `1 - 2 s⁴ (1 - d²) = c`, `c² + s² = 1` and `c ≠ 1`: `2 (1 - c)(1 + c)² (1 - d²) = 1`. -/
theorem window_closure {c s d : K} (hs : c * c + s * s = 1) (hc : c ≠ 1)
    (h : 1 - 2 * (s * s * (s * s)) * (1 - d * d) = c) :
    2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1 := by
  have e : s * s = 1 - c * c := lc1 [c, s] 1 hs
  rw [e] at h
  exact cancel (c := 1 - c) (fun e => hc (lc1 [c] (-1) e)) (lc1 [c, d] (-1) h)

/-- The window inequality `2 (1 - c)(1 + c)² ≥ 1`. -/
theorem window_ineq {c d : K} (hc : c * c ≤ 1)
    (h : 2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1) :
    1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) :=
  le_of_diff (nn_mul (nn_mul (nn_mul (.inl (lit_pos 2)) (abs_le_one hc).2) (sq_nn (1 + c)))
    (sq_nn d)) (lc1 [c, d] 1 h)

theorem winPoly_nonpos {c : K} (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) : winPoly c ≤ 0 := by
  rw [winPoly_eq]; exact le_of_diff (sub_nonneg h) (ring_eq [c])

/-- Cayley form: with `(1 + u) c = 1 - u` and `u > -1` the window is `(1 + u)³ ≤ 16 u`. -/
theorem cayley_window {c u : K} (hu : 0 < 1 + u) (e : (1 + u) * c = 1 - u) :
    1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) ↔ (1 + u) * (1 + u) * (1 + u) ≤ 16 * u := by
  have e1 : (1 + u) * (1 - c) = 2 * u := lc1 [u, c] (-1) e
  have e2 : (1 + u) * (1 + c) = 2 := lc1 [u, c] 1 e
  have key : (1 + u) * (1 + u) * (1 + u) * (2 * (1 - c) * ((1 + c) * (1 + c)) - 1) =
      16 * u - (1 + u) * (1 + u) * (1 + u) := by
    have k : (1 + u) * (1 + u) * (1 + u) * (2 * (1 - c) * ((1 + c) * (1 + c))) =
        2 * ((1 + u) * (1 - c)) * (((1 + u) * (1 + c)) * ((1 + u) * (1 + c))) := ring_eq [u, c]
    rw [e1, e2] at k
    exact lc1 [u, c] 1 k
  have hp := pos_mul (pos_mul hu hu) hu
  constructor
  · intro h; exact le_of_diff (nn_mul (.inl hp) (sub_nonneg h)) (by rw [key])
  · intro h; exact le_of_sub_nonneg (nn_of_mul_nn hp (nn_of_eq (sub_nonneg h) key))

/-! ### Rational root brackets -/

/-- Numerator of `winPoly (n / 10000)`: `10000³ · winPoly (n / 10000)`. -/
def winNum (n : Int) : Int :=
  2 * (n * n * n) + 2 * (n * n) * 10000 - 2 * n * (10000 * 10000) - 10000 * 10000 * 10000

/-- `winNum` really is the cleared numerator. -/
theorem winNum_spec (n : Int) (x : K) (h : 10000 * x = zc n) :
    10000 * 10000 * 10000 * winPoly x = zc (winNum n) := by
  unfold winNum winPoly
  rw [zc_sub, zc_sub, zc_add]
  simp only [zc_mul]
  rw [← h, show (zc 2 : K) = 2 from rfl, show (zc 10000 : K) = 10000 from rfl]
  exact ring_eq [x]

/-- Exact sign changes: `c₋ ∈ (-0.4031, -0.4030)`. -/
theorem bracket_minus : 0 < winNum (-4031) ∧ winNum (-4030) < 0 := by decide +kernel
/-- Exact sign changes: `c₊ ∈ (0.8546, 0.8547)`. -/
theorem bracket_plus : winNum 8546 < 0 ∧ 0 < winNum 8547 := by decide +kernel

/-- Every `c` in the closed unit interval satisfying the window lies strictly above `-0.4031`. -/
theorem window_lower {c : K} (hc : c * c ≤ 1)
    (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) : -4031 < 10000 * c := by
  cases lt_or_ge (-4031) (10000 * c) with
  | inl h1 => exact h1
  | inr h1 =>
    -- with `x = 1 + c ≤ 5969/10000`, `2 (2 - x) x² < 1`
    have hx := (abs_le_one hc).1
    have hx1 := (abs_le_one hc).2
    have hy : 0 ≤ 5969 - 10000 * (1 + c) := nn_of_eq (sub_nonneg h1) (ring_eq [c])
    have k1 : 0 ≤ 2 * (1 - c) * (1 + c) * (5969 - 10000 * (1 + c)) :=
      nn_mul (nn_mul (nn_mul (.inl (lit_pos 2)) hx1) hx) hy
    have k2 : 0 ≤ (5969 - 10000 * (1 + c)) * (14031 - 10000 * (1 + c)) :=
      nn_mul hy (nn_add hy (.inl (lit_pos 8062)) |> fun h => nn_of_eq h (ring_eq [c]))
    refine (lt_irrefl (0 : K) (pos_of_eq (add_pos_nn (lit_pos 180096418) (nn_add (nn_add
      (nn_mul (.inl (lit_pos 1000000000000)) (sub_nonneg h)) (nn_mul (.inl (lit_pos 100000000)) k1))
      (nn_mul (.inl (lit_pos 11938)) k2))) (ring_eq [c]))).elim
where
  /-- Local alias. -/
  lt_irrefl (a : K) : ¬ a < a := ORing.lt_irrefl a

/-- ... and strictly below `0.8547`. -/
theorem window_upper {c : K} (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) :
    10000 * c < 8547 := by
  cases lt_or_ge (10000 * c) 8547 with
  | inl h1 => exact h1
  | inr h1 =>
    have hy := sub_nonneg h1
    have hc : 0 ≤ 10000 * c := le_trans (.inl (lit_pos 8547)) h1
    have k1 := nn_mul (nn_mul hy hy) hy
    have k2 := nn_mul hy hy
    exact (ORing.lt_irrefl (0 : K) (pos_of_eq (add_pos_nn (lit_pos 361546646)
      (nn_add (nn_add (nn_add (nn_mul (.inl (lit_pos 1000000000000)) (sub_nonneg h))
        (nn_mul (.inl (lit_pos 2)) k1)) (nn_mul (.inl (lit_pos 71282)) k2))
        (nn_mul (.inl (lit_pos 580187254)) hy))) (ring_eq [c]))).elim

/-- `1 + 2 c > 0` for every rational bracket point. -/
theorem one_add_two_mul_pos {c : K} (h : -4031 < 10000 * c) : 0 < 1 + 2 * c :=
  pos_of_mul_pos (lit_pos 10000) (pos_of_eq (add_pos (add_pos (sub_pos h) (sub_pos h)) (lit_pos 1938))
    (ring_eq [c]))

/-- `1 + 2 c > 0` throughout the window. -/
theorem window_one_add_two_mul_pos {c : K} (hc : c * c ≤ 1)
    (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) : 0 < 1 + 2 * c :=
  one_add_two_mul_pos (window_lower hc h)

/-! ### Single-input Lipschitz lower bound -/

/-- `4 (1 - c²) > 1` in the window. -/
theorem lipschitz_gt_one {c : K} (hc : c * c < 1)
    (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) : 1 < 4 * (1 - c * c) := by
  have h1 := abs_le_one (.inl hc)
  have hc1 : 0 < 1 - c := by
    cases h1.2 with
    | inl h => exact h
    | inr h2 =>
      have : c = 1 := lc1 [c] 1 h2
      rw [this] at hc
      exact (ORing.lt_irrefl _ (lt_of_diff (sub_pos hc) (ring_eq [] : (1 : K) - 1 = 1 - 1 * 1))).elim
  exact lt_of_diff (add_nn_pos (sub_nonneg h) (pos_mul (pos_mul (lit_pos 2) (sub_pos hc)) hc1))
    (ring_eq [c])

/-- `4 (1 - c²) > 1.078`, i.e. `‖U‖₂² = ‖V‖₂² > 1.078 > 1.038²`. -/
theorem lipschitz_gt {c : K} (hc : c * c ≤ 1) (h : 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c))) :
    1078 < 1000 * (4 * (1 - c * c)) := by
  cases lt_or_ge (1078 : K) (1000 * (4 * (1 - c * c))) with
  | inl h1 => exact h1
  | inr h1 =>
    have hx := (abs_le_one hc).1
    have hu := window_upper h
    exact (ORing.lt_irrefl (0 : K) (pos_of_eq (add_pos_nn (add_pos_nn (lit_pos 6334)
      (nn_mul (.inl (lit_pos 1078)) (.inl (sub_pos hu))))
      (nn_add (nn_mul (.inl (lit_pos 20000000)) (sub_nonneg h))
        (nn_mul (nn_mul (.inl (lit_pos 10000)) hx) (sub_nonneg h1)))) (ring_eq [c]))).elim
theorem lipschitz_const : (1038 * 1038 : Int) < 1078 * 1000 := by decide +kernel

/-! ### The root-free formula inequality -/

/-- `d t ≤ e` as soon as `0 ≤ e`, `|d| ≤ m` and `m² t² ≤ e²`. -/
theorem mul_le_of_sq {d t e m : K} (he : 0 ≤ e) (hd : d * d ≤ m * m)
    (h : (m * t) * (m * t) ≤ e * e) : d * t ≤ e :=
  le_of_sq he (le_trans (le_of_diff (nn_mul (sub_nonneg hd) (sq_nn t)) (ring_eq [d, t, m])) h)

/-- **Theorem H1.2, scalar form.** With `p = sin δ_A`, `q = sin δ_B` and a nonnegative Gram
determinant, `(p + q)² ≥ 1 - d²`. -/
theorem formula_root_free {a1 b1 d p q : K} (hd : d * d ≤ 1) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hp2 : p * p = 1 - a1 * a1) (hq2 : q * q = 1 - b1 * b1)
    (hG : 0 ≤ 1 - d * d - a1 * a1 - b1 * b1 + 2 * d * a1 * b1) :
    1 - d * d ≤ (p + q) * (p + q) := by
  have hprod : (p * q) * (p * q) = (a1 * b1 - d) * (a1 * b1 - d) +
      (1 - d * d - a1 * a1 - b1 * b1 + 2 * d * a1 * b1) :=
    lc2 [a1, b1, d, p, q] (q * q) hp2 (1 - a1 * a1) hq2
  have hk : d * (a1 * b1 - d) ≤ p * q := mul_le_of_sq (m := 1) (nn_mul hp hq)
    (le_of_diff (sub_nonneg hd) (ring_eq [d]))
    (le_of_diff hG (lc1 [a1, b1, d, p, q] 1 hprod))
  exact le_of_diff (nn_add (nn_mul (.inl (lit_pos 2)) (sub_nonneg hk)) hG)
    (lc2 [a1, b1, d, p, q] 1 hp2 1 hq2)

/-- **Theorem H1.2, combined with closure**: `(2 s p + 2 s q)² (1 + c) ≥ 2`, that is
`(2 s p + 2 s q)² ≥ 2 / (1 + c) = 1 / cos² (θ/2)`. -/
theorem formula_instability_scalar {a1 b1 c s d p q : K} (hs : c * c + s * s = 1) (hc : 0 ≤ 1 + c)
    (hcl : 2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1)
    (hd : d * d ≤ 1) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hp2 : p * p = 1 - a1 * a1) (hq2 : q * q = 1 - b1 * b1)
    (hG : 0 ≤ 1 - d * d - a1 * a1 - b1 * b1 + 2 * d * a1 * b1) :
    2 ≤ (1 + c) * ((2 * s * p + 2 * s * q) * (2 * s * p + 2 * s * q)) := by
  have h := sub_nonneg (formula_root_free hd hp hq hp2 hq2 hG)
  refine le_of_diff (nn_mul (nn_mul (nn_mul (.inl (lit_pos 4)) hc) (sq_nn s)) h) ?_
  exact lc2 [c, s, d, p, q] (4 * (1 + c) * (1 - d * d)) hs 2 hcl
/-- The constant exceeds one: `2 > 1 + c` for `c < 1`. -/
theorem formula_const_gt_one {c : K} (h : c < 1) : 1 + c < 2 := lt_of_diff (sub_pos h) (ring_eq [c])
/-- Attainment at `a₁ = 1`, `b₁ = d`: then `p = 0` and `q² = 1 - d²`. -/
theorem formula_attained {d p q : K} (hp2 : p * p = 1 - 1 * 1) (hq2 : q * q = 1 - d * d) :
    p = 0 ∧ (p + q) * (p + q) = 1 - d * d := by
  have h : p = 0 := sq_eq_zero (lc1 [p] 1 hp2)
  refine ⟨h, ?_⟩
  rw [h]; exact lc1 [q, d] 1 hq2
end Window

/-! ## The commutator of two unit quaternions -/

section Commutator
variable {K : Type u} [CRing K]

/-- Coordinates in the frame `(A, B, A × B)`. -/
def fr (A B : V3 K) (x y w : K) : V3 K := ((A.smul x).add (B.smul y)).add ((cross A B).smul w)

theorem fr_1 (A B : V3 K) : fr A B 1 0 0 = A := by unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z]
theorem fr_2 (A B : V3 K) : fr A B 0 1 0 = B := by unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z]
theorem fr_3 (A B : V3 K) : fr A B 0 0 1 = cross A B := by
  unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z]
theorem fr_congr {A B : V3 K} {x y w x' y' w' : K} (h1 : x = x') (h2 : y = y') (h3 : w = w') :
    fr A B x y w = fr A B x' y' w' := by rw [h1, h2, h3]
theorem fr_sub (A B : V3 K) (x y w x' y' w' : K) :
    (fr A B x y w).sub (fr A B x' y' w') = fr A B (x - x') (y - y') (w - w') := by
  unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z, x, y, w, x', y', w']
theorem fr_add (A B : V3 K) (x y w x' y' w' : K) :
    (fr A B x y w).add (fr A B x' y' w') = fr A B (x + x') (y + y') (w + w') := by
  unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z, x, y, w, x', y', w']
theorem fr_dot (A B : V3 K) (x y w x' y' w' : K) :
    dot (fr A B x y w) (fr A B x' y' w') = x * x' * dot A A + (x * y' + y * x') * dot A B +
      y * y' * dot B B + w * w' * (dot A A * dot B B - dot A B * dot A B) := by
  unfold fr; sring [A.x, A.y, A.z, B.x, B.y, B.z, x, y, w, x', y', w']
theorem nsq_cross (A B : V3 K) :
    nsq (cross A B) = dot A A * dot B B - dot A B * dot A B := by
  sring [A.x, A.y, A.z, B.x, B.y, B.z]
theorem rotA (a b : Quat K) (x y w : K) :
    adMat a ⬝ᵥ fr a.vec b.vec x y w = fr a.vec b.vec
      ((a.w * a.w - dot a.vec a.vec) * x + 2 * (x * dot a.vec a.vec + y * dot a.vec b.vec) +
        2 * a.w * w * dot a.vec b.vec)
      ((a.w * a.w - dot a.vec a.vec) * y - 2 * a.w * w * dot a.vec a.vec)
      ((a.w * a.w - dot a.vec a.vec) * w + 2 * a.w * y) := by
  unfold fr; vring [a.w, a.x, a.y, a.z, b.x, b.y, b.z, x, y, w]
theorem rotB (a b : Quat K) (x y w : K) :
    adMat b ⬝ᵥ fr a.vec b.vec x y w = fr a.vec b.vec
      ((b.w * b.w - dot b.vec b.vec) * x + 2 * b.w * w * dot b.vec b.vec)
      ((b.w * b.w - dot b.vec b.vec) * y + 2 * (x * dot a.vec b.vec + y * dot b.vec b.vec) -
        2 * b.w * w * dot a.vec b.vec)
      ((b.w * b.w - dot b.vec b.vec) * w - 2 * b.w * x) := by
  unfold fr; vring [b.w, a.x, a.y, a.z, b.x, b.y, b.z, x, y, w]
theorem rotB_inv (a b : Quat K) (x y w : K) :
    adMat b.conj ⬝ᵥ fr a.vec b.vec x y w = fr a.vec b.vec
      ((b.w * b.w - dot b.vec b.vec) * x - 2 * b.w * w * dot b.vec b.vec)
      ((b.w * b.w - dot b.vec b.vec) * y + 2 * (x * dot a.vec b.vec + y * dot b.vec b.vec) +
        2 * b.w * w * dot a.vec b.vec)
      ((b.w * b.w - dot b.vec b.vec) * w + 2 * b.w * x) := by
  unfold fr; vring [b.w, a.x, a.y, a.z, b.x, b.y, b.z, x, y, w]
/-- Vector part of the commutator in the frame `(a, b, a × b)`. -/
theorem comm_vec (a b : Quat K) : (Quat.comm a b).vec = fr a.vec b.vec
    (2 * a.w * dot b.vec b.vec + 2 * b.w * dot a.vec b.vec)
    (-(2 * a.w * dot a.vec b.vec) - 2 * b.w * dot a.vec a.vec)
    (2 * (a.w * b.w - dot a.vec b.vec)) := by
  unfold fr; vring [a.w, a.x, a.y, a.z, b.w, b.x, b.y, b.z]
/-- Real part of the commutator, homogeneous form: `|a|²|b|² - 2 |a × b|²`. -/
theorem comm_re_hom (a b : Quat K) :
    (Quat.comm a b).w = a.nrm * b.nrm - 2 * nsq (cross a.vec b.vec) := by
  sring [a.w, a.x, a.y, a.z, b.w, b.x, b.y, b.z]
/-- `Re [a, b] = 1 - 2 |a × b|²` for unit quaternions. -/
theorem comm_re {a b : Quat K} (ha : a.nrm = 1) (hb : b.nrm = 1) :
    (Quat.comm a b).w = 1 - 2 * nsq (cross a.vec b.vec) := by
  rw [comm_re_hom, ha, hb]; generalize nsq (cross a.vec b.vec) = x; exact ring_eq [x]

/-- **Closure identity (H1.1).** For `a = (c, s A)`, `b = (c, s B)` with `c² + s² = 1`,
`|A|² = |B|² = 1`, `A · B = d`: `Re [a, b] = 1 - 2 s⁴ (1 - d²)`. -/
theorem closure_identity {c s d : K} {A B : V3 K} (hs : c * c + s * s = 1) (hA : dot A A = 1)
    (hB : dot B B = 1) (hd : dot A B = d) :
    (Quat.comm (Quat.mk' c (A.smul s)) (Quat.mk' c (B.smul s))).w =
      1 - 2 * (s * s * (s * s)) * (1 - d * d) := by
  have n : ∀ X : V3 K, dot X X = 1 → (Quat.mk' c (X.smul s)).nrm = 1 := fun X hX => by
    have e : (Quat.mk' c (X.smul s)).nrm = c * c + s * s * dot X X := by sring [c, s, X.x, X.y, X.z]
    rw [e, hX]; exact lc1 [c, s] 1 hs
  rw [comm_re (n A hA) (n B hB)]
  have e : nsq (cross (Quat.mk' c (A.smul s)).vec (Quat.mk' c (B.smul s)).vec) =
      s * s * (s * s) * (dot A A * dot B B - dot A B * dot A B) := by
    sring [c, s, A.x, A.y, A.z, B.x, B.y, B.z]
  rw [e, hA, hB, hd]; exact ring_eq [s, d]

/-- `‖(R_q - |q|²) w‖² = 4 |q|² (|v|² |w|² - (v·w)²)`, `v` the vector part of `q`. -/
theorem nsq_rot_sub (q : Quat K) (w : V3 K) :
    nsq ((adMat q ⬝ᵥ w).sub (w.smul q.nrm)) =
      4 * q.nrm * (dot q.vec q.vec * nsq w - dot q.vec w * dot q.vec w) := by
  sring [q.w, q.x, q.y, q.z, w.x, w.y, w.z]
theorem nsq_rot_sub_one {q : Quat K} (h : q.nrm = 1) (w : V3 K) :
    nsq ((adMat q ⬝ᵥ w).sub w) = 4 * (dot q.vec q.vec * nsq w - dot q.vec w * dot q.vec w) := by
  have e := nsq_rot_sub q w
  rw [h, show w.smul 1 = w by vring [w.x, w.y, w.z]] at e
  rw [e]; generalize dot q.vec q.vec * nsq w - dot q.vec w * dot q.vec w = x; exact ring_eq [x]
theorem dot_adMat (q : Quat K) (u v : V3 K) :
    dot (adMat q ⬝ᵥ u) (adMat q ⬝ᵥ v) = q.nrm * q.nrm * dot u v := by
  rw [dot_mulVec, ← mulVec_mul, adMat_orth, smul_mulVec, one_mulVec]
  generalize q.nrm * q.nrm = n
  sring [n, u.x, u.y, u.z, v.x, v.y, v.z]
end Commutator

/-! ## Commutator gates -/

section Gate
variable {K : Type u}

/-- A commutator gate `Φ(u, v) = [P u P⁻¹, Q v Q⁻¹]` with `FALSE = 1`, `TRUE = g ≠ ±1`,
`a = P g P⁻¹`, `b = Q g Q⁻¹` and `[a, b] = g`. The gauges `P`, `Q` enter through their rotation
matrices, so "conjugate to `g`" reads: equal real part, and `P` rotates `vec g` to `vec a`. -/
structure IsGate [CRing K] (a b g : Quat K) (P Q : Mat3 K) : Prop where
  ha : a.nrm = 1
  hb : b.nrm = 1
  hP : IsRot P
  hQ : IsRot Q
  closed : Quat.comm a b = g
  aw : a.w = g.w
  bw : b.w = g.w
  av : P ⬝ᵥ g.vec = a.vec
  bv : Q ⬝ᵥ g.vec = b.vec
  nontriv : g.vec ≠ V3.zero

/-- Unit quaternions `p, q, g` with `[p g p⁻¹, q g q⁻¹] = g`, `g ≠ ±1`, give a gate. -/
theorem IsGate.of_quat [CRing K] {p q g : Quat K} (hp : p.nrm = 1) (hq : q.nrm = 1)
    (hg : g.nrm = 1) (h : Quat.comm (Quat.ad p g) (Quat.ad q g) = g) (hn : g.vec ≠ V3.zero) :
    IsGate (Quat.ad p g) (Quat.ad q g) g (adMat p) (adMat q) := by
  have cn : ∀ r : Quat K, r.conj.nrm = r.nrm := fun r => by sring [r.w, r.x, r.y, r.z]
  have o1 : (1 : K) * 1 * 1 = 1 := ring_eq []
  have o2 : (1 : K) * g.w = g.w := ring_eq [g.w]
  refine ⟨?_, ?_, adMat_isRot hp, adMat_isRot hq, h, ?_, ?_, ?_, ?_, hn⟩
  · unfold Quat.ad; rw [nrm_mul, nrm_mul, cn, hp, hg, o1]
  · unfold Quat.ad; rw [nrm_mul, nrm_mul, cn, hq, hg, o1]
  · rw [ad_eq, hp]; exact o2
  · rw [ad_eq, hq]; exact o2
  · rw [ad_eq]; rfl
  · rw [ad_eq]; rfl

namespace IsGate
section Ring
variable [CRing K] {a b g : Quat K} {P Q : Mat3 K}

theorem mA (h : IsGate a b g P Q) : dot a.vec a.vec = 1 - g.w * g.w := by
  have e : dot a.vec a.vec = a.nrm - a.w * a.w := by sring [a.w, a.x, a.y, a.z]
  rw [e, h.ha, h.aw]
theorem mB (h : IsGate a b g P Q) : dot b.vec b.vec = 1 - g.w * g.w := by
  have e : dot b.vec b.vec = b.nrm - b.w * b.w := by sring [b.w, b.x, b.y, b.z]
  rw [e, h.hb, h.bw]
/-- Closure: `c = 1 - 2 ((1 - c²)² - (a·b)²)`. -/
theorem closure (h : IsGate a b g P Q) :
    g.w = 1 - 2 * ((1 - g.w * g.w) * (1 - g.w * g.w) - dot a.vec b.vec * dot a.vec b.vec) := by
  have e := comm_re h.ha h.hb
  rw [h.closed, nsq_cross, h.mA, h.mB] at e; exact e
/-- The axis `vec g` in the frame `(a, b, a × b)`. -/
theorem gvec (h : IsGate a b g P Q) : g.vec = fr a.vec b.vec
    (2 * g.w * (1 - g.w * g.w + dot a.vec b.vec)) (-(2 * g.w * (1 - g.w * g.w + dot a.vec b.vec)))
    (2 * (g.w * g.w - dot a.vec b.vec)) := by
  have e := comm_vec a b
  rw [h.closed, h.mA, h.mB, h.aw, h.bw] at e
  rw [e]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec]) rfl
theorem U_apply (h : IsGate a b g P Q) (v : V3 K) : gateU a b P ⬝ᵥ v =
    adMat b ⬝ᵥ (adMat a ⬝ᵥ ((adMat b.conj ⬝ᵥ (P ⬝ᵥ v)).sub (P ⬝ᵥ v))) := by
  unfold gateU
  rw [mulVec_mul, mulVec_mul, adMat_mul, mulVec_mul, sub_mulVec, h.hb, one_smul3, one_mulVec]
theorem V_apply (h : IsGate a b g P Q) (v : V3 K) : gateV a b Q ⬝ᵥ v =
    adMat b ⬝ᵥ ((adMat a ⬝ᵥ (Q ⬝ᵥ v)).sub (Q ⬝ᵥ v)) := by
  unfold gateV
  rw [h.ha, one_smul3, mulVec_mul, mulVec_mul, sub_mulVec, one_smul3, one_mulVec]
/-- `Uᵀ R_{ba} w = Pᵀ (R_b - 1) w`. -/
theorem UT_apply (h : IsGate a b g P Q) (w : V3 K) :
    (gateU a b P).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ w) = P.T ⬝ᵥ ((adMat b ⬝ᵥ w).sub w) := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  unfold gateU
  rw [T_mul, T_mul, mulVec_mul, mulVec_mul, ← mulVec_mul (adMat (b ⋆ a)).T, adMat_orth, nrm_mul,
    h.ha, h.hb, o, o, one_smul3, one_mulVec, adMat_conj]
  congr 1
  rw [show ((adMat b).T.sub Mat3.one).T = (adMat b).sub Mat3.one from rfl, sub_mulVec, one_mulVec]
/-- `Vᵀ R_{ba} w = -Qᵀ (R_a - 1) w`. -/
theorem VT_apply (h : IsGate a b g P Q) (w : V3 K) :
    (gateV a b Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ w) = (Q.T ⬝ᵥ ((adMat a ⬝ᵥ w).sub w)).neg := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  unfold gateV
  rw [h.ha, one_smul3, one_smul3, T_mul, T_mul, mulVec_mul, mulVec_mul, adMat_mul,
    mulVec_mul (adMat b), ← mulVec_mul (adMat b).T, adMat_orth, h.hb, o, one_smul3, one_mulVec,
    show ((adMat a).sub Mat3.one).T = (adMat a).T.sub Mat3.one from rfl, sub_mulVec, one_mulVec,
    ← mulVec_mul (adMat a).T, adMat_orth, h.ha, o, one_smul3, one_mulVec]
  generalize adMat a ⬝ᵥ w = r
  vring [Q.a11, Q.a12, Q.a13, Q.a21, Q.a22, Q.a23, Q.a31, Q.a32, Q.a33, r.x, r.y, r.z, w.x, w.y, w.z]

/-- `U (vec g)` in the frame. -/
theorem UZ (h : IsGate a b g P Q) : gateU a b P ⬝ᵥ g.vec = fr a.vec b.vec
    (-(2 * (4 * (g.w * g.w * g.w * g.w * g.w * g.w) - 8 * (g.w * g.w * g.w * g.w) -
      4 * (g.w * g.w) * (dot a.vec b.vec * dot a.vec b.vec) - 2 * (g.w * g.w) * dot a.vec b.vec +
      5 * (g.w * g.w) + 2 * (dot a.vec b.vec * dot a.vec b.vec) - 1)))
    (-(2 * (4 * (g.w * g.w * g.w * g.w) * dot a.vec b.vec - 2 * (g.w * g.w * g.w * g.w) -
      6 * (g.w * g.w) * dot a.vec b.vec + 2 * (g.w * g.w) -
      4 * (dot a.vec b.vec * dot a.vec b.vec * dot a.vec b.vec) + 3 * dot a.vec b.vec)))
    (2 * g.w * (4 * (g.w * g.w * g.w * g.w) - 6 * (g.w * g.w) -
      4 * (dot a.vec b.vec * dot a.vec b.vec) - 2 * dot a.vec b.vec + 3)) := by
  rw [h.U_apply, h.av]
  have e : (adMat b.conj ⬝ᵥ a.vec).sub a.vec =
      (adMat b.conj ⬝ᵥ fr a.vec b.vec 1 0 0).sub (fr a.vec b.vec 1 0 0) := by rw [fr_1]
  rw [e, rotB_inv, fr_sub, rotA, rotB, h.mA, h.mB, h.aw, h.bw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
/-- `V (vec g)` in the frame. -/
theorem VZ (h : IsGate a b g P Q) : gateV a b Q ⬝ᵥ g.vec = fr a.vec b.vec
    (-(2 * (2 * (g.w * g.w * g.w * g.w) - 2 * (g.w * g.w) * dot a.vec b.vec - 2 * (g.w * g.w) +
      dot a.vec b.vec)))
    (-(2 * (2 * (g.w * g.w) * dot a.vec b.vec - g.w * g.w -
      2 * (dot a.vec b.vec * dot a.vec b.vec) + 1)))
    (2 * g.w * (2 * (g.w * g.w) - 2 * dot a.vec b.vec - 1)) := by
  rw [h.V_apply, h.bv]
  have e : (adMat a ⬝ᵥ b.vec).sub b.vec =
      (adMat a ⬝ᵥ fr a.vec b.vec 0 1 0).sub (fr a.vec b.vec 0 1 0) := by rw [fr_2]
  rw [e, rotA, fr_sub, rotB, h.mA, h.mB, h.aw, h.bw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])

/-- Scaled axial invariant: `Z · U Z = 2 c (1 - c)`, `Z = vec g = s z`. -/
theorem Z_UZ (h : IsGate a b g P Q) :
    dot g.vec (gateU a b P ⬝ᵥ g.vec) = 2 * g.w * (1 - g.w) := by
  rw [h.UZ]
  conv => lhs; arg 1; rw [h.gvec]
  rw [fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] (2 * g.w) h.closure
/-- Scaled axial invariant: `Z · V Z = 2 c (1 - c)`. -/
theorem Z_VZ (h : IsGate a b g P Q) :
    dot g.vec (gateV a b Q ⬝ᵥ g.vec) = 2 * g.w * (1 - g.w) := by
  rw [h.VZ]
  conv => lhs; arg 1; rw [h.gvec]
  rw [fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] (2 * g.w) h.closure
/-- `|U Z|² = 2 (1 - c)`. -/
theorem nsq_UZ (h : IsGate a b g P Q) : nsq (gateU a b P ⬝ᵥ g.vec) = 2 * (1 - g.w) := by
  unfold nsq; rw [h.UZ, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] 2 h.closure
/-- `|V Z|² = 2 (1 - c)`. -/
theorem nsq_VZ (h : IsGate a b g P Q) : nsq (gateV a b Q ⬝ᵥ g.vec) = 2 * (1 - g.w) := by
  unfold nsq; rw [h.VZ, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] 2 h.closure
/-- `Z · S Z = 4 c (1 - c)`. -/
theorem Z_SZ (h : IsGate a b g P Q) :
    dot g.vec (gateS a b P Q ⬝ᵥ g.vec) = 4 * g.w * (1 - g.w) := by
  unfold gateS
  rw [add_mulVec]
  have e : ∀ u v w : V3 K, dot u (v.add w) = dot u v + dot u w := fun u v w => by
    sring [u.x, u.y, u.z, v.x, v.y, v.z, w.x, w.y, w.z]
  rw [e, h.Z_UZ, h.Z_VZ]; exact ring_eq [g.w]
end Ring

section Ordered
variable [ORing K] {a b g : Quat K} {P Q : Mat3 K}

theorem nsq_nn (v : V3 K) : 0 ≤ nsq v := nn_add (nn_add (sq_nn _) (sq_nn _)) (sq_nn _)
theorem nsq_eq_zero {v : V3 K} (h : nsq v = 0) : v = V3.zero := by
  have h1 := left_zero (nn_add (sq_nn v.x) (sq_nn v.y)) (sq_nn v.z) h
  have hz : v.z * v.z = 0 := left_zero (sq_nn v.z) (nn_add (sq_nn v.x) (sq_nn v.y))
    ((CSemi.add_comm _ _).trans h)
  have hy : v.y * v.y = 0 := left_zero (sq_nn v.y) (sq_nn v.x) ((CSemi.add_comm _ _).trans h1)
  exact ext' (sq_eq_zero (left_zero (sq_nn _) (sq_nn _) h1)) (sq_eq_zero hy) (sq_eq_zero hz)

/-- `|vec g|² = 1 - c²`. -/
theorem nsq_g (h : IsGate a b g P Q) : nsq g.vec = 1 - g.w * g.w := by
  rw [← h.mA, ← h.av, dot_mulVec, ← mulVec_mul, h.hP.orth, one_mulVec]; rfl
theorem m_pos (h : IsGate a b g P Q) : 0 < 1 - g.w * g.w := by
  rw [← h.nsq_g]
  cases nsq_nn g.vec with
  | inl h1 => exact h1
  | inr h1 => exact absurd (nsq_eq_zero h1.symm) h.nontriv
theorem c_bounds (h : IsGate a b g P Q) : 0 < 1 + g.w ∧ 0 < 1 - g.w := by
  have hm := h.m_pos
  have hc := abs_le_one (.inl (lt_of_sub_pos hm))
  have hp : 0 < (1 + g.w) * (1 - g.w) := pos_of_eq hm (ring_eq [g.w])
  constructor
  · cases hc.1 with
    | inl h => exact h
    | inr h => rw [← h] at hp; exact (ORing.lt_irrefl (0 : K) (pos_of_eq hp (ring_eq [g.w]))).elim
  · cases hc.2 with
    | inl h => exact h
    | inr h => rw [← h] at hp; exact (ORing.lt_irrefl (0 : K) (pos_of_eq hp (ring_eq [g.w]))).elim
/-- `2 |a × b|² = 1 - c`. -/
theorem two_N (h : IsGate a b g P Q) : 2 * ((1 - g.w * g.w) * (1 - g.w * g.w) -
    dot a.vec b.vec * dot a.vec b.vec) = 1 - g.w := lc1 [g.w, dot a.vec b.vec] 1 h.closure

/-- **Theorem H1.1 for gates**: every gate satisfies `2 (1 - c)(1 + c)² ≥ 1`. -/
theorem window (h : IsGate a b g P Q) :
    1 ≤ 2 * (1 - g.w) * ((1 + g.w) * (1 + g.w)) := by
  have h1 := h.c_bounds.2
  refine le_of_sub_nonneg (nn_of_mul_nn h1 (nn_of_eq (nn_mul (.inl (lit_pos 2))
    (sq_nn (dot a.vec b.vec))) ?_))
  exact lc1 [g.w, dot a.vec b.vec] 1 h.two_N
/-- Every gate has `-0.4031 < c < 0.8547`. -/
theorem window_bracket (h : IsGate a b g P Q) : -4031 < 10000 * g.w ∧ 10000 * g.w < 8547 :=
  ⟨window_lower (.inl (lt_of_sub_pos h.m_pos)) h.window, window_upper h.window⟩

/-- `|U x|² = 4 ((1 - c²) |x|² - (b · P x)²)`: the operator norm is `2 s`, attained when
`P x ⟂ b`. -/
theorem nsq_U (h : IsGate a b g P Q) (x : V3 K) : nsq (gateU a b P ⬝ᵥ x) =
    4 * ((1 - g.w * g.w) * nsq x - dot b.vec (P ⬝ᵥ x) * dot b.vec (P ⬝ᵥ x)) := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  have ol : ∀ x : K, 1 * x = x := fun x => ring_eq [x]
  have hb' : b.conj.nrm = 1 := by rw [← h.hb]; sring [b.w, b.x, b.y, b.z]
  have e : nsq (P ⬝ᵥ x) = nsq x := by
    unfold nsq; rw [dot_mulVec, ← mulVec_mul, h.hP.orth, one_mulVec]
  rw [h.U_apply]
  unfold nsq
  rw [dot_adMat, dot_adMat, h.ha, h.hb, o, ol, ol]
  have k := nsq_rot_sub_one hb' (P ⬝ᵥ x)
  unfold nsq at k e
  rw [k, e, ← h.mB]
  have e1 : dot b.conj.vec b.conj.vec = dot b.vec b.vec := by sring [b.x, b.y, b.z]
  generalize P ⬝ᵥ x = w
  have e2 : dot b.conj.vec w * dot b.conj.vec w = dot b.vec w * dot b.vec w := by
    sring [b.x, b.y, b.z, w.x, w.y, w.z]
  rw [e1, e2]
/-- The same for `V`. -/
theorem nsq_V (h : IsGate a b g P Q) (x : V3 K) : nsq (gateV a b Q ⬝ᵥ x) =
    4 * ((1 - g.w * g.w) * nsq x - dot a.vec (Q ⬝ᵥ x) * dot a.vec (Q ⬝ᵥ x)) := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  have ol : ∀ x : K, 1 * x = x := fun x => ring_eq [x]
  have e : nsq (Q ⬝ᵥ x) = nsq x := by
    unfold nsq; rw [dot_mulVec, ← mulVec_mul, h.hQ.orth, one_mulVec]
  rw [h.V_apply]
  unfold nsq
  rw [dot_adMat, h.hb, o, ol]
  have k := nsq_rot_sub_one h.ha (Q ⬝ᵥ x)
  unfold nsq at k e
  rw [k, e, ← h.mA]
/-- **Single-input Lipschitz bound**: on every nonzero `x` with `P x ⟂ b`, `|U x|² > 1.078 |x|²`. -/
theorem U_expands (h : IsGate a b g P Q) {x : V3 K} (hx : x ≠ V3.zero)
    (hp : dot b.vec (P ⬝ᵥ x) = 0) : 1078 * nsq x < 1000 * nsq (gateU a b P ⬝ᵥ x) := by
  have hn : 0 < nsq x := by
    cases nsq_nn x with
    | inl h1 => exact h1
    | inr h1 => exact absurd (nsq_eq_zero h1.symm) hx
  rw [h.nsq_U, hp]
  exact lt_of_diff (pos_mul (sub_pos (lipschitz_gt (.inl (lt_of_sub_pos h.m_pos)) h.window)) hn)
    (ring_eq [g.w, nsq x])
/-- The same for `V`: on every nonzero `x` with `Q x ⟂ a`. -/
theorem V_expands (h : IsGate a b g P Q) {x : V3 K} (hx : x ≠ V3.zero)
    (hp : dot a.vec (Q ⬝ᵥ x) = 0) : 1078 * nsq x < 1000 * nsq (gateV a b Q ⬝ᵥ x) := by
  have hn : 0 < nsq x := by
    cases nsq_nn x with
    | inl h1 => exact h1
    | inr h1 => exact absurd (nsq_eq_zero h1.symm) hx
  rw [h.nsq_V, hp]
  exact lt_of_diff (pos_mul (sub_pos (lipschitz_gt (.inl (lt_of_sub_pos h.m_pos)) h.window)) hn)
    (ring_eq [g.w, nsq x])

/-! ### Axial invariants, normalised -/

/-- For the unit axis `z` with `s z = vec g`: `(1 + c) (z · U z) = 2 c`. -/
theorem axial_U (h : IsGate a b g P Q) {s : K} {z : V3 K} (hz : z.smul s = g.vec)
    (hs : s * s = 1 - g.w * g.w) : (1 + g.w) * dot z (gateU a b P ⬝ᵥ z) = 2 * g.w := by
  have e := h.Z_UZ
  rw [← hz, mulVec_smul] at e
  generalize gateU a b P ⬝ᵥ z = r at e ⊢
  have e2 : dot (z.smul s) (r.smul s) = s * s * dot z r := by
    sring [s, z.x, z.y, z.z, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, dot z r] 1 e)
/-- `(1 + c) (z · V z) = 2 c`. -/
theorem axial_V (h : IsGate a b g P Q) {s : K} {z : V3 K} (hz : z.smul s = g.vec)
    (hs : s * s = 1 - g.w * g.w) : (1 + g.w) * dot z (gateV a b Q ⬝ᵥ z) = 2 * g.w := by
  have e := h.Z_VZ
  rw [← hz, mulVec_smul] at e
  generalize gateV a b Q ⬝ᵥ z = r at e ⊢
  have e2 : dot (z.smul s) (r.smul s) = s * s * dot z r := by
    sring [s, z.x, z.y, z.z, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, dot z r] 1 e)
/-- `(1 + c) (z · S z) = 4 c`. -/
theorem axial_S (h : IsGate a b g P Q) {s : K} {z : V3 K} (hz : z.smul s = g.vec)
    (hs : s * s = 1 - g.w * g.w) : (1 + g.w) * dot z (gateS a b P Q ⬝ᵥ z) = 4 * g.w := by
  unfold gateS; rw [add_mulVec]
  have e1 := h.axial_U hz hs
  have e2 := h.axial_V hz hs
  generalize gateU a b P ⬝ᵥ z = u at *
  generalize gateV a b Q ⬝ᵥ z = v at *
  have e3 : dot z (u.add v) = dot z u + dot z v := by
    sring [z.x, z.y, z.z, u.x, u.y, u.z, v.x, v.y, v.z]
  rw [e3]; exact lc2 [g.w, dot z u, dot z v] 1 e1 1 e2
/-- `(1 + c) |U z|² = 2`. -/
theorem axial_nsq_U (h : IsGate a b g P Q) {s : K} {z : V3 K} (hz : z.smul s = g.vec)
    (hs : s * s = 1 - g.w * g.w) : (1 + g.w) * nsq (gateU a b P ⬝ᵥ z) = 2 := by
  have e := h.nsq_UZ
  rw [← hz, mulVec_smul] at e
  generalize gateU a b P ⬝ᵥ z = r at e ⊢
  have e2 : nsq (r.smul s) = s * s * nsq r := by sring [s, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, nsq r] 1 e)
/-- `(1 + c) |V z|² = 2`. -/
theorem axial_nsq_V (h : IsGate a b g P Q) {s : K} {z : V3 K} (hz : z.smul s = g.vec)
    (hs : s * s = 1 - g.w * g.w) : (1 + g.w) * nsq (gateV a b Q ⬝ᵥ z) = 2 := by
  have e := h.nsq_VZ
  rw [← hz, mulVec_smul] at e
  generalize gateV a b Q ⬝ᵥ z = r at e ⊢
  have e2 : nsq (r.smul s) = s * s * nsq r := by sring [s, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, nsq r] 1 e)

/-! ### Theorem H1.2 for gates -/

/-- **Theorem H1.2 (universal formula instability).** For every gate, every gauge and every
covector `y`, if `nU = ‖Uᵀ y‖` and `nV = ‖Vᵀ y‖` (nonnegative elements with these squares), then
`(1 + c) (nU + nV)² ≥ 2 |y|²`, i.e. `‖Uᵀ y‖ + ‖Vᵀ y‖ ≥ ‖y‖ / cos (θ/2)`. -/
theorem formula_instability (h : IsGate a b g P Q) (y : V3 K) {nU nV : K} (hU0 : 0 ≤ nU)
    (hV0 : 0 ≤ nV) (hU : nU * nU = nsq ((gateU a b P).T ⬝ᵥ y))
    (hV : nV * nV = nsq ((gateV a b Q).T ⬝ᵥ y)) :
    2 * nsq y ≤ (1 + g.w) * ((nU + nV) * (nU + nV)) := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  -- `y = R_{ba} w`
  have hy : adMat (b ⋆ a) ⬝ᵥ ((adMat (b ⋆ a)).T ⬝ᵥ y) = y := by
    rw [← mulVec_mul, adMat_orth', nrm_mul, h.ha, h.hb, o, o, one_smul3, one_mulVec]
  generalize (adMat (b ⋆ a)).T ⬝ᵥ y = w at hy
  have hn : nsq y = nsq w := by
    rw [← hy]; unfold nsq; rw [dot_adMat, nrm_mul, h.ha, h.hb, o, o]
    generalize dot w w = x; exact ring_eq [x]
  have hUw : nU * nU = 4 * ((1 - g.w * g.w) * nsq w - dot b.vec w * dot b.vec w) := by
    rw [hU, ← hy, h.UT_apply]; unfold nsq
    rw [h.hP.dot_T, ← h.mB]; exact nsq_rot_sub_one h.hb w
  have hVw : nV * nV = 4 * ((1 - g.w * g.w) * nsq w - dot a.vec w * dot a.vec w) := by
    rw [hV, ← hy, h.VT_apply]
    have e : ∀ v : V3 K, nsq v.neg = nsq v := fun v => by sring [v.x, v.y, v.z]
    rw [e]; unfold nsq
    rw [h.hQ.dot_T, ← h.mA]; exact nsq_rot_sub_one h.ha w
  -- the Gram determinant of `(w, a, b)` is a square
  have hG : 0 ≤ nsq w * ((1 - g.w * g.w) * (1 - g.w * g.w) - dot a.vec b.vec * dot a.vec b.vec) -
      (1 - g.w * g.w) * (dot b.vec w * dot b.vec w) - (1 - g.w * g.w) * (dot a.vec w * dot a.vec w) +
      2 * dot a.vec b.vec * (dot a.vec w * dot b.vec w) := by
    have e : ∀ A B : V3 K, dot w (cross A B) * dot w (cross A B) =
        nsq w * (dot A A * dot B B - dot A B * dot A B) - dot A A * (dot B w * dot B w) -
          dot B B * (dot A w * dot A w) + 2 * dot A B * (dot A w * dot B w) := fun A B => by
      sring [w.x, w.y, w.z, A.x, A.y, A.z, B.x, B.y, B.z]
    have k := e a.vec b.vec
    rw [h.mA, h.mB] at k
    exact nn_of_eq (sq_nn (dot w (cross a.vec b.vec))) k.symm
  have hm := h.m_pos
  have hd : dot a.vec b.vec * dot a.vec b.vec ≤ (1 - g.w * g.w) * (1 - g.w * g.w) :=
    le_of_sub_nonneg (nn_of_mul_nn (lit_pos 2) (nn_of_eq (.inl h.c_bounds.2) h.two_N))
  have hN := h.two_N
  have hc := h.c_bounds.2
  have hww := nsq_nn w
  rw [hn]
  generalize nsq w = n at *
  generalize dot a.vec w = α at *
  generalize dot b.vec w = β at *
  generalize dot a.vec b.vec = d at *
  have hprod : (nU * nV) * (nU * nV) = 16 * ((α * β - d * n) * (α * β - d * n)) + 16 * (n *
      (n * ((1 - g.w * g.w) * (1 - g.w * g.w) - d * d) - (1 - g.w * g.w) * (β * β) -
      (1 - g.w * g.w) * (α * α) + 2 * d * (α * β))) :=
    lc2 [g.w, nU, nV, n, α, β, d] (nV * nV) hUw (4 * ((1 - g.w * g.w) * n - β * β)) hVw
  have hk : d * (4 * (α * β - d * n)) ≤ (1 - g.w * g.w) * (nU * nV) :=
    mul_le_of_sq (nn_mul (.inl hm) (nn_mul hU0 hV0)) hd
      (le_of_diff (nn_mul (nn_mul (.inl (lit_pos 16)) (sq_nn (1 - g.w * g.w))) (nn_mul hww hG))
        (lc1 [g.w, nU, nV, n, α, β, d] ((1 - g.w * g.w) * (1 - g.w * g.w)) hprod))
  -- multiply the claim by `1 - c > 0`
  refine le_of_sub_nonneg (nn_of_mul_nn hc (nn_of_eq (nn_add (nn_mul (.inl (lit_pos 2))
    (sub_nonneg hk)) (nn_mul (.inl (lit_pos 4)) hG)) ?_))
  exact lc3 [g.w, nU, nV, n, α, β, d] (1 - g.w * g.w) hUw (1 - g.w * g.w) hVw (2 * n) hN

/-- **Attainment** at `y = R_{ba} a`: `Vᵀ y = 0` and `(1 + c) |Uᵀ y|² = 2 |y|²`. -/
theorem formula_attained_a (h : IsGate a b g P Q) :
    (gateV a b Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec) = V3.zero ∧
    (1 + g.w) * nsq ((gateU a b P).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec)) =
      2 * nsq (adMat (b ⋆ a) ⬝ᵥ a.vec) := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  constructor
  · rw [h.VT_apply]
    have e : (adMat a ⬝ᵥ a.vec).sub a.vec = a.vec.smul (a.nrm - 1) := by
      vring [a.w, a.x, a.y, a.z]
    rw [e, h.ha]
    vring [Q.a11, Q.a12, Q.a13, Q.a21, Q.a22, Q.a23, Q.a31, Q.a32, Q.a33, a.x, a.y, a.z]
  · rw [h.UT_apply]; unfold nsq
    rw [h.hP.dot_T, dot_adMat, nrm_mul, h.ha, h.hb, o, o]
    have k := nsq_rot_sub_one h.hb a.vec
    unfold nsq at k
    rw [k, dot_comm b.vec a.vec, h.mA, h.mB]
    exact lc1 [g.w, dot a.vec b.vec] (2 * (1 + g.w)) h.two_N
end Ordered
end IsGate
end Gate

/-! ## The solvable-group obstruction -/

/-- A group, with the minimal one-sided axioms. -/
class Grp (G : Type u) where
  mul : G → G → G
  one : G
  inv : G → G
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  inv_mul : ∀ a, mul (inv a) a = one

namespace Grp
variable {G : Type u} [Grp G]

theorem mul_left_cancel {a b c : G} (h : mul a b = mul a c) : b = c := by
  have h2 : mul (inv a) (mul a b) = mul (inv a) (mul a c) := by rw [h]
  rw [← mul_assoc, ← mul_assoc, inv_mul, one_mul, one_mul] at h2; exact h2
theorem mul_inv (a : G) : mul a (inv a) = one := by
  apply mul_left_cancel (a := inv a)
  rw [← mul_assoc, inv_mul, one_mul]
  apply mul_left_cancel (a := inv (inv a))
  rw [inv_mul, ← mul_assoc, inv_mul, one_mul]
theorem mul_one (a : G) : mul a one = a := by
  rw [← inv_mul a, ← mul_assoc, mul_inv, one_mul]
theorem inv_unique {a b : G} (h : mul a b = one) : b = inv a :=
  mul_left_cancel (h.trans (mul_inv a).symm)
theorem inv_inv (a : G) : inv (inv a) = a := (inv_unique (inv_mul a)).symm
theorem inv_mul_rev (a b : G) : inv (mul a b) = mul (inv b) (inv a) := by
  refine (inv_unique ?_).symm
  rw [mul_assoc, ← mul_assoc b, mul_inv, one_mul, mul_inv]
theorem inv_one : inv (one : G) = one := (inv_unique (one_mul one)).symm

/-- `x g x⁻¹`. -/
def cj (x g : G) : G := mul (mul x g) (inv x)
/-- `a b a⁻¹ b⁻¹`. -/
def cm (a b : G) : G := mul (mul a b) (mul (inv a) (inv b))

theorem cj_mul (x a b : G) : cj x (mul a b) = mul (cj x a) (cj x b) := by
  unfold cj
  rw [mul_assoc (mul x a), ← mul_assoc (inv x) (mul x b), ← mul_assoc (inv x), inv_mul, one_mul,
    ← mul_assoc, ← mul_assoc]
theorem cj_one (x : G) : cj x one = one := by unfold cj; rw [mul_one, mul_inv]
theorem cj_inv (x a : G) : cj x (inv a) = inv (cj x a) :=
  inv_unique (by rw [← cj_mul, mul_inv, cj_one])
theorem cj_cj (x y a : G) : cj x (cj y a) = cj (mul x y) a := by
  unfold cj; rw [inv_mul_rev, ← mul_assoc, ← mul_assoc, ← mul_assoc]
theorem cj_cm (x a b : G) : cj x (cm a b) = cm (cj x a) (cj x b) := by
  unfold cm; rw [cj_mul, cj_mul, cj_mul, cj_inv, cj_inv]
theorem one_cj (a : G) : cj one a = a := by unfold cj; rw [inv_one, mul_one, one_mul]

/-- The normal closure of `g`. -/
inductive NClos (g : G) : G → Prop where
  | conj (x : G) : NClos g (cj x g)
  | one : NClos g Grp.one
  | mul {x y : G} : NClos g x → NClos g y → NClos g (Grp.mul x y)
  | inv {x : G} : NClos g x → NClos g (Grp.inv x)

/-- The commutator subgroup `[N, N]` of a subset `N`. -/
inductive Der (N : G → Prop) : G → Prop where
  | comm {x y : G} : N x → N y → Der N (cm x y)
  | one : Der N Grp.one
  | mul {x y : G} : Der N x → Der N y → Der N (Grp.mul x y)
  | inv {x : G} : Der N x → Der N (Grp.inv x)

theorem NClos.normal {g x : G} (y : G) (h : NClos g x) : NClos g (cj y x) := by
  induction h with
  | conj z => rw [cj_cj]; exact .conj _
  | one => rw [cj_one]; exact .one
  | mul _ _ h1 h2 => rw [cj_mul]; exact .mul h1 h2
  | inv _ h1 => rw [cj_inv]; exact .inv h1
theorem Der.normal {N : G → Prop} (hN : ∀ x y, N x → N (cj y x)) {x : G} (y : G) (h : Der N x) :
    Der N (cj y x) := by
  induction h with
  | comm h1 h2 => rw [cj_cm]; exact .comm (hN _ _ h1) (hN _ _ h2)
  | one => rw [cj_one]; exact .one
  | mul _ _ h1 h2 => rw [cj_mul]; exact .mul h1 h2
  | inv _ h1 => rw [cj_inv]; exact .inv h1
theorem Der.mono {N M : G → Prop} (h : ∀ x, N x → M x) {x : G} (hx : Der N x) : Der M x := by
  induction hx with
  | comm h1 h2 => exact .comm (h _ h1) (h _ h2)
  | one => exact .one
  | mul _ _ h1 h2 => exact .mul h1 h2
  | inv _ h1 => exact .inv h1

/-- **Closure forces membership in `[N, N]`.** If `g = [a, b]` with `a`, `b` conjugate to `g`, then
`g ∈ [N, N]`, `N` the normal closure of `g`. -/
theorem mem_der_of_closed {g p q : G} (h : cm (cj p g) (cj q g) = g) : Der (NClos g) g := by
  have h2 : Der (NClos g) (cm (cj p g) (cj q g)) := .comm (.conj p) (.conj q)
  rw [h] at h2; exact h2
/-- ... so the normal closure is perfect: `N = [N, N]`. -/
theorem nclos_perfect {g p q : G} (h : cm (cj p g) (cj q g) = g) (x : G) :
    NClos g x ↔ Der (NClos g) x := by
  constructor
  · intro hx
    induction hx with
    | conj y => exact (mem_der_of_closed h).normal (fun _ y h => h.normal y) y
    | one => exact .one
    | mul _ _ h1 h2 => exact .mul h1 h2
    | inv _ h1 => exact .inv h1
  · intro hx
    induction hx with
    | comm h1 h2 => exact .mul (.mul h1 h2) (.mul (.inv h1) (.inv h2))
    | one => exact .one
    | mul _ _ h1 h2 => exact .mul h1 h2
    | inv _ h1 => exact .inv h1

/-- The derived series of `G`. -/
def derived : Nat → G → Prop
  | 0 => fun _ => True
  | n + 1 => Der (derived n)
/-- **Solvable obstruction.** If the derived series of `G` reaches the trivial group, then the only
`g` with `g = [p g p⁻¹, q g q⁻¹]` is `g = 1`. -/
theorem solvable_obstruction {g p q : G} (h : cm (cj p g) (cj q g) = g) (n : Nat)
    (hn : ∀ x : G, derived n x → x = one) : g = one := by
  have key : ∀ m, ∀ x : G, NClos g x → derived m x := fun m => by
    induction m with
    | zero => exact fun _ _ => trivial
    | succ m ih => exact fun x hx => ((nclos_perfect h x).1 hx).mono ih
  have hg : NClos g g := by have h1 := NClos.conj (g := g) one; rw [one_cj] at h1; exact h1
  exact hn g (key n g hg)
end Grp

end SpinorBarrington
