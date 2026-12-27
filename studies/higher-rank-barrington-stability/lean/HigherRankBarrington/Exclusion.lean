import HigherRankBarrington.MinorSwapOne
import HigherRankBarrington.MinorSwapTwo
import HigherRankBarrington.MinorSwapThree
import HigherRankBarrington.MinorCycle
/-
Theorem H2.4: the transposition and three-cycle strata have rank at least five.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [ORing K]

theorem Cx.mul_eq_zero {a b : Cx K} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  cases Cx.eq_zero_or a with
  | inl e => exact .inl e
  | inr ha =>
    cases Cx.eq_zero_or b with
    | inl e => exact .inr e
    | inr hb =>
      have k := mul_pos ha hb
      rw [← Cx.normSq_mul, h] at k
      have z : ((0 : Cx K)).normSq = 0 := ring_eq (a := (0 : K) * 0 + 0 * 0) (b := 0) []
      rw [z] at k
      exact absurd k (lt_irrefl _)

theorem Cx.mul_ne_zero {a b : Cx K} (h : a ≠ 0) (h' : b ≠ 0) : a * b ≠ 0 := fun e =>
  (Cx.mul_eq_zero e).elim h h'

theorem Cx.lit_ne (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (no_index (OfNat.ofNat n) : Cx K) ≠ 0 := by
  intro e
  exact HigherRankBarrington.lit_ne (K := K) n h (congrArg Cx.re e)

theorem Cx.cancel {a b : Cx K} (h : a ≠ 0) (e : a * b = 0) : b = 0 := (Cx.mul_eq_zero e).resolve_left h

theorem Cx.pow_ne {a : Cx K} (h : a ≠ 0) : ∀ n : Nat, npow a n ≠ 0
  | 0 => Cx.lit_ne 1
  | n + 1 => Cx.mul_ne_zero (Cx.pow_ne h n) h

end

section
variable {K : Type u} [CRing K]

theorem swap_elim_one {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0)
    (e2 : h * (2 * (x * y) - x * z - y * z) + i * ((x - y) * z) = 0) : 2 * h * (x * y - z * z) = 0 :=
  lc2 [h, i, x, y, z] z e1 1 e2

theorem swap_elim_two {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0) (e3 : x * y - z * z = 0) :
    (x - z) * ((h - i) * x - (h + i) * z) = 0 :=
  lc2 [h, i, x, y, z] x e1 (-(h + i)) e3

theorem swap_elim_three {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0) (e3 : x * y - z * z = 0) :
    (y - z) * ((h + i) * y - (h - i) * z) = 0 :=
  lc2 [h, i, x, y, z] y e1 (-(h - i)) e3

theorem swap_mixing {h i : K} (hi : i * i = -1) (e : h - i = 0) : h * h + 1 = 0 :=
  lc2 [h, i] (h + i) e 1 hi

theorem swap_ratio_one {h i x z : K} (hi : i * i = -1) (e4 : (h - i) * x - (h + i) * z = 0) :
    (h * h + 1) * x = z * ((h + i) * (h + i)) := lc2 [h, i, x, z] (h + i) e4 x hi
theorem swap_ratio_two {h i y z : K} (hi : i * i = -1) (e5 : (h + i) * y - (h - i) * z = 0) :
    (h * h + 1) * y = z * ((h - i) * (h - i)) := lc2 [h, i, y, z] (h - i) e5 y hi

/-- At the eigenvalue ratio forced by the first two minors, the third minor is a nonzero multiple of `z^10`. -/
theorem swap_forced {h i x y z : K} (hi : i * i = -1) (e4 : (h - i) * x - (h + i) * z = 0)
    (e5 : (h + i) * y - (h - i) * z = 0) (m : det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 = 0) :
    npow z 10 * (262144 * npow h 3 * (npow (h * h - 1) 3 * npow (h * h + 1) 4) * (h - i)) = 0 := by
  have s := transposition_minor_scale h i x y z (h * h + 1)
  have s' := transposition_minor_scale h i ((h + i) * (h + i)) ((h - i) * (h - i)) (h * h + 1) z
  rw [m, swap_ratio_one hi e4, swap_ratio_two hi e5, mul_comm (h * h + 1) z, s'] at s
  rw [transposition_minor_three hi] at s
  exact s.trans (mul_zero' _)

theorem unit_ne {x x' : K} (h : x * x' = 1) (e : x = 0) : (1 : K) = 0 := by
  rw [e] at h; exact lc1 [x'] (-1) h

theorem cycle_rearranged {x y : K} (m : -(2916 * (x * y * 1) * ((x - y) * (x - y)) * (x - 1) *
    ((x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1))) = 0) :
    2916 * (x * y * 1) * ((x - y) * (x - y)) * (x - 1) * ((x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1)) = 0 :=
  lc1 [2916 * (x * y * 1) * ((x - y) * (x - y)) * (x - 1), (x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1)] (-1) m

theorem cycle_one_split {x y : K} (e : x * y - 1 * 1 = 0) : x * y = 1 := lc1 [x, y] 1 e
theorem cycle_one_sum {x y : K} (e : 2 * (x * x) - x * 1 - y * 1 = 0) : x + y = 2 * (x * x) := lc1 [x, y] (-1) e
theorem cycle_two_split {x y : K} (e : x * 1 - y * y = 0) : x = y * y := lc1 [x, y] 1 e
theorem cycle_two_sum {x y : K} (e : x * 1 - 2 * (y * y) + y * 1 = 0) : x + y = 2 * (y * y) := lc1 [x, y] 1 e

theorem cycle_cubic {x y : K} (f1 : x * y = 1) (f2 : x = y * y) : (y - 1) * (y * y + y + 1) = 0 := by
  rw [f2] at f1; exact lc1 [y] 1 f1

theorem inverse_unique {x y x' : K} (hx : x * x' = 1) (f : x * y = 1) : x * (x' - y) = 0 :=
  lc2 [x, y, x'] 1 hx (-1) f

theorem eq_of_sub {x y : K} (h : x - y = 0) : x = y := lc1 [x, y] 1 h

/-- At a primitive cube root of unity the scaled commutator trace is `-81`. -/
theorem cycTrace_value {y : K} (f3 : y * y + y + 1 = 0) : cycTrace (y * y) y 1 y (y * y) 1 = -81 :=
  cert [y] (cycTrace (X 0 * X 0) (X 0) 1 (X 0) (X 0 * X 0) 1) (-81)
    [(pk 1 [0x116, 0x605, 0x1f4, 0x6e3, 0x192, 0x731, 0xc20], X 0 * X 0 + X 0 + 1, 0)] ⟨f3, trivial⟩
end

section
variable {K : Type u} [ORing K]

/-- **Transposition exclusion.** For a regular `a` with nonzero eigenvalues `x, y, z` and a mixing
parameter with `h != 0`, `h^2 != 1`, `h^2 != -1`, the three displayed minors never vanish together, so
the rank is at least five. -/
theorem transposition_excluded {h i x y z : Cx K} (hi : i * i = -1) (h0 : h ≠ 0) (h1 : h * h - 1 ≠ 0)
    (h2 : h * h + 1 ≠ 0) (hx : x ≠ 0) (hy : y ≠ 0) (hz : z ≠ 0) (hxy : x - y ≠ 0) (hxz : x - z ≠ 0)
    (hyz : y - z ≠ 0) :
    ¬ (det5 (swapM h i x y z) 0 1 4 5 6 0 1 2 4 5 = 0 ∧ det5 (swapM h i x y z) 0 1 3 7 8 0 1 2 3 4 = 0 ∧
      det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 = 0) := by
  intro m
  have m1 := m.1
  have m2 := m.2.1
  rw [transposition_minor_one hi] at m1
  rw [transposition_minor_two hi] at m2
  have e1 : h * (x + y - 2 * z) - i * (x - y) = 0 := Cx.cancel (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero
    (Cx.lit_ne 512) (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero hx hx) hx) (Cx.mul_ne_zero hy hy)))
    (Cx.mul_ne_zero hxy hxy)) (Cx.mul_ne_zero hxz hyz)) m1
  have e2 : h * (2 * (x * y) - x * z - y * z) + i * ((x - y) * z) = 0 :=
    Cx.cancel (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero
    (Cx.lit_ne 64) (Cx.mul_ne_zero (Cx.mul_ne_zero hx hy) (Cx.mul_ne_zero hz hz)))
    (Cx.mul_ne_zero (Cx.mul_ne_zero h1 h1) h1))
    (Cx.mul_ne_zero (Cx.mul_ne_zero hxy hxy) (Cx.mul_ne_zero hxz hyz))) m2
  have e3 : x * y - z * z = 0 := Cx.cancel (Cx.mul_ne_zero (Cx.lit_ne 2) h0) (swap_elim_one e1 e2)
  have e4 : (h - i) * x - (h + i) * z = 0 := Cx.cancel hxz (swap_elim_two e1 e3)
  have e5 : (h + i) * y - (h - i) * z = 0 := Cx.cancel hyz (swap_elim_three e1 e3)
  have s1 := swap_forced hi e4 e5 m.2.2
  have hm : h - i ≠ 0 := by
    intro e
    exact h2 (swap_mixing hi e)
  have n := Cx.mul_ne_zero (Cx.pow_ne hz 10) (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.lit_ne 262144)
    (Cx.pow_ne h0 3)) (Cx.mul_ne_zero (Cx.pow_ne h1 3) (Cx.pow_ne h2 4))) hm)
  exact n s1

/-- A sum of two unit vectors has length two only when they agree. -/
theorem unit_sum_rigid {p q r : Cx K} (hp : p.normSq = 1) (hq : q.normSq = 1) (hr : r.normSq = 1)
    (e : p + q = 2 * (r * r)) : p - q = 0 := by
  have n : (p + q).normSq = 4 := by
    rw [e, Cx.normSq_mul, Cx.normSq_mul, hr]
    exact ring_eq (a := ((2 : K) * 2 + 0 * 0) * (1 * 1)) (b := 4) []
  have w : (p - q).normSq = 0 := by
    have hp : p.re * p.re + p.im * p.im = 1 := hp
    have hq : q.re * q.re + q.im * q.im = 1 := hq
    have n : (p.re + q.re) * (p.re + q.re) + (p.im + q.im) * (p.im + q.im) = 4 := n
    show (p.re - q.re) * (p.re - q.re) + (p.im - q.im) * (p.im - q.im) = 0
    exact lc3 [p.re, p.im, q.re, q.im] 2 hp 2 hq (-1) n
  cases Cx.eq_zero_or (p - q) with
  | inl k => exact k
  | inr k => exact absurd w (ne_of_gt k)

/-- **Three-cycle exclusion.** For distinct unit eigenvalues with `z = 1`, vanishing of the two displayed minors
forces a primitive cube root of unity, and then the commutator has trace `-1` while `a` has trace zero.
Hence a closed gate on this stratum has rank at least five. -/
theorem three_cycle_excluded {x y x' y' : Cx K} (ux : x.normSq = 1) (uy : y.normSq = 1)
    (hx' : x * x' = 1) (hy' : y * y' = 1) (hxy : x - y ≠ 0) (hx1 : x - 1 ≠ 0) (hy1 : y - 1 ≠ 0)
    (m1 : det5 (cycM x y 1) 0 1 6 7 8 0 1 2 3 4 = 0) (m2 : det5 (cycM x y 1) 0 1 3 5 8 0 1 2 3 4 = 0) :
    cycTrace x y 1 x' y' 1 = -81 ∧ x + y + 1 = 0 := by
  have hx : x ≠ 0 := fun e => (Cx.lit_ne (K := K) 1) (unit_ne hx' e)
  have hy : y ≠ 0 := fun e => (Cx.lit_ne (K := K) 1) (unit_ne hy' e)
  rw [three_cycle_minor_one] at m1
  rw [three_cycle_minor_two] at m2
  have e1 : (x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1) = 0 := by
    have k := Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.lit_ne 2916) (Cx.mul_ne_zero (Cx.mul_ne_zero hx hy)
      (Cx.lit_ne 1))) (Cx.mul_ne_zero hxy hxy)) hx1
    exact Cx.cancel k (cycle_rearranged m1)
  have e2 : (x * 1 - y * y) * (x * 1 - 2 * (y * y) + y * 1) = 0 :=
    Cx.cancel (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.mul_ne_zero (Cx.lit_ne 2916) (Cx.mul_ne_zero (Cx.mul_ne_zero hx hy)
      (Cx.lit_ne 1))) (Cx.mul_ne_zero hx1 hx1)) hy1) m2
  have f1 : x * y = 1 := by
    cases Cx.mul_eq_zero e1 with
    | inl k => exact cycle_one_split k
    | inr k => exact absurd (unit_sum_rigid ux uy ux (cycle_one_sum k)) hxy
  have f2 : x = y * y := by
    cases Cx.mul_eq_zero e2 with
    | inl k => exact cycle_two_split k
    | inr k => exact absurd (unit_sum_rigid ux uy uy (cycle_two_sum k)) hxy
  have f3 : y * y + y + 1 = 0 := Cx.cancel hy1 (cycle_cubic f1 f2)
  have hx2 : x' = y := eq_of_sub (Cx.cancel hx (inverse_unique hx' f1))
  have hy3 : y' = x := eq_of_sub (Cx.cancel hy (inverse_unique hy' ((mul_comm y x).trans f1)))
  constructor
  · rw [hx2, hy3, f2]
    exact cycTrace_value f3
  · rw [f2]
    exact f3
end
end HigherRankBarrington
