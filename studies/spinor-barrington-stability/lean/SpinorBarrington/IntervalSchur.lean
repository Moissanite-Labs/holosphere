import SpinorBarrington.Algebra
/-
Sound dyadic interval arithmetic and Schur-Cohn rejection.

An interval `Iv` stores integers `lo ≤ hi`; at precision `k` it denotes `[lo / 2^k, hi / 2^k]`.
Containment `Iv.Mem k X I` is stated for `X` in an arbitrary ordered ring `K` (for example the
reals) in cleared form `lo ≤ 2^k X ≤ hi`, so no division and no rounding is hidden.
-/
universe u
set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace SpinorBarrington

/-! ## Vieta to Schur: roots in a closed disk force the Schur-Cohn inequalities -/

section Vieta
variable {K : Type u} [ORing K]

/-- `T, E, D` are the elementary symmetric functions of three real roots, or of one real root and a
conjugate pair `u ± i v`, all of modulus at most `ρ`. Every real cubic has one of these shapes. -/
inductive RootsInDisk (ρ T E D : K) : Prop where
  | real (r1 r2 r3 : K) (h1 : r1 * r1 ≤ ρ * ρ) (h2 : r2 * r2 ≤ ρ * ρ) (h3 : r3 * r3 ≤ ρ * ρ)
      (hT : T = r1 + r2 + r3) (hE : E = r1 * r2 + r2 * r3 + r3 * r1) (hD : D = r1 * r2 * r3)
  | pair (r u v : K) (h1 : r * r ≤ ρ * ρ) (h2 : u * u + v * v ≤ ρ * ρ)
      (hT : T = r + 2 * u) (hE : E = 2 * r * u + (u * u + v * v)) (hD : D = r * (u * u + v * v))

/-- `x² ≤ ρ²` with `ρ ≥ 0` gives `-ρ ≤ x ≤ ρ`. -/
theorem abs_le_of_sq {x ρ : K} (h0 : 0 ≤ ρ) (h : x * x ≤ ρ * ρ) : 0 ≤ ρ - x ∧ 0 ≤ ρ + x :=
  ⟨sub_nonneg (le_of_sq h0 h), nn_of_eq (sub_nonneg (le_of_sq (a := -x) h0
    (le_of_diff (sub_nonneg h) (ring_eq [x, ρ])))) (ring_eq [x, ρ])⟩
/-- Products of two numbers of modulus at most `ρ`. -/
theorem prod_le {x y ρ : K} (h0 : 0 ≤ ρ) (hx : x * x ≤ ρ * ρ) (hy : y * y ≤ ρ * ρ) :
    0 ≤ ρ * ρ - x * y := by
  have a := abs_le_of_sq h0 hx
  have b := abs_le_of_sq h0 hy
  exact nn_of_mul_nn (lit_pos 2) (nn_of_eq (nn_add (nn_mul a.1 b.2) (nn_mul a.2 b.1))
    (ring_eq [x, y, ρ]))

/-- **Vieta to Schur-Cohn at radius `ρ`.** The four inequalities are the expansions of
`∏ (ρ - rᵢ) ≥ 0`, `∏ (ρ + rᵢ) ≥ 0`, `∏ (ρ² - rᵢ rⱼ) ≥ 0`, and `|D| ≤ ρ³`. -/
theorem vieta_schur {ρ T E D : K} (h0 : 0 ≤ ρ) (h : RootsInDisk ρ T E D) :
    (0 ≤ ρ * ρ * ρ - D ∧ 0 ≤ ρ * ρ * ρ + D) ∧
    (0 ≤ (ρ * ρ * ρ + E * ρ) - (T * (ρ * ρ) + D) ∧ 0 ≤ (ρ * ρ * ρ + E * ρ) + (T * (ρ * ρ) + D)) ∧
    0 ≤ ρ * ρ * ρ * ρ * ρ * ρ - (E * (ρ * ρ * ρ * ρ) + D * D - T * D * (ρ * ρ)) := by
  cases h with
  | real r1 r2 r3 h1 h2 h3 hT hE hD =>
    have a1 := abs_le_of_sq h0 h1
    have a2 := abs_le_of_sq h0 h2
    have a3 := abs_le_of_sq h0 h3
    have p12 := prod_le h0 h1 h2
    have p23 := prod_le h0 h2 h3
    have p31 := prod_le h0 h3 h1
    have q12 : 0 ≤ ρ * ρ + r1 * r2 := nn_of_eq (prod_le (x := -r1) h0
      (le_of_diff (sub_nonneg h1) (ring_eq [r1, ρ])) h2) (ring_eq [r1, r2, ρ])
    rw [hT, hE, hD]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
    · exact nn_of_mul_nn (lit_pos 2) (nn_of_eq (nn_add (nn_mul p12 a3.2) (nn_mul q12 a3.1))
        (ring_eq [r1, r2, r3, ρ]))
    · exact nn_of_mul_nn (lit_pos 2) (nn_of_eq (nn_add (nn_mul p12 a3.1) (nn_mul q12 a3.2))
        (ring_eq [r1, r2, r3, ρ]))
    · exact nn_of_eq (nn_mul (nn_mul a1.1 a2.1) a3.1) (ring_eq [r1, r2, r3, ρ])
    · exact nn_of_eq (nn_mul (nn_mul a1.2 a2.2) a3.2) (ring_eq [r1, r2, r3, ρ])
    · exact nn_of_eq (nn_mul (nn_mul p12 p23) p31) (ring_eq [r1, r2, r3, ρ])
  | pair r u v h1 h2 hT hE hD =>
    have a := abs_le_of_sq h0 h1
    have b := sub_nonneg h2
    have n : 0 ≤ u * u + v * v := nn_add (sq_nn u) (sq_nn v)
    rw [hT, hE, hD]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
    · exact nn_of_eq (nn_add (nn_mul a.1 n) (nn_mul b h0)) (ring_eq [r, u, v, ρ])
    · exact nn_of_eq (nn_add (nn_mul a.2 n) (nn_mul b h0)) (ring_eq [r, u, v, ρ])
    · exact nn_of_eq (nn_mul a.1 (nn_add (sq_nn (ρ - u)) (sq_nn v))) (ring_eq [r, u, v, ρ])
    · exact nn_of_eq (nn_mul a.2 (nn_add (sq_nn (ρ + u)) (sq_nn v))) (ring_eq [r, u, v, ρ])
    · exact nn_of_eq (nn_mul b (nn_add (sq_nn (ρ * ρ - r * u)) (sq_nn (r * v))))
        (ring_eq [r, u, v, ρ])

/-- Unit radius: all roots in the closed unit disk imply `schurStable3`. -/
theorem vieta_schurStable3 {T E D : K} (h : RootsInDisk 1 T E D) : schurStable3 T E D := by
  have k := vieta_schur (.inl one_pos) h
  exact ⟨⟨le_of_diff k.1.2 (ring_eq [D]), le_of_diff k.1.1 (ring_eq [D])⟩,
    ⟨le_of_diff k.2.1.2 (ring_eq [T, E, D]), le_of_diff k.2.1.1 (ring_eq [T, E, D])⟩,
    le_of_diff k.2.2 (ring_eq [T, E, D])⟩

/-- Some Schur-Cohn inequality at radius `ρ` fails strictly. -/
def SchurReject (ρ T E D : K) : Prop :=
  (ρ * ρ * ρ < D ∨ D < -(ρ * ρ * ρ)) ∨
  (ρ * ρ * ρ + E * ρ < T * (ρ * ρ) + D ∨ T * (ρ * ρ) + D < -(ρ * ρ * ρ + E * ρ)) ∨
  ρ * ρ * ρ * ρ * ρ * ρ < E * (ρ * ρ * ρ * ρ) + D * D - T * D * (ρ * ρ)

/-- **Soundness of rejection at radius `ρ`**: some root has modulus greater than `ρ`. -/
theorem schurReject_sound {ρ T E D : K} (h0 : 0 ≤ ρ) (h : SchurReject ρ T E D) :
    ¬ RootsInDisk ρ T E D := by
  intro hr
  have k := vieta_schur h0 hr
  have neg_case : ∀ {x y : K}, x < -y → 0 ≤ y + x → False := fun {x y} h1 h2 =>
    ORing.lt_irrefl (0 : K) (pos_of_eq (add_nn_pos h2 (sub_pos h1)) (ring_eq [x, y]))
  cases h with
  | inl h => cases h with
    | inl h => exact not_lt_of_le (le_of_sub_nonneg k.1.1) h
    | inr h => exact neg_case h k.1.2
  | inr h => cases h with
    | inl h => cases h with
      | inl h => exact not_lt_of_le (le_of_sub_nonneg k.2.1.1) h
      | inr h => exact neg_case h k.2.1.2
    | inr h => exact not_lt_of_le (le_of_sub_nonneg k.2.2) h

/-- Unit-radius rejection test: one of `|D| > 1`, `|T + D| > 1 + E`, `E + D² - T D > 1`, or, *only
when `D = 0`*, the rank-two tests `|E| > 1`, `|T| > 1 + E`. (Without `D = 0` the test `|E| > 1` is
unsound: see `rank2_test_needs_D_zero`.) -/
def schurReject3 (T E D : K) : Prop :=
  (1 < D ∨ D < -1) ∨ (1 + E < T + D ∨ T + D < -(1 + E)) ∨ 1 < E + D * D - T * D ∨
  (D = 0 ∧ ((1 < E ∨ E < -1) ∨ (1 + E < T ∨ T < -(1 + E))))

/-- **Soundness of `schurReject3`**: the cubic `X³ - T X² + E X - D` cannot have all its roots in
the closed unit disk. -/
theorem schurReject3_sound {T E D : K} (h : schurReject3 T E D) : ¬ RootsInDisk 1 T E D := by
  intro hr
  obtain ⟨⟨h1, h2⟩, ⟨h3, h4⟩, h5⟩ := vieta_schurStable3 hr
  cases h with
  | inl h => cases h with
    | inl h => exact not_lt_of_le h2 h
    | inr h => exact not_lt_of_le h1 h
  | inr h => cases h with
    | inl h => cases h with
      | inl h => exact not_lt_of_le h4 h
      | inr h => exact not_lt_of_le h3 h
    | inr h => cases h with
      | inl h => exact not_lt_of_le h5 h
      | inr h =>
        have k : schurStable2 T E := (schurStable3_rank2 T E).1 (h.1 ▸ vieta_schurStable3 hr)
        cases h.2 with
        | inl h => cases h with
          | inl h => exact not_lt_of_le k.1.2 h
          | inr h => exact not_lt_of_le k.1.1 h
        | inr h => cases h with
          | inl h => exact not_lt_of_le k.2.2 h
          | inr h => exact not_lt_of_le k.2.1 h

/-- `|E| > 1` alone does not reject when `D ≠ 0`: the triple root `1` has `(T, E, D) = (3, 3, 1)`. -/
theorem rank2_test_needs_D_zero : RootsInDisk (1 : Int) 3 3 1 ∧ (1 : Int) < 3 :=
  ⟨.real 1 1 1 (.inr rfl) (.inr rfl) (.inr rfl) rfl rfl rfl, by decide +kernel⟩
/-- The closed inequalities are necessary but not sufficient: `(T, E, D) = (5, 5, 1)` satisfies all
of them, although `X³ - 5X² + 5X - 1 = (X - 1)(X² - 4X + 1)` has the root `2 + √3 > 1`. -/
theorem schurStable3_not_sufficient : schurStable3 (5 : Int) 5 1 ∧
    ∀ X : Int, X * X * X - 5 * (X * X) + 5 * X - 1 = (X - 1) * (X * X - 4 * X + 1) := by
  refine ⟨⟨⟨.inl (by decide +kernel), .inr rfl⟩, ⟨.inl (by decide +kernel), .inr rfl⟩, .inr rfl⟩,
    fun X => ring_eq [X]⟩

/-- If one root vanishes (`D = 0`) and the other two have product `E` with `E² ≥ ρ⁴`, some root has
modulus at least `ρ`: no radius `r < ρ` contains all roots. -/
theorem rank2_product_bound {r ρ T E : K} (hr0 : 0 ≤ r) (hr : r < ρ)
    (hE : ρ * ρ ≤ E ∨ E ≤ -(ρ * ρ)) : ¬ RootsInDisk r T E 0 := by
  intro h
  have k := vieta_schur hr0 h
  have hrr : r * r < ρ * ρ := mul_lt_mul_nn hr0 hr0 hr hr
  -- from the five inequalities with `D = 0`: `|E| ≤ r²` when `r > 0`; treat `r = 0` separately
  cases hr0 with
  | inl hp =>
    have h6 : 0 ≤ r * r * r * r * (r * r - E) := nn_of_eq k.2.2 (ring_eq [r, T, E])
    have hE1 : 0 ≤ r * r - E := nn_of_mul_nn (pos_mul (pos_mul (pos_mul hp hp) hp) hp) h6
    have h7 : 0 ≤ (2 * r) * (r * r + E) :=
      nn_of_eq (nn_add k.2.1.1 k.2.1.2) (ring_eq [r, T, E])
    have hE2 : 0 ≤ r * r + E := nn_of_mul_nn (pos_mul (lit_pos 2) hp) h7
    cases hE with
    | inl h => exact not_lt_of_le (le_trans h (le_of_sub_nonneg hE1)) hrr
    | inr h => exact ORing.lt_irrefl (0 : K) (pos_of_eq (add_pos_nn (sub_pos hrr)
        (nn_add hE2 (sub_nonneg h))) (ring_eq [r, ρ, E]))
  | inr hz =>
    have hz0 : ∀ x : K, x * x ≤ r * r → x = 0 := fun x hx => by
      rw [← hz] at hx
      exact sq_eq_zero (le_antisymm (le_trans hx (.inr (ring_eq []))) (sq_nn x))
    have hE0 : E = 0 := by
      cases h with
      | real r1 r2 r3 h1 h2 h3 _ hE _ =>
        rw [hE, hz0 _ h1, hz0 _ h2, hz0 _ h3]; exact ring_eq []
      | pair p u v h1 h2 _ hE _ =>
        rw [hE, hz0 _ h1, show u * u + v * v = 0 from le_antisymm
          (le_trans h2 (.inr (by rw [← hz]; exact ring_eq []))) (nn_add (sq_nn u) (sq_nn v))]
        exact ring_eq [u]
    have hρ : 0 < ρ * ρ := lt_of_le_of_lt (sq_nn r) hrr
    rw [hE0] at hE
    cases hE with
    | inl h => exact not_lt_of_le h hρ
    | inr h => exact ORing.lt_irrefl (0 : K) (pos_of_eq (add_pos_nn hρ (sub_nonneg h)) (ring_eq [ρ]))
end Vieta

/-! ## Dyadic intervals -/

/-- Integer endpoints; at precision `k` the interval `[lo / 2^k, hi / 2^k]`. -/
structure Iv where
  lo : Int
  hi : Int

/-- Floor of `x / m` for a positive divisor. -/
def floorDiv (x : Int) (m : Nat) : Int := match x with
  | .ofNat n => .ofNat (n / m)
  | .negSucc n => .negSucc (n / m)
/-- Ceiling of `x / m`. -/
def ceilDiv (x : Int) (m : Nat) : Int := -floorDiv (-x) m

theorem nat_add_sub_self : ∀ m d : Nat, m + d - m = d
  | 0, d => Nat.zero_add d
  | m + 1, d => by rw [Nat.succ_add, Nat.succ_sub_succ]; exact nat_add_sub_self m d
/-- Euclidean division, by recursion on the fuel of `Nat.div`. -/
theorem natdiv_go (m : Nat) (h : 0 < m) : ∀ (f n : Nat) (hf : n < f),
    ∃ r, n = Nat.div.go m h f n hf * m + r ∧ r < m
  | 0, n, hf => absurd hf (Nat.not_lt_zero n)
  | f + 1, n, hf => by
    have u : Nat.div.go m h (f + 1) n hf = dite (m ≤ n)
        (fun k => Nat.div.go m h f (n - m) (Nat.div_rec_fuel_lemma h k hf) + 1) (fun _ => 0) := rfl
    rw [u]
    cases Nat.decLe m n with
    | isTrue k =>
      rw [dite_eq_left k]
      obtain ⟨r, e, hr⟩ := natdiv_go m h f (n - m) (Nat.div_rec_fuel_lemma h k hf)
      refine ⟨r, ?_, hr⟩
      generalize Nat.div.go m h f (n - m) _ = q at e
      obtain ⟨d, hd⟩ := Nat.le.dest k
      rw [← hd, nat_add_sub_self] at e
      rw [← hd, e]; exact semi_eq [m, q, r]
    | isFalse k =>
      rw [dite_eq_right k]
      exact ⟨n, semi_eq [n, m], (Nat.lt_or_ge n m).elim id fun h => absurd h k⟩
theorem natdiv_spec (n m : Nat) (h : 0 < m) : ∃ r, n = n / m * m + r ∧ r < m := by
  have e : n / m = Nat.div.go m h (n + 1) n (Nat.lt_succ_self n) := by
    show Nat.div n m = _
    unfold Nat.div; exact dite_eq_left h
  rw [e]; exact natdiv_go m h _ n _
theorem natdiv_mul_le (n m : Nat) (h : 0 < m) : ∃ r, n = n / m * m + r := by
  obtain ⟨r, e, _⟩ := natdiv_spec n m h
  exact ⟨r, e⟩
theorem natdiv_lt (n m : Nat) (h : 0 < m) : ∃ r, (n / m + 1) * m = n + 1 + r := by
  obtain ⟨r, e, hr⟩ := natdiv_spec n m h
  obtain ⟨t, ht⟩ := Nat.le.dest hr
  refine ⟨t, ?_⟩
  generalize n / m = q at e ⊢
  have ht : r + 1 + t = m := ht
  rw [e]
  have e2 : q * m + (r + 1 + t) = q * m + r + 1 + t := semi_eq [q, m, r, t]
  rw [← e2, ht]; exact semi_eq [q, m]

/-- `floorDiv x m * m ≤ x`. -/
theorem floorDiv_le (x : Int) (m : Nat) (h : 0 < m) :
    0 ≤ x - floorDiv x m * Int.ofNat m := by
  refine (int_le_iff _ _).1 ?_
  cases x with
  | ofNat n =>
    obtain ⟨r, hr⟩ := natdiv_mul_le n m h
    refine nn_of_eq (nat_nn r) ?_
    show Int.ofNat n - Int.ofNat (n / m) * Int.ofNat m = Int.ofNat r
    have e : Int.ofNat n = Int.ofNat (n / m) * Int.ofNat m + Int.ofNat r := congrArg Int.ofNat hr
    generalize Int.ofNat n = a at e ⊢
    generalize Int.ofNat (n / m) = b at e ⊢
    generalize Int.ofNat m = c at e ⊢
    generalize Int.ofNat r = d at e ⊢
    exact lc1 [a, b, c, d] 1 e
  | negSucc n =>
    obtain ⟨r, hr⟩ := natdiv_lt n m h
    refine nn_of_eq (nat_nn r) ?_
    show -Int.ofNat (n + 1) - -Int.ofNat (n / m + 1) * Int.ofNat m = Int.ofNat r
    have e : Int.ofNat (n / m + 1) * Int.ofNat m = Int.ofNat (n + 1) + Int.ofNat r :=
      congrArg Int.ofNat hr
    generalize Int.ofNat (n + 1) = a at e ⊢
    generalize Int.ofNat (n / m + 1) = b at e ⊢
    generalize Int.ofNat m = c at e ⊢
    generalize Int.ofNat r = d at e ⊢
    exact lc1 [a, b, c, d] 1 e

/-- Smaller of two integers. -/
def imin (a b : Int) : Int := match (inferInstance : Decidable (a < b)) with
  | isTrue _ => a
  | isFalse _ => b
/-- Larger of two integers. -/
def imax (a b : Int) : Int := match (inferInstance : Decidable (a < b)) with
  | isTrue _ => b
  | isFalse _ => a

theorem imin_le (a b : Int) : 0 ≤ a - imin a b ∧ 0 ≤ b - imin a b := by
  have key : 0 ≤ (a - imin a b : Int) ∧ (0 ≤ (b - imin a b : Int)) := by
    unfold imin
    cases (inferInstance : Decidable (a < b)) with
    | isTrue h => exact ⟨(int_le_iff _ _).1 (.inr (ring_eq [a] : (0 : Int) = a - a)),
        (int_le_iff _ _).1 (.inl (sub_pos h))⟩
    | isFalse h => exact ⟨(int_le_iff _ _).1 (sub_nonneg ((lt_or_ge a b).elim (fun k => absurd k h) id)),
        (int_le_iff _ _).1 (.inr (ring_eq [b] : (0 : Int) = b - b))⟩
  exact key
theorem le_imax (a b : Int) : 0 ≤ imax a b - a ∧ 0 ≤ imax a b - b := by
  unfold imax
  cases (inferInstance : Decidable (a < b)) with
  | isTrue h => exact ⟨(int_le_iff _ _).1 (.inl (sub_pos h)),
      (int_le_iff _ _).1 (.inr (ring_eq [b] : (0 : Int) = b - b))⟩
  | isFalse h => exact ⟨(int_le_iff _ _).1 (.inr (ring_eq [a] : (0 : Int) = a - a)),
      (int_le_iff _ _).1 (sub_nonneg ((lt_or_ge a b).elim (fun k => absurd k h) id))⟩

namespace Iv
/-- `2^k` as a natural number. -/
def p2n : Nat → Nat
  | 0 => 1
  | k + 1 => 2 * p2n k
theorem p2n_pos : ∀ k, 0 < p2n k
  | 0 => Nat.lt_succ_self 0
  | k + 1 => Nat.mul_pos (Nat.lt_succ_of_lt (Nat.lt_succ_self 0)) (p2n_pos k)

/-- Interval sum. -/
def ivAdd (I J : Iv) : Iv := ⟨I.lo + J.lo, I.hi + J.hi⟩
/-- Interval difference. -/
def ivSub (I J : Iv) : Iv := ⟨I.lo - J.hi, I.hi - J.lo⟩
/-- Exact endpoint product, at doubled precision (before rounding). -/
def ivMul2 (I J : Iv) : Iv :=
  ⟨imin (imin (I.lo * J.lo) (I.lo * J.hi)) (imin (I.hi * J.lo) (I.hi * J.hi)),
   imax (imax (I.lo * J.lo) (I.lo * J.hi)) (imax (I.hi * J.lo) (I.hi * J.hi))⟩
/-- Interval product, rounded outward to precision `k`. -/
def ivMul (k : Nat) (I J : Iv) : Iv :=
  ⟨floorDiv (ivMul2 I J).lo (p2n k), ceilDiv (ivMul2 I J).hi (p2n k)⟩

/-- Membership test for scaled integer points. -/
def ivContains (I : Iv) (n : Int) : Bool := decide (I.lo ≤ n) && decide (n ≤ I.hi)

section Mem
variable {K : Type u} [ORing K]

theorem natCast_pos {n : Nat} (h : 0 < n) : (0 : K) < CSemi.nat n := by
  cases n with
  | zero => exact absurd h (Nat.lt_irrefl 0)
  | succ n => exact nat_pos n

/-- `X ∈ [lo / 2^k, hi / 2^k]`, in cleared form `lo ≤ 2^k X ≤ hi`. -/
def Mem (k : Nat) (X : K) (I : Iv) : Prop :=
  0 ≤ CSemi.nat (p2n k) * X - zc I.lo ∧ 0 ≤ zc I.hi - CSemi.nat (p2n k) * X

/-- **Soundness of `ivAdd`.** -/
theorem mem_add {k : Nat} {X Y : K} {I J : Iv} (h : Mem k X I) (h' : Mem k Y J) :
    Mem k (X + Y) (ivAdd I J) := by
  unfold Mem ivAdd at *
  dsimp only
  rw [zc_add, zc_add]
  generalize (CSemi.nat (p2n k) : K) = m at *
  exact ⟨nn_of_eq (nn_add h.1 h'.1) (ring_eq [m, X, Y, zc I.lo, zc J.lo]),
    nn_of_eq (nn_add h.2 h'.2) (ring_eq [m, X, Y, zc I.hi, zc J.hi])⟩
/-- **Soundness of `ivSub`.** -/
theorem mem_sub {k : Nat} {X Y : K} {I J : Iv} (h : Mem k X I) (h' : Mem k Y J) :
    Mem k (X - Y) (ivSub I J) := by
  unfold Mem ivSub at *
  dsimp only
  rw [zc_sub, zc_sub]
  generalize (CSemi.nat (p2n k) : K) = m at *
  exact ⟨nn_of_eq (nn_add h.1 h'.2) (ring_eq [m, X, Y, zc I.lo, zc J.hi]),
    nn_of_eq (nn_add h.2 h'.1) (ring_eq [m, X, Y, zc I.hi, zc J.lo])⟩

/-- A bound valid at both ends of an interval is valid inside (affine functions). -/
theorem affine_nn {a b x p q : K} (h1 : 0 ≤ x - a) (h2 : 0 ≤ b - x) (ha : 0 ≤ p * a + q)
    (hb : 0 ≤ p * b + q) : 0 ≤ p * x + q := by
  cases lt_or_ge a b with
  | inl h => exact nn_of_mul_nn (sub_pos h) (nn_of_eq (nn_add (nn_mul h2 ha) (nn_mul h1 hb))
      (ring_eq [a, b, x, p, q]))
  | inr h =>
    have e : x = a := le_antisymm (le_trans (le_of_sub_nonneg h2) h) (le_of_sub_nonneg h1)
    rw [e]; exact ha
/-- The four corner values bound a product from below. -/
theorem corners {a b c d x y l : K} (ha : 0 ≤ x - a) (hb : 0 ≤ b - x) (hc : 0 ≤ y - c)
    (hd : 0 ≤ d - y) (h1 : 0 ≤ a * c - l) (h2 : 0 ≤ a * d - l) (h3 : 0 ≤ b * c - l)
    (h4 : 0 ≤ b * d - l) : 0 ≤ x * y - l := by
  have e : ∀ p q : K, p * q - l = p * q + -l := fun p q => ring_eq [p, q, l]
  have e' : ∀ p q : K, p * q - l = q * p + -l := fun p q => ring_eq [p, q, l]
  have k1 : 0 ≤ a * y + -l := affine_nn hc hd (e a c ▸ h1) (e a d ▸ h2)
  have k2 : 0 ≤ b * y + -l := affine_nn hc hd (e b c ▸ h3) (e b d ▸ h4)
  rw [e']
  exact affine_nn ha hb (nn_of_eq k1 (ring_eq [a, y, l])) (nn_of_eq k2 (ring_eq [b, y, l]))

theorem mem_mul2 {m : K} {X Y : K} {I J : Iv} (h : 0 ≤ m * X - zc I.lo ∧ 0 ≤ zc I.hi - m * X)
    (h' : 0 ≤ m * Y - zc J.lo ∧ 0 ≤ zc J.hi - m * Y) :
    0 ≤ (m * X) * (m * Y) - zc (ivMul2 I J).lo ∧ 0 ≤ zc (ivMul2 I J).hi - (m * X) * (m * Y) := by
  have tr : ∀ {x y z : Int}, 0 ≤ x - y → 0 ≤ y - z → (0 : K) ≤ zc x - zc z := fun {x y z} p q => by
    have p := zc_nn (K := K) p
    have q := zc_nn (K := K) q
    rw [zc_sub] at p q
    exact nn_of_eq (nn_add p q) (ring_eq [zc x, zc y, zc z])
  have l1 := imin_le (I.lo * J.lo) (I.lo * J.hi)
  have l2 := imin_le (I.hi * J.lo) (I.hi * J.hi)
  have l := imin_le (imin (I.lo * J.lo) (I.lo * J.hi)) (imin (I.hi * J.lo) (I.hi * J.hi))
  have u1 := le_imax (I.lo * J.lo) (I.lo * J.hi)
  have u2 := le_imax (I.hi * J.lo) (I.hi * J.hi)
  have u := le_imax (imax (I.lo * J.lo) (I.lo * J.hi)) (imax (I.hi * J.lo) (I.hi * J.hi))
  unfold ivMul2
  dsimp only
  generalize imin (imin (I.lo * J.lo) (I.lo * J.hi)) (imin (I.hi * J.lo) (I.hi * J.hi)) = lo at *
  generalize imax (imax (I.lo * J.lo) (I.lo * J.hi)) (imax (I.hi * J.lo) (I.hi * J.hi)) = hi at *
  constructor
  · refine corners h.1 h.2 h'.1 h'.2 ?_ ?_ ?_ ?_ <;> rw [← zc_mul]
    · exact tr l1.1 l.1
    · exact tr l1.2 l.1
    · exact tr l2.1 l.2
    · exact tr l2.2 l.2
  · have k : 0 ≤ (m * X) * (-(m * Y)) - -zc hi := by
      refine corners (c := -zc J.hi) (d := -zc J.lo) h.1 h.2
        (nn_of_eq h'.2 (ring_eq [m, Y, zc J.hi])) (nn_of_eq h'.1 (ring_eq [m, Y, zc J.lo])) ?_ ?_ ?_ ?_
      · exact nn_of_eq (tr u.1 u1.2) (by rw [zc_mul]; exact ring_eq [zc I.lo, zc J.hi, zc hi])
      · exact nn_of_eq (tr u.1 u1.1) (by rw [zc_mul]; exact ring_eq [zc I.lo, zc J.lo, zc hi])
      · exact nn_of_eq (tr u.2 u2.2) (by rw [zc_mul]; exact ring_eq [zc I.hi, zc J.hi, zc hi])
      · exact nn_of_eq (tr u.2 u2.1) (by rw [zc_mul]; exact ring_eq [zc I.hi, zc J.lo, zc hi])
    exact nn_of_eq k (ring_eq [m, X, Y, zc hi])

/-- **Soundness of `ivMul`** (outward rounding included). -/
theorem mem_mul {k : Nat} {X Y : K} {I J : Iv} (h : Mem k X I) (h' : Mem k Y J) :
    Mem k (X * Y) (ivMul k I J) := by
  have hm : (0 : K) < CSemi.nat (p2n k) := natCast_pos (p2n_pos k)
  have b := mem_mul2 h h'
  have f1 := zc_nn (K := K) (floorDiv_le (ivMul2 I J).lo (p2n k) (p2n_pos k))
  have f2 := zc_nn (K := K) (floorDiv_le (-(ivMul2 I J).hi) (p2n k) (p2n_pos k))
  rw [zc_sub, zc_mul, show (zc (Int.ofNat (p2n k)) : K) = CSemi.nat (p2n k) from rfl] at f1 f2
  rw [zc_neg] at f2
  unfold Mem ivMul ceilDiv
  dsimp only
  rw [zc_neg]
  generalize (CSemi.nat (p2n k) : K) = m at *
  constructor
  · refine nn_of_mul_nn hm (nn_of_eq (nn_add b.1 f1) ?_)
    exact ring_eq [m, X, Y, zc (ivMul2 I J).lo, zc (floorDiv (ivMul2 I J).lo (p2n k))]
  · refine nn_of_mul_nn hm (nn_of_eq (nn_add b.2 f2) ?_)
    exact ring_eq [m, X, Y, zc (ivMul2 I J).hi, zc (floorDiv (-(ivMul2 I J).hi) (p2n k))]

/-- Integer points: the boolean test agrees with `Mem` at precision `0` over `Int`. -/
theorem ivContains_sound {I : Iv} {n : Int} (h : ivContains I n = true) : Mem 0 n I := by
  unfold ivContains at h
  have h1 : I.lo ≤ n ∧ n ≤ I.hi := by
    cases k1 : (inferInstance : Decidable (I.lo ≤ n)) with
    | isFalse k => rw [show decide (I.lo ≤ n) = false from decide_eq_false k] at h; exact nomatch h
    | isTrue k => cases k2 : (inferInstance : Decidable (n ≤ I.hi)) with
      | isFalse k' =>
        rw [show decide (n ≤ I.hi) = false from decide_eq_false k', show decide (I.lo ≤ n) = true from
          decide_eq_true k] at h
        exact nomatch h
      | isTrue k' => exact ⟨k, k'⟩
  have a := sub_nonneg ((int_le_iff _ _).2 h1.1)
  have b := sub_nonneg ((int_le_iff _ _).2 h1.2)
  unfold Mem
  rw [zc_id, zc_id]
  exact ⟨nn_of_eq a (show 1 * n - I.lo = n - I.lo from ring_eq [n, I.lo]),
    nn_of_eq b (show I.hi - 1 * n = I.hi - n from ring_eq [n, I.hi])⟩

/-- A positive integer lower endpoint gives a positive real. -/
theorem pos_of_mem {k : Nat} {X : K} {I : Iv} (h : Mem k X I) (hl : 0 < I.lo) : 0 < X := by
  have hm : (0 : K) < CSemi.nat (p2n k) := natCast_pos (p2n_pos k)
  refine pos_of_mul_pos hm (pos_of_eq (add_nn_pos h.1 (zc_pos hl)) ?_)
  generalize (CSemi.nat (p2n k) : K) = m
  exact ring_eq [m, X, zc I.lo]

/-- Degenerate interval for the constant `1`. -/
def one (k : Nat) : Iv := ⟨Int.ofNat (p2n k), Int.ofNat (p2n k)⟩
theorem mem_one (k : Nat) : Mem k (1 : K) (one k) := by
  unfold Mem one
  dsimp only
  rw [show (zc (Int.ofNat (p2n k)) : K) = CSemi.nat (p2n k) from rfl]
  generalize (CSemi.nat (p2n k) : K) = m
  exact ⟨.inr (ring_eq [m]), .inr (ring_eq [m])⟩

/-- Interval Schur-Cohn rejection at unit radius: some inequality fails throughout the box. -/
def ivSchurReject (k : Nat) (T E D : Iv) : Bool :=
  let o := one k
  let t := ivAdd T D
  let e := ivAdd o E
  decide (0 < (ivSub D o).lo) || (decide (0 < (ivSub (ivSub (ivSub D D) D) o).lo) ||
  (decide (0 < (ivSub t e).lo) || (decide (0 < (ivSub (ivSub (ivSub t t) t) e).lo) ||
  decide (0 < (ivSub (ivSub (ivAdd E (ivMul k D D)) (ivMul k T D)) o).lo))))

theorem or_true {a b : Bool} (h : (a || b) = true) : a = true ∨ b = true := by
  cases a with
  | true => exact .inl rfl
  | false => exact .inr h

/-- **Soundness of interval rejection**: if the box test succeeds then no cubic with coefficients
in the box has all its roots in the closed unit disk. -/
theorem ivSchurReject_sound {k : Nat} {T E D : K} {IT IE ID : Iv} (hT : Mem k T IT)
    (hE : Mem k E IE) (hD : Mem k D ID) (h : ivSchurReject k IT IE ID = true) :
    ¬ RootsInDisk 1 T E D := by
  have o := mem_one (K := K) k
  have t := mem_add hT hD
  have e := mem_add o hE
  apply schurReject3_sound
  unfold ivSchurReject at h
  dsimp only at h
  cases or_true h with
  | inl h => exact .inl (.inl (lt_of_sub_pos (pos_of_mem (mem_sub hD o) (of_decide_eq_true h))))
  | inr h => cases or_true h with
    | inl h =>
      have p := pos_of_mem (mem_sub (mem_sub (mem_sub hD hD) hD) o) (of_decide_eq_true h)
      exact .inl (.inr (lt_of_diff p (ring_eq [D])))
    | inr h => cases or_true h with
      | inl h => exact .inr (.inl (.inl (lt_of_sub_pos (pos_of_mem (mem_sub t e) (of_decide_eq_true h)))))
      | inr h => cases or_true h with
        | inl h =>
          have p := pos_of_mem (mem_sub (mem_sub (mem_sub t t) t) e) (of_decide_eq_true h)
          exact .inr (.inl (.inr (lt_of_diff p (ring_eq [T, E, D]))))
        | inr h =>
          have p := pos_of_mem (mem_sub (mem_sub (mem_add hE (mem_mul hD hD)) (mem_mul hT hD)) o)
            (of_decide_eq_true h)
          exact .inr (.inr (.inl (lt_of_sub_pos p)))

/-- The test is not vacuous: at precision `10` it rejects the box `T ∈ [3.2, 3.3]`,
`E ∈ [2.7, 2.8]`, `D ∈ [1.2, 1.3]`... -/
theorem ivSchurReject_example : ivSchurReject 10 ⟨3277, 3379⟩ ⟨2765, 2867⟩ ⟨1229, 1331⟩ = true := by
  decide +kernel
/-- ... and does not reject the box around `T = E = D = 0`. -/
theorem ivSchurReject_zero : ivSchurReject 10 ⟨-10, 10⟩ ⟨-10, 10⟩ ⟨-10, 10⟩ = false := by
  decide +kernel
end Mem
end Iv

end SpinorBarrington
