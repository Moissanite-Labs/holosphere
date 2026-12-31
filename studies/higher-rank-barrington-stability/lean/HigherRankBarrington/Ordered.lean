import HigherRankBarrington.Ring
/-
Ordered commutative rings and ordered fields, with the certificate lemmas used throughout.
Trichotomy is a class field, so every case split below is constructive.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing

/-- Linearly ordered commutative ring with constructive trichotomy. -/
class ORing (K : Type u) extends CRing K, LE K, LT K where
  lt_irrefl : ∀ a : K, ¬ a < a
  lt_trans : ∀ {a b c : K}, a < b → b < c → a < c
  lt_tri : ∀ a b : K, a < b ∨ a = b ∨ b < a
  le_iff : ∀ {a b : K}, a ≤ b ↔ (a < b ∨ a = b)
  add_lt_add_left : ∀ {a b : K} (c : K), a < b → c + a < c + b
  mul_pos : ∀ {a b : K}, nat 0 < a → nat 0 < b → nat 0 < a * b
  zero_lt_one : (nat 0 : K) < nat 1

/-- Linearly ordered field. -/
class OField (K : Type u) extends ORing K, Inv K where
  mul_inv : ∀ a : K, a ≠ nat 0 → a * a⁻¹ = nat 1

section
variable {K : Type u} [ORing K]
open ORing

theorem le_refl (a : K) : a ≤ a := le_iff.2 (.inr rfl)
theorem le_of_eq {a b : K} (h : a = b) : a ≤ b := le_iff.2 (.inr h)
theorem le_of_lt {a b : K} (h : a < b) : a ≤ b := le_iff.2 (.inl h)

theorem lt_of_le_of_lt {a b c : K} (h : a ≤ b) (h' : b < c) : a < c := by
  cases le_iff.1 h with
  | inl h => exact lt_trans h h'
  | inr h => rw [h]; exact h'

theorem lt_of_lt_of_le {a b c : K} (h : a < b) (h' : b ≤ c) : a < c := by
  cases le_iff.1 h' with
  | inl h' => exact lt_trans h h'
  | inr h' => rw [← h']; exact h

theorem le_trans {a b c : K} (h : a ≤ b) (h' : b ≤ c) : a ≤ c := by
  cases le_iff.1 h with
  | inl h => exact le_of_lt (lt_of_lt_of_le h h')
  | inr h => rw [h]; exact h'

theorem not_le_of_lt {a b : K} (h : a < b) : ¬ b ≤ a := fun h' => lt_irrefl a (lt_of_lt_of_le h h')
theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b := fun e => lt_irrefl b (e ▸ h)
theorem ne_of_gt {a b : K} (h : a < b) : b ≠ a := fun e => ne_of_lt h e.symm

theorem lt_or_le (a b : K) : a < b ∨ b ≤ a := by
  cases lt_tri a b with
  | inl h => exact .inl h
  | inr h => cases h with
    | inl h => exact .inr (le_of_eq h.symm)
    | inr h => exact .inr (le_of_lt h)

theorem le_antisymm {a b : K} (h : a ≤ b) (h' : b ≤ a) : a = b := by
  cases le_iff.1 h with
  | inl h => exact absurd h' (not_le_of_lt h)
  | inr h => exact h

/-- Transfer of strict inequality along an equality of differences. -/
theorem lt_shift (l : List K) {p q a b : K} (h : p < q) {x y : Ex}
    [ha : Rf l x (a + q)] [hb : Rf l y (b + p)] (e : chk x y = true := by decide +kernel) :
    a < b := by
  have e := @ring_eq K _ l _ _ x y ha hb e
  have h := add_lt_add_left (a - p) h
  have e1 : a - p + p = a := ring_eq [a, p]
  have e2 : a - p + q = (a + q) - p := ring_eq [a, p, q]
  have e3 : b + p - p = b := ring_eq [b, p]
  rw [e1, e2, e, e3] at h; exact h

/-- Transfer of inequality along an equality of differences. -/
theorem le_shift (l : List K) {p q a b : K} (h : p ≤ q) {x y : Ex}
    [ha : Rf l x (a + q)] [hb : Rf l y (b + p)] (e : chk x y = true := by decide +kernel) :
    a ≤ b := by
  cases le_iff.1 h with
  | inl h => exact le_of_lt (lt_shift l h e)
  | inr h =>
    have e := @ring_eq K _ l _ _ x y ha hb e
    rw [h] at e; exact le_of_eq (add_right_cancel' e)

/-- `a ≤ b` because `b - a = s + c * (p - q)`, `p = q` and `0 ≤ s`. -/
theorem le_shift1 (l : List K) {s : K} (h : 0 ≤ s) (c : K) {p q : K} (e : p = q) {a b : K}
    {x y : Ex} [ha : Rf l x (a + s + c * p)] [hb : Rf l y (b + c * q)]
    (k : chk x y = true := by decide +kernel) : a ≤ b := by
  have k := @ring_eq K _ l _ _ x y ha hb k
  rw [e] at k
  have k := add_right_cancel' k
  rw [← k]; exact le_shift [a, s] h

theorem lt_shift1 (l : List K) {s : K} (h : 0 < s) (c : K) {p q : K} (e : p = q) {a b : K}
    {x y : Ex} [ha : Rf l x (a + s + c * p)] [hb : Rf l y (b + c * q)]
    (k : chk x y = true := by decide +kernel) : a < b := by
  have k := @ring_eq K _ l _ _ x y ha hb k
  rw [e] at k
  have k := add_right_cancel' k
  rw [← k]; exact lt_shift [a, s] h

theorem sub_nonneg {a b : K} (h : a ≤ b) : 0 ≤ b - a := le_shift [a, b] h
theorem sub_pos {a b : K} (h : a < b) : 0 < b - a := lt_shift [a, b] h
theorem le_of_sub {a b : K} (h : 0 ≤ b - a) : a ≤ b := le_shift [a, b] h
theorem lt_of_sub {a b : K} (h : 0 < b - a) : a < b := lt_shift [a, b] h

theorem add_nonneg {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a + b :=
  le_trans h (le_shift [a, b] h')
theorem add_pos {a b : K} (h : 0 < a) (h' : 0 ≤ b) : 0 < a + b :=
  lt_of_lt_of_le h (le_shift [a, b] h')
theorem add_pos' {a b : K} (h : 0 ≤ a) (h' : 0 < b) : 0 < a + b :=
  lt_of_le_of_lt h (lt_shift [a, b] h')
theorem add_le_add {a b c d : K} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d :=
  le_shift [a, b, c, d] (add_nonneg (sub_nonneg h) (sub_nonneg h'))

theorem mul_nonneg {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a * b := by
  cases le_iff.1 h with
  | inr h => rw [← h]; exact le_of_eq (zero_mul b).symm
  | inl h => cases le_iff.1 h' with
    | inr h' => rw [← h']; exact le_of_eq (mul_zero' a).symm
    | inl h' => exact le_of_lt (mul_pos h h')

theorem mul_ne_zero {a b : K} (h : a ≠ 0) (h' : b ≠ 0) : a * b ≠ 0 := by
  intro e
  cases lt_tri a 0 with
  | inl ha => cases lt_tri b 0 with
    | inl hb =>
      have h1 : 0 < -a := lt_shift [a] ha
      have h2 : 0 < -b := lt_shift [b] hb
      have h3 := mul_pos h1 h2
      have h4 : -a * -b = a * b := ring_eq [a, b]
      rw [h4] at h3; exact ne_of_gt h3 e
    | inr hb => cases hb with
      | inl hb => exact h' hb
      | inr hb =>
        have h1 : 0 < -a := lt_shift [a] ha
        have h3 := mul_pos h1 hb
        have h4 : -a * b = -(a * b) := ring_eq [a, b]
        rw [h4, e] at h3
        have h5 : -(0 : K) = 0 := ring_eq []
        rw [h5] at h3; exact lt_irrefl _ h3
  | inr ha => cases ha with
    | inl ha => exact h ha
    | inr ha => cases lt_tri b 0 with
      | inl hb =>
        have h1 : 0 < -b := lt_shift [b] hb
        have h3 := mul_pos ha h1
        have h4 : a * -b = -(a * b) := ring_eq [a, b]
        rw [h4, e] at h3
        have h5 : -(0 : K) = 0 := ring_eq []
        rw [h5] at h3; exact lt_irrefl _ h3
      | inr hb => cases hb with
        | inl hb => exact h' hb
        | inr hb => exact ne_of_gt (mul_pos ha hb) e

/-- Zero products over an integral domain. -/
theorem eq_zero_of_mul {a b : K} (ha : a ≠ 0) (h : a * b = 0) : b = 0 := by
  cases lt_tri b 0 with
  | inl hb => exact absurd h (mul_ne_zero ha (ne_of_lt hb))
  | inr hb => cases hb with
    | inl hb => exact hb
    | inr hb => exact absurd h (mul_ne_zero ha (ne_of_gt hb))

theorem mul_cancel {a b c : K} (ha : a ≠ 0) (h : a * b = a * c) : b = c := by
  have h1 : a * (b - c) = 0 := lc1 [a, b, c] 1 h
  exact lc1 [b, c] 1 (eq_zero_of_mul ha h1)

theorem sq_nonneg (a : K) : 0 ≤ a * a := by
  cases lt_or_le 0 a with
  | inl h => exact le_of_lt (mul_pos h h)
  | inr h =>
    have h : 0 ≤ -a := le_shift [a] h
    exact le_shift [a] (mul_nonneg h h)

theorem nonneg_of_mul {c a : K} (hc : 0 < c) (h : 0 ≤ c * a) : 0 ≤ a := by
  cases lt_or_le a 0 with
  | inr h' => exact h'
  | inl h' =>
    have h1 : 0 < -a := lt_shift [a] h'
    exact absurd h (not_le_of_lt (lt_shift [a, c] (mul_pos hc h1)))

theorem pos_of_mul {c a : K} (hc : 0 < c) (h : 0 < c * a) : 0 < a := by
  cases le_iff.1 (nonneg_of_mul hc (le_of_lt h)) with
  | inl h' => exact h'
  | inr h' =>
    have e : c * (0 : K) = 0 := ring_eq [c]
    rw [← h', e] at h; exact absurd h (lt_irrefl _)

theorem le_of_mul_le {c a b : K} (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b :=
  le_of_sub (nonneg_of_mul hc (le_shift [a, b, c] h))

theorem lt_of_mul_lt {c a b : K} (hc : 0 < c) (h : c * a < c * b) : a < b :=
  lt_of_sub (pos_of_mul hc (lt_shift [a, b, c] h))

theorem mul_le_mul_left {a b c : K} (hc : 0 ≤ c) (h : a ≤ b) : c * a ≤ c * b :=
  le_shift [a, b, c] (mul_nonneg hc (sub_nonneg h))

theorem zero_le_one : (0 : K) ≤ 1 := le_of_lt zero_lt_one

theorem nat_nonneg : ∀ n : Nat, (nat 0 : K) ≤ nat n
  | 0 => le_refl _
  | n + 1 => by rw [nat_succ]; exact add_nonneg (nat_nonneg n) zero_le_one

theorem nat_pos (n : Nat) : (nat 0 : K) < nat (n + 1) := by
  rw [nat_succ]; exact add_pos' (nat_nonneg n) zero_lt_one

/-- Positivity of a literal. -/
theorem lit_pos (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (0 : K) < (no_index (OfNat.ofNat n) : K) := by
  cases n with
  | zero => exact nomatch h
  | succ n => exact nat_pos n

theorem lit_ne (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (no_index (OfNat.ofNat n) : K) ≠ 0 := ne_of_gt (lit_pos n h)

theorem pow_ne {a : K} (h : a ≠ 0) : ∀ n : Nat, a ^ n ≠ 0
  | 0 => ne_of_gt zero_lt_one
  | n + 1 => mul_ne_zero (pow_ne h n) h

theorem two_pos : (0 : K) < 2 := nat_pos 1

/-- Squares detect the order on nonnegative elements. -/
theorem lt_of_sq_lt {a b : K} (hb : 0 ≤ b) (h : a * a < b * b) : a < b := by
  cases lt_or_le a b with
  | inl h' => exact h'
  | inr h' =>
    have h1 := mul_nonneg (sub_nonneg h') (add_nonneg (le_trans hb h') hb)
    exact absurd h (fun h => not_le_of_lt h (le_shift [a, b] h1))

theorem eq_of_sq_eq {a b : K} (ha : 0 < a) (hb : 0 < b) (h : a * a = b * b) : a = b := by
  have h1 : (a + b) * (a - b) = 0 := lc1 [a, b] 1 h
  have h2 : a - b = 0 := eq_zero_of_mul (ne_of_gt (add_pos ha (le_of_lt hb))) h1
  exact lc1 [a, b] 1 h2

/-- An element whose square vanishes is zero. -/
theorem eq_zero_of_sq {a : K} (h : a * a = 0) : a = 0 := by
  cases lt_tri a 0 with
  | inl ha => exact absurd h (mul_ne_zero (ne_of_lt ha) (ne_of_lt ha))
  | inr ha => cases ha with
    | inl ha => exact ha
    | inr ha => exact absurd h (mul_ne_zero (ne_of_gt ha) (ne_of_gt ha))

/-- `a ≤ b` from `b - a = s + c (p - q)`, with an explicitly reified cofactor. -/
theorem le_lcx1 (l : List K) (c : Ex) {p q s a b : K} {x y S P Q : Ex} (e : p = q) (h : 0 ≤ s)
    [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p] [hq : Rf l Q q]
    (k : chk (.add (.sub y x) (.mul c Q)) (.add S (.mul c P)) = true := by decide +kernel) :
    a ≤ b := by
  have k : b - a = s := @lcx1 K _ l c _ _ _ _ _ _ _ _ e ⟨by rw [← ha.eq, ← hb.eq]; rfl⟩ hs hp hq k
  rw [← k] at h; exact le_of_sub h

theorem lt_lcx1 (l : List K) (c : Ex) {p q s a b : K} {x y S P Q : Ex} (e : p = q) (h : 0 < s)
    [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p] [hq : Rf l Q q]
    (k : chk (.add (.sub y x) (.mul c Q)) (.add S (.mul c P)) = true := by decide +kernel) :
    a < b := by
  have k : b - a = s := @lcx1 K _ l c _ _ _ _ _ _ _ _ e ⟨by rw [← ha.eq, ← hb.eq]; rfl⟩ hs hp hq k
  rw [← k] at h; exact lt_of_sub h

/-- `a ≤ b` from `b - a = s + c (p - q) + c' (p' - q')`, with explicitly reified cofactors. -/
theorem le_lcx2 (l : List K) (c c' : Ex) {p q p' q' s a b : K} {x y S P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') (h : 0 ≤ s) [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p]
    [hq : Rf l Q q] [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (k : chk (.add (.sub y x) (.add (.mul c Q) (.mul c' Q'))) (.add S (.add (.mul c P) (.mul c' P')))
      = true := by decide +kernel) : a ≤ b := by
  have k : b - a = s :=
    @lcx2 K _ l c c' _ _ _ _ _ _ _ _ _ _ _ _ e e' ⟨by rw [← ha.eq, ← hb.eq]; rfl⟩ hs hp hq hp' hq' k
  rw [← k] at h; exact le_of_sub h

theorem lt_lcx2 (l : List K) (c c' : Ex) {p q p' q' s a b : K} {x y S P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') (h : 0 < s) [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p]
    [hq : Rf l Q q] [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (k : chk (.add (.sub y x) (.add (.mul c Q) (.mul c' Q'))) (.add S (.add (.mul c P) (.mul c' P')))
      = true := by decide +kernel) : a < b := by
  have k : b - a = s :=
    @lcx2 K _ l c c' _ _ _ _ _ _ _ _ _ _ _ _ e e' ⟨by rw [← ha.eq, ← hb.eq]; rfl⟩ hs hp hq hp' hq' k
  rw [← k] at h; exact lt_of_sub h

theorem nat_le {m n : Nat} (h : m ≤ n) : (nat m : K) ≤ nat n := by
  induction h with
  | refl => exact le_refl _
  | @step k _ ih =>
    refine le_trans ih ?_
    show nat k ≤ nat (k + 1)
    rw [nat_succ]; exact le_shift [nat k] (zero_le_one (K := K))

theorem nat_lt {m n : Nat} (h : m < n) : (nat m : K) < nat n := by
  refine lt_of_lt_of_le (b := nat (m + 1)) ?_ (nat_le h)
  rw [nat_succ]; exact lt_shift [nat m] (zero_lt_one (K := K))

end

end HigherRankBarrington
