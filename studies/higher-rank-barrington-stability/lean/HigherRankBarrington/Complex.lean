import HigherRankBarrington.IntPoly
import HigherRankBarrington.Nilpotent3
/-
Complex numbers over an ordered ring, polynomials with prescribed roots, and the integrality obstruction
used for the finite groups: a monic integer polynomial with all roots inside the unit disc is a power of X.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-- Pairs `re + i im`. -/
structure Cx (K : Type u) where
  re : K
  im : K

theorem Cx.ext' {K : Type u} {a b : Cx K} (h : a.re = b.re) (h' : a.im = b.im) : a = b := by
  cases a; cases b; cases h; cases h'; rfl

section
variable {K : Type u} [CRing K]

/-- Complex arithmetic. -/
instance instCRingCx : CRing (Cx K) where
  add a b := ⟨a.re + b.re, a.im + b.im⟩
  mul a b := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
  neg a := ⟨-a.re, -a.im⟩
  sub a b := ⟨a.re - b.re, a.im - b.im⟩
  nat n := ⟨nat n, nat 0⟩
  add_assoc _ _ _ := Cx.ext' (add_assoc _ _ _) (add_assoc _ _ _)
  add_comm _ _ := Cx.ext' (add_comm _ _) (add_comm _ _)
  mul_assoc a b c := Cx.ext'
    (ring_eq (a := (a.re * b.re - a.im * b.im) * c.re - (a.re * b.im + a.im * b.re) * c.im)
      (b := a.re * (b.re * c.re - b.im * c.im) - a.im * (b.re * c.im + b.im * c.re))
      [a.re, a.im, b.re, b.im, c.re, c.im])
    (ring_eq (a := (a.re * b.re - a.im * b.im) * c.im + (a.re * b.im + a.im * b.re) * c.re)
      (b := a.re * (b.re * c.im + b.im * c.re) + a.im * (b.re * c.re - b.im * c.im))
      [a.re, a.im, b.re, b.im, c.re, c.im])
  mul_comm a b := Cx.ext'
    (ring_eq (a := a.re * b.re - a.im * b.im) (b := b.re * a.re - b.im * a.im) [a.re, a.im, b.re, b.im])
    (ring_eq (a := a.re * b.im + a.im * b.re) (b := b.re * a.im + b.im * a.re) [a.re, a.im, b.re, b.im])
  mul_add a b c := Cx.ext'
    (ring_eq (a := a.re * (b.re + c.re) - a.im * (b.im + c.im))
      (b := (a.re * b.re - a.im * b.im) + (a.re * c.re - a.im * c.im)) [a.re, a.im, b.re, b.im, c.re, c.im])
    (ring_eq (a := a.re * (b.im + c.im) + a.im * (b.re + c.re))
      (b := (a.re * b.im + a.im * b.re) + (a.re * c.im + a.im * c.re)) [a.re, a.im, b.re, b.im, c.re, c.im])
  zero_add _ := Cx.ext' (zero_add _) (zero_add _)
  zero_mul a := Cx.ext' (ring_eq (a := 0 * a.re - 0 * a.im) (b := 0) [a.re, a.im])
    (ring_eq (a := 0 * a.im + 0 * a.re) (b := 0) [a.re, a.im])
  one_mul a := Cx.ext' (ring_eq (a := 1 * a.re - 0 * a.im) (b := a.re) [a.re, a.im])
    (ring_eq (a := 1 * a.im + 0 * a.re) (b := a.im) [a.re, a.im])
  nat_succ n := Cx.ext' (nat_succ n) (zero_add _).symm
  add_neg _ := Cx.ext' (add_neg _) (add_neg _)
  sub_eq _ _ := Cx.ext' (sub_eq _ _) (sub_eq _ _)

/-- Squared modulus. -/
def Cx.normSq (z : Cx K) : K := z.re * z.re + z.im * z.im

/-- Complex conjugate. -/
def Cx.conj (z : Cx K) : Cx K := ⟨z.re, -z.im⟩

/-- Real number as a complex number. -/
def Cx.ofK (x : K) : Cx K := ⟨x, 0⟩

theorem Cx.normSq_mul (a b : Cx K) : (a * b).normSq = a.normSq * b.normSq :=
  ring_eq (a := (a.re * b.re - a.im * b.im) * (a.re * b.re - a.im * b.im)
      + (a.re * b.im + a.im * b.re) * (a.re * b.im + a.im * b.re))
    (b := (a.re * a.re + a.im * a.im) * (b.re * b.re + b.im * b.im)) [a.re, a.im, b.re, b.im]

theorem Cx.normSq_neg (a : Cx K) : (-a).normSq = a.normSq :=
  ring_eq (a := -a.re * -a.re + -a.im * -a.im) (b := a.re * a.re + a.im * a.im) [a.re, a.im]

theorem Cx.ic_eq : ∀ k : Int, (ic k : Cx K) = ⟨ic k, 0⟩
  | .ofNat _ => rfl
  | .negSucc _ => Cx.ext' rfl (ring_eq (a := -(0 : K)) (b := 0) [])

/-- Multiply a coefficient list (constant term first) by `X - z`. -/
def mulRoot (z : K) : K → List K → List K
  | prev, [] => [prev]
  | prev, a :: p => (prev - z * a) :: mulRoot z a p

/-- Coefficients of the monic polynomial with the given roots, constant term first. -/
def fromRoots : List K → List K
  | [] => [1]
  | z :: zs => mulRoot z 0 (fromRoots zs)

/-- `n` leading zeros. -/
def padZeros : Nat → List K → List K
  | 0, p => p
  | n + 1, p => 0 :: padZeros n p

theorem mulRoot_zero : ∀ (p : List K) (a : K), mulRoot 0 a p = a :: p
  | [], _ => rfl
  | b :: p, a => by
    show (a - 0 * b) :: mulRoot 0 b p = a :: b :: p
    rw [mulRoot_zero p b]
    have e : a - 0 * b = a := ring_eq [a, b]
    rw [e]

theorem mulRoot_pad (z : K) : ∀ (n : Nat) (p : List K), mulRoot z 0 (padZeros n p) = padZeros n (mulRoot z 0 p)
  | 0, _ => rfl
  | n + 1, p => by
    show (0 - z * 0) :: mulRoot z 0 (padZeros n p) = 0 :: padZeros n (mulRoot z 0 p)
    have e : (0 : K) - z * 0 = 0 := ring_eq [z]
    rw [e, mulRoot_pad z n p]

/-- Product of the negated roots. -/
def prodNeg : List K → K
  | [] => 1
  | z :: zs => -z * prodNeg zs

theorem head_fromRoots : ∀ zs : List K, ∃ t, fromRoots zs = prodNeg zs :: t
  | [] => ⟨[], rfl⟩
  | z :: zs => by
    cases head_fromRoots zs with
    | intro t h =>
      refine ⟨mulRoot z (prodNeg zs) t, ?_⟩
      show mulRoot z 0 (fromRoots zs) = _
      rw [h]
      show (0 - z * prodNeg zs) :: _ = -z * prodNeg zs :: _
      have e : 0 - z * prodNeg zs = -z * prodNeg zs := ring_eq [z, prodNeg zs]
      rw [e]
end

section
variable {K : Type u} [ORing K]

theorem Cx.normSq_nonneg (z : Cx K) : 0 ≤ z.normSq := add_nonneg (sq_nonneg _) (sq_nonneg _)

theorem Cx.eq_zero_or (z : Cx K) : z = 0 ∨ 0 < z.normSq := by
  cases HigherRankBarrington.eq_zero_or z.re with
  | inr h =>
    refine .inr (add_pos ?_ (sq_nonneg _))
    cases le_iff.1 (sq_nonneg z.re) with
    | inl k => exact k
    | inr k => exact absurd k.symm (mul_ne_zero h h)
  | inl h =>
    cases HigherRankBarrington.eq_zero_or z.im with
    | inl h' => exact .inl (Cx.ext' h h')
    | inr h' =>
      refine .inr (add_pos' (sq_nonneg _) ?_)
      cases le_iff.1 (sq_nonneg z.im) with
      | inl k => exact k
      | inr k => exact absurd k.symm (mul_ne_zero h' h')

/-- Split off the zero roots. -/
theorem split_zero_roots : ∀ zs : List (Cx K), ∃ (ws : List (Cx K)) (n : Nat),
    (∀ w, w ∈ ws → 0 < w.normSq) ∧ (∀ w, w ∈ ws → w ∈ zs) ∧ (∀ z, z ∈ zs → z = 0 ∨ z ∈ ws) ∧
      fromRoots zs = padZeros n (fromRoots ws)
  | [] => ⟨[], 0, fun _ h => (nomatch h), fun _ h => h, fun _ h => (nomatch h), rfl⟩
  | z :: zs => by
    cases split_zero_roots zs with
    | intro ws h => cases h with
      | intro n h =>
        cases Cx.eq_zero_or z with
        | inl e =>
          refine ⟨ws, n + 1, h.1, fun w hw => .tail _ (h.2.1 w hw), ?_, ?_⟩
          · intro x hx
            cases hx with
            | head => exact .inl e
            | tail _ hx => exact h.2.2.1 x hx
          · show mulRoot z 0 (fromRoots zs) = _
            rw [e, mulRoot_zero, h.2.2.2]; rfl
        | inr e =>
          refine ⟨z :: ws, n, ?_, ?_, ?_, ?_⟩
          · intro w hw
            cases hw with
            | head => exact e
            | tail _ hw => exact h.1 w hw
          · intro w hw
            cases hw with
            | head => exact .head _
            | tail _ hw => exact .tail _ (h.2.1 w hw)
          · intro x hx
            cases hx with
            | head => exact .inr (.head _)
            | tail _ hx => cases h.2.2.1 x hx with
              | inl k => exact .inl k
              | inr k => exact .inr (.tail _ k)
          · show mulRoot z 0 (fromRoots zs) = _
            rw [h.2.2.2, mulRoot_pad]; rfl

theorem prodNeg_small : ∀ ws : List (Cx K), (∀ w, w ∈ ws → 0 < w.normSq) → (∀ w, w ∈ ws → w.normSq < 1) →
    0 < (prodNeg ws).normSq ∧ (ws = [] ∨ (prodNeg ws).normSq < 1)
  | [], _, _ => ⟨by
      show (0 : K) < 1 * 1 + 0 * 0
      exact lt_shift [] (zero_lt_one (K := K)), .inl rfl⟩
  | w :: ws, h, h' => by
    have ih := prodNeg_small ws (fun x hx => h x (.tail _ hx)) (fun x hx => h' x (.tail _ hx))
    have hw := h w (.head _)
    have hw' := h' w (.head _)
    have e : (prodNeg (w :: ws)).normSq = w.normSq * (prodNeg ws).normSq := by
      show (-w * prodNeg ws).normSq = _
      rw [Cx.normSq_mul, Cx.normSq_neg]
    rw [e]
    refine ⟨mul_pos hw ih.1, .inr ?_⟩
    cases ih.2 with
    | inl k =>
      rw [k]
      show w.normSq * (1 * 1 + 0 * 0) < 1
      exact lt_shift [w.normSq] hw'
    | inr k =>
      have m := mul_pos (sub_pos hw') ih.1
      exact lt_trans (b := (prodNeg ws).normSq) (lt_shift [w.normSq, (prodNeg ws).normSq] m) k

theorem int_sq_ge_one {k : Int} (h : (0 : K) < ic k * ic k) : (1 : K) ≤ ic k * ic k := by
  have e : (ic k * ic k : K) = ic (k * k) := (ic_mul k k).symm
  rw [e] at h ⊢
  have hk : 0 < k * k := by
    cases Int.lt_or_le 0 (k * k) with
    | inl h => exact h
    | inr h' => exact absurd h (fun h => not_le_of_lt h (ic_le h'))
  exact ic_le (a := 1) hk

theorem mem_map_ic : ∀ {p : List Int} {a : Cx K}, a ∈ p.map ic → ∃ k : Int, a = ic k
  | [], _, h => nomatch h
  | k :: p, a, h => by
    cases h with
    | head => exact ⟨k, rfl⟩
    | tail _ h => exact mem_map_ic h

theorem mem_padC {p : List (Cx K)} {a : Cx K} (h : a ∈ p) : ∀ n, a ∈ padZeros n p
  | 0 => h
  | n + 1 => .tail _ (mem_padC h n)

/-- **Integrality obstruction.** If the monic polynomial with roots `zs` has integer coefficients and every
root lies strictly inside the unit disc, then every root is zero. -/
theorem kronecker_obstruction (zs : List (Cx K)) (p : List Int) (h : fromRoots zs = p.map ic)
    (hlt : ∀ z, z ∈ zs → z.normSq < 1) : ∀ z, z ∈ zs → z = 0 := by
  cases split_zero_roots zs with
  | intro ws k => cases k with
    | intro n k =>
      have s := prodNeg_small ws k.1 (fun w hw => hlt w (k.2.1 w hw))
      have hint : ∃ m : Int, prodNeg ws = ic m := by
        cases head_fromRoots ws with
        | intro t ht =>
          have hm : prodNeg ws ∈ padZeros n (fromRoots ws) := by
            rw [ht]; exact mem_padC (.head _) n
          rw [← k.2.2.2, h] at hm
          exact mem_map_ic hm
      have hnil : ws = [] := by
        cases s.2 with
        | inl e => exact e
        | inr s2 =>
          cases hint with
          | intro m hm =>
            have s1 := s.1
            rw [hm, Cx.ic_eq] at s1 s2
            have e : (⟨ic m, 0⟩ : Cx K).normSq = ic m * ic m :=
              ring_eq (a := ic m * ic m + 0 * 0) (b := ic m * ic m) [ic m]
            rw [e] at s1 s2
            exact absurd s2 (fun q => not_le_of_lt q (int_sq_ge_one s1))
      intro z hz
      cases k.2.2.1 z hz with
      | inl e => exact e
      | inr e => rw [hnil] at e; exact nomatch e
end
end HigherRankBarrington
