import HigherRankBarrington.Su2Nil
/-
Theorem H2.1, root isolation: the degree-nine polynomial has exactly four roots on the closure window,
one in each of four explicit brackets, and the branch sign is constant on each bracket.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [ORing K]

/-- Closure and the half-angle circle confine `c` to `[-41/100, 86/100]`. -/
theorem gate_window {c s P Q fi : K} (h : Su2Gate c s P Q fi) :
    0 ≤ peval windowP c ∧ (-41 : K) ≤ 100 * c ∧ 100 * c ≤ 86 := by
  have hcl := h.closure
  have h1 : 0 ≤ 1 - c * c := le_lcx1 [c, s] (-1) h.circle (sq_nonneg s)
  have hc1 : 0 ≤ 1 - c := by
    cases lt_or_le c 1 with
    | inl h => exact sub_nonneg (le_of_lt h)
    | inr h =>
      have h2 : 0 ≤ (c - 1) * (c - 1) := sq_nonneg _
      have h3 : 0 ≤ -(2 * (c - 1)) := le_shift [c] (add_nonneg h1 h2)
      have h4 : 0 ≤ 1 - c := nonneg_of_mul (two_pos) (le_shift [c] h3)
      exact h4
  have hc2 : 0 ≤ 1 + c := by
    cases lt_or_le (-1) c with
    | inl h => exact le_shift [c] (le_of_lt h)
    | inr h =>
      have h2 : 0 ≤ (c + 1) * (c + 1) := sq_nonneg _
      have h4 : 0 ≤ 1 + c := nonneg_of_mul (two_pos) (le_shift [c] (add_nonneg h1 h2))
      exact h4
  have hw : 0 ≤ peval windowP c := by
    have h3 : 0 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) * ((P * P - Q * Q) * (P * P - Q * Q)) :=
      mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt two_pos) hc1) (mul_nonneg hc2 hc2)) (sq_nonneg _)
    exact le_lcx2 [c, P, Q] 1 (-(2 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 1 * X 1 + X 2 * X 2 + 1)))
      hcl h.axes h3
  refine ⟨hw, ?_, ?_⟩
  · cases lt_or_le (100 * c) (-41) with
    | inr h => exact h
    | inl h =>
      have h' : (ic 100 : K) * c < ic (-41) := h
      have k := posOn_sound (p := psmul (-1) windowP) (a := -100) (b := -41) (d := 100)
        (by decide +kernel) (x := c) (le_shift [c] (mul_nonneg (le_of_lt (lit_pos 100)) hc2)) (le_of_lt h')
      exact absurd hw (not_le_of_lt (peval_neg_of k))
  · cases lt_or_le 86 (100 * c) with
    | inr h => exact h
    | inl h =>
      have h' : (ic 86 : K) < ic 100 * c := h
      have k := posOn_sound (p := psmul (-1) windowP) (a := 86) (b := 100) (d := 100)
        (by decide +kernel) (x := c) (le_of_lt h') (le_shift [c] (mul_nonneg (le_of_lt (lit_pos 100)) hc1))
      exact absurd hw (not_le_of_lt (peval_neg_of k))

/-- One of the four isolating brackets, with endpoints in units of `1/1000`. -/
def InBracket (a b : Int) (c : K) : Prop := ic a < ic 1000 * c ∧ ic 1000 * c < ic b

theorem outside_nonzero {p q : List Int} (hq : q = p ∨ q = psmul (-1) p) {a b : Int}
    (hk : posOn q a b 1000 = true) {c : K} (h1 : ic a ≤ ic 1000 * c) (h2 : ic 1000 * c ≤ ic b) :
    peval p c ≠ 0 := by
  have k := posOn_sound hk h1 h2
  cases hq with
  | inl e => rw [e] at k; exact ne_of_gt k
  | inr e => rw [e] at k; exact ne_of_lt (peval_neg_of k)

/-- Every root of the degree-nine polynomial on `[-41/100, 86/100]` lies in one of four brackets. -/
theorem n9_roots_bracketed {c : K} (h1 : (-41 : K) ≤ 100 * c) (h2 : 100 * c ≤ 86)
    (h : peval n9 c = 0) :
    InBracket (-271) (-270) c ∨ InBracket (-184) (-183) c ∨ InBracket 252 253 c ∨ InBracket 608 609 c := by
  have g1 : (ic (-410) : K) ≤ ic 1000 * c := by
    show (-410 : K) ≤ 1000 * c
    exact le_shift [c] (mul_nonneg (le_of_lt (lit_pos 10)) (sub_nonneg h1))
  have g2 : (ic 1000 : K) * c ≤ ic 860 := by
    show 1000 * c ≤ (860 : K)
    exact le_shift [c] (mul_nonneg (le_of_lt (lit_pos 10)) (sub_nonneg h2))
  cases lt_or_le (ic (-271)) (ic 1000 * c) with
  | inr k => exact absurd h (outside_nonzero (.inr rfl) (by decide +kernel) g1 k)
  | inl k1 =>
  cases lt_or_le (ic 1000 * c) (ic (-270)) with
  | inl k2 => exact .inl ⟨k1, k2⟩
  | inr k2 =>
  cases lt_or_le (ic (-184)) (ic 1000 * c) with
  | inr k => exact absurd h (outside_nonzero (.inl rfl) (by decide +kernel) k2 k)
  | inl k3 =>
  cases lt_or_le (ic 1000 * c) (ic (-183)) with
  | inl k4 => exact .inr (.inl ⟨k3, k4⟩)
  | inr k4 =>
  cases lt_or_le (ic 252) (ic 1000 * c) with
  | inr k => exact absurd h (outside_nonzero (.inr rfl) (by decide +kernel) k4 k)
  | inl k5 =>
  cases lt_or_le (ic 1000 * c) (ic 253) with
  | inl k6 => exact .inr (.inr (.inl ⟨k5, k6⟩))
  | inr k6 =>
  cases lt_or_le (ic 608) (ic 1000 * c) with
  | inr k => exact absurd h (outside_nonzero (.inl rfl) (by decide +kernel) k6 k)
  | inl k7 =>
  cases lt_or_le (ic 1000 * c) (ic 609) with
  | inl k8 => exact .inr (.inr (.inr ⟨k7, k8⟩))
  | inr k8 => exact absurd h (outside_nonzero (.inr rfl) (by decide +kernel) k8 g2)

theorem unique_of_inc {p : List Int} {a b : Int} (hi : incOn p a b 1000 = true) {x y : K}
    (hx : InBracket a b x) (hy : InBracket a b y) (h : peval p x = peval p y) : x = y := by
  cases lt_tri x y with
  | inl k => exact absurd h (ne_of_lt (incOn_sound hi (le_of_lt hx.1) k (le_of_lt hy.2)))
  | inr k => cases k with
    | inl k => exact k
    | inr k => exact absurd h (ne_of_gt (incOn_sound hi (le_of_lt hy.1) k (le_of_lt hx.2)))

theorem neg_bracket {a b : Int} {x : K} (h : InBracket (-b) (-a) x) : InBracket a b (-x) := by
  have h1 := h.1
  have h2 := h.2
  rw [ic_neg] at h1 h2
  exact ⟨lt_shift [ic a, ic 1000, x] h2, lt_shift [ic b, ic 1000, x] h1⟩

/-- Each bracket holds at most one root. -/
theorem n9_root_unique {x y : K} (hx : peval n9 x = 0) (hy : peval n9 y = 0)
    (h : (InBracket (-271) (-270) x ∧ InBracket (-271) (-270) y) ∨
      (InBracket (-184) (-183) x ∧ InBracket (-184) (-183) y) ∨
      (InBracket 252 253 x ∧ InBracket 252 253 y) ∨ (InBracket 608 609 x ∧ InBracket 608 609 y)) :
    x = y := by
  have flip : ∀ z : K, peval n9 z = 0 → peval (pflip n9) (-z) = 0 := by
    intro z hz
    rw [peval_pflip]
    have e : - -z = z := ring_eq [z]
    rw [e]; exact hz
  have scale : ∀ (p : List Int) (z : K), peval p z = 0 → peval (psmul (-1) p) z = 0 := by
    intro p z hz
    rw [peval_psmul, hz]; exact mul_zero' _
  have back : -x = -y → x = y := fun e => lc1 [x, y] (-1) e
  cases h with
  | inl h =>
    refine back (unique_of_inc (p := psmul (-1) (pflip n9)) (a := 270) (b := 271) (by decide +kernel)
      (neg_bracket h.1) (neg_bracket h.2) ?_)
    rw [scale _ _ (flip x hx), scale _ _ (flip y hy)]
  | inr h => cases h with
    | inl h =>
      refine back (unique_of_inc (p := pflip n9) (a := 183) (b := 184) (by decide +kernel)
        (neg_bracket h.1) (neg_bracket h.2) ?_)
      rw [flip x hx, flip y hy]
    | inr h => cases h with
      | inl h => exact unique_of_inc (p := n9) (by decide +kernel) h.1 h.2 (hx.trans hy.symm)
      | inr h =>
        refine unique_of_inc (p := psmul (-1) n9) (by decide +kernel) h.1 h.2 ?_
        rw [scale _ _ hx, scale _ _ hy]

theorem pos_on_bracket {p : List Int} {a b : Int} (hk : posOn p a b 1000 = true) {c : K}
    (h : InBracket a b c) : 0 < peval p c := posOn_sound hk (le_of_lt h.1) (le_of_lt h.2)

theorem neg_of_mul {a d : K} (ha : 0 < a) (h : 0 < -(a * d)) : d < 0 := by
  have h2 : 0 < -d := pos_of_mul ha (lt_shift [a, d] h)
  exact lt_shift [d] h2

/-- The branch relation fixes the sign of `d` on each bracket: plus, minus, minus, plus. -/
theorem branch_signs {c d : K} (hr : peval brA c * d + peval brB c = 0) :
    (InBracket (-271) (-270) c → 0 < d) ∧ (InBracket (-184) (-183) c → d < 0) ∧
      (InBracket 252 253 c → d < 0) ∧ (InBracket 608 609 c → 0 < d) := by
  have hr2 : peval brA c * d = -peval brB c := lc1 [peval brA c, d, peval brB c] 1 hr
  have neg : ∀ a b : Int, posOn brA a b 1000 = true → posOn brB a b 1000 = true → InBracket a b c → d < 0 := by
    intro a b h1 h2 h
    have p1 := pos_on_bracket h1 h
    have p2 := pos_on_bracket h2 h
    refine neg_of_mul p1 ?_
    rw [hr2]; exact lt_shift [peval brB c] p2
  have pos : ∀ a b : Int, posOn brA a b 1000 = true → posOn (psmul (-1) brB) a b 1000 = true →
      InBracket a b c → 0 < d := by
    intro a b h1 h2 h
    have p1 := pos_on_bracket h1 h
    have p2 := peval_neg_of (pos_on_bracket h2 h)
    refine pos_of_mul p1 ?_
    rw [hr2]; exact lt_shift [peval brB c] p2
  exact ⟨pos _ _ (by decide +kernel) (by decide +kernel), neg _ _ (by decide +kernel) (by decide +kernel),
    neg _ _ (by decide +kernel) (by decide +kernel), pos _ _ (by decide +kernel) (by decide +kernel)⟩
end

/-- Sign changes of the degree-nine polynomial across the four brackets, over the rationals. -/
theorem n9_sign_changes :
    (peval n9 (mkQ (-271) 1000 (by decide +kernel)) < 0 ∧ 0 < peval n9 (mkQ (-270) 1000 (by decide +kernel))) ∧
    (0 < peval n9 (mkQ (-184) 1000 (by decide +kernel)) ∧ peval n9 (mkQ (-183) 1000 (by decide +kernel)) < 0) ∧
    (peval n9 (mkQ 252 1000 (by decide +kernel)) < 0 ∧ 0 < peval n9 (mkQ 253 1000 (by decide +kernel))) ∧
    (0 < peval n9 (mkQ 608 1000 (by decide +kernel)) ∧ peval n9 (mkQ 609 1000 (by decide +kernel)) < 0) := by
  decide +kernel

/-- **Theorem H2.1, nilpotent locus off `c = 0`.** A closed SU(2) gate with `c != 0` and a gauge of vanishing
cube has `N_9(c) = 0`, lies in one of the four brackets, and has the stated branch sign. -/
theorem su2_nilpotent_locus {K : Type u} [ORing K] {c s P Q fi C S C' S' : K} (h : Su2Gate c s P Q fi)
    (hc : c ≠ 0) (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1)
    (hn : ((gateS c s P Q C S C' S').mul (gateS c s P Q C S C' S')).mul (gateS c s P Q C S C' S') = M3.zero) :
    peval n9 c = 0 ∧ ((InBracket (-271) (-270) c ∧ 0 < dAx P Q) ∨ (InBracket (-184) (-183) c ∧ dAx P Q < 0) ∨
      (InBracket 252 253 c ∧ dAx P Q < 0) ∨ (InBracket 608 609 c ∧ 0 < dAx P Q)) := by
  have hr := ((su2_nilpotent_iff h hc h1 h2).1 hn).2.2
  have h9 := branch_forces_n9 h hr
  have w := gate_window h
  have b := branch_signs hr
  refine ⟨h9, ?_⟩
  cases n9_roots_bracketed w.2.1 w.2.2 h9 with
  | inl k => exact .inl ⟨k, b.1 k⟩
  | inr k => cases k with
    | inl k => exact .inr (.inl ⟨k, b.2.1 k⟩)
    | inr k => cases k with
      | inl k => exact .inr (.inr (.inl ⟨k, b.2.2.1 k⟩))
      | inr k => exact .inr (.inr (.inr ⟨k, b.2.2.2 k⟩))
end HigherRankBarrington
