import HigherRankBarrington.Complex
/-
Theorem H2.3, algebra: the doublet obstruction for `2I x U(1)`, and the two characteristic polynomials
that decide the icosahedral group.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [ORing K]

/-- Schur stability of `X^2 - t X + D` for complex `t, D`: both roots lie strictly inside the unit disc
exactly when `|D| < 1` and `|t - conj(t) D| < 1 - |D|^2`. The two inequalities are stated squared. -/
def SchurStable (t D : Cx K) : Prop :=
  D.normSq < 1 ∧ (t - t.conj * D).normSq < (1 - D.normSq) * (1 - D.normSq)

/-- A stable pair has `|t - conj(t) D| < 1`. -/
theorem schur_small {t D : Cx K} (h : SchurStable t D) : (t - t.conj * D).normSq < 1 := by
  have h0 := Cx.normSq_nonneg D
  have h1 := h.1
  have h2 := h.2
  generalize D.normSq = m at *
  have k : 0 ≤ m * ((1 - m) + 1) := mul_nonneg h0 (add_nonneg (le_of_lt (sub_pos h1)) zero_le_one)
  exact lt_of_lt_of_le h2 (le_shift [m] k)

/-- **First doublet case.** Trace `e phi mu` with `e = 1` or `e = -1` and determinant `mu^2 + nu^2`, for
arbitrary unit phases. The Schur quantity has modulus `phi > 1`. -/
theorem doublet_first {f e : K} (hf : f * f = f + 1) (hf1 : 1 < f) (he : e * e = 1) {m n : Cx K}
    (hm : m.normSq = 1) (hn : n.normSq = 1) :
    (Cx.ofK (e * f) * m - (Cx.ofK (e * f) * m).conj * (m * m + n * n)).normSq = f * f ∧
      ¬ SchurStable (Cx.ofK (e * f) * m) (m * m + n * n) := by
  have key : (Cx.ofK (e * f) * m - (Cx.ofK (e * f) * m).conj * (m * m + n * n)).normSq = f * f := by
    cases m with
    | mk a b => cases n with
      | mk p q =>
        have hm : a * a + b * b = 1 := hm
        have hn : p * p + q * q = 1 := hn
        exact cert [a, b, p, q, e, f]
          ((fun x y => x * x + y * y)
            ((X 4 * X 5 * X 0 - 0 * X 1) - ((X 4 * X 5 * X 0 - 0 * X 1) * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3))
              - -(X 4 * X 5 * X 1 + 0 * X 0) * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2))))
            ((X 4 * X 5 * X 1 + 0 * X 0) - ((X 4 * X 5 * X 0 - 0 * X 1) * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2))
              + -(X 4 * X 5 * X 1 + 0 * X 0) * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3)))))
          (X 5 * X 5)
          [(pk 6 [0x2220004, 0x4220022, 0x4220202, 0x5222002, 0x3220002, 0x10221111, 0x2220040,
              0x5220220, 0x4222020, 0x3220020, 0x2220400, 0x4222200, 0x2224000], X 0 * X 0 + X 1
              * X 1, 1),
            (pk 6 [0x2220200, 0x2222000, 0x2220000], X 2 * X 2 + X 3 * X 3, 1),
            (pk 6 [0x2200000], X 4 * X 4, 1)] ⟨hm, hn, he, trivial⟩
  refine ⟨key, fun h => ?_⟩
  have s := schur_small h
  rw [key] at s
  have g : (1 : K) < f * f := lt_lcx1 [f] 1 hf (lt_trans zero_lt_one hf1)
  exact lt_irrefl _ (lt_trans g s)

/-- **Second doublet case.** Trace `e phi mu` and determinant `phi^2 (mu^2 + nu^2)`. The Schur quantity has
modulus at least `phi^2 (phi - 1) = phi > 1`. -/
theorem doublet_second {f e : K} (hf : f * f = f + 1) (hf1 : 1 < f) (he : e * e = 1) {m n : Cx K}
    (hm : m.normSq = 1) (hn : n.normSq = 1) :
    f * f ≤ (Cx.ofK (e * f) * m - (Cx.ofK (e * f) * m).conj * (Cx.ofK (f * f) * (m * m + n * n))).normSq ∧
      ¬ SchurStable (Cx.ofK (e * f) * m) (Cx.ofK (f * f) * (m * m + n * n)) := by
  have hf0 : 0 < f := lt_trans zero_lt_one hf1
  have key : f * f ≤ (Cx.ofK (e * f) * m
      - (Cx.ofK (e * f) * m).conj * (Cx.ofK (f * f) * (m * m + n * n))).normSq := by
    cases m with
    | mk a b => cases n with
      | mk p q =>
        have hm : a * a + b * b = 1 := hm
        have hn : p * p + q * q = 1 := hn
        have nn : 0 ≤ 4 * (f * f * f * f * f) * ((a * p + b * q) * (a * p + b * q)) :=
          mul_nonneg (mul_nonneg (le_of_lt (lit_pos 4))
            (le_of_lt (mul_pos (mul_pos (mul_pos (mul_pos hf0 hf0) hf0) hf0) hf0))) (sq_nonneg _)
        have k : (Cx.ofK (e * f) * (⟨a, b⟩ : Cx K)
            - (Cx.ofK (e * f) * (⟨a, b⟩ : Cx K)).conj * (Cx.ofK (f * f) * (⟨a, b⟩ * ⟨a, b⟩ + ⟨p, q⟩ * ⟨p, q⟩))).normSq
            = f * f + 4 * (f * f * f * f * f) * ((a * p + b * q) * (a * p + b * q)) :=
          cert [a, b, p, q, e, f]
            ((fun x y => x * x + y * y)
              ((X 4 * X 5 * X 0 - 0 * X 1) - ((X 4 * X 5 * X 0 - 0 * X 1)
                  * (X 5 * X 5 * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3)) - 0 * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2)))
                - -(X 4 * X 5 * X 1 + 0 * X 0)
                  * (X 5 * X 5 * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2)) + 0 * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3)))))
              ((X 4 * X 5 * X 1 + 0 * X 0) - ((X 4 * X 5 * X 0 - 0 * X 1)
                  * (X 5 * X 5 * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2)) + 0 * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3)))
                + -(X 4 * X 5 * X 1 + 0 * X 0)
                  * (X 5 * X 5 * ((X 0 * X 0 - X 1 * X 1) + (X 2 * X 2 - X 3 * X 3)) - 0 * ((X 0 * X 1 + X 1 * X 0) + (X 2 * X 3 + X 3 * X 2))))))
            (X 5 * X 5 + 4 * (X 5 * X 5 * X 5 * X 5 * X 5) * ((X 0 * X 2 + X 1 * X 3) * (X 0 * X 2 + X 1 * X 3)))
            [(pk 6 [0x2620004, 0x4620022, 0x4620202, 0x5622002, 0x2620002, 0x5420002, 0x10621111,
              0x2620040, 0x5620220, 0x4622020, 0x2620020, 0x5420020, 0x2620400, 0x4622200,
              0x4620200, 0x5420200, 0x9500200, 0x2624000, 0x5622000, 0x4422000, 0x2620000,
              0x5420000, 0x2220000], X 0 * X 0 + X 1 * X 1, 1),
            (pk 6 [0x9620020, 0x8420020, 0x8500020, 0x2620200, 0x2622000, 0x6620000, 0x5420000,
              0x9500000], X 2 * X 2 + X 3 * X 3, 1),
            (pk 6 [0x10601111, 0x11401111, 0x10602020, 0x11402020, 0x9600020, 0x8400020,
              0x9602000, 0x8402000, 0x8600000, 0x9400000, 0x2200000], X 4 * X 4, 1),
            (pk 6 [0x10401111, 0x10402020, 0x9400020, 0x9402000, 0x8400000], X 5 * X 5, X 5 + 1)] ⟨hm, hn, he, hf, trivial⟩
        rw [k]
        exact le_shift [f, 4 * (f * f * f * f * f) * ((a * p + b * q) * (a * p + b * q))] nn
  refine ⟨key, fun h => ?_⟩
  have s := schur_small h
  have g : (1 : K) < f * f := lt_lcx1 [f] 1 hf hf0
  exact lt_irrefl _ (lt_trans g (lt_of_le_of_lt key s))

/-! ### The icosahedral dichotomy -/

/-- Coefficients of `X^3 (X^2 - X + 3)`, constant term first. -/
def spin2Contracting : List Int := [0, 0, 0, 3, -1, 1]

/-- Coefficients of `X (X^2 - 4)`, constant term first. -/
def spin1Nilpotent : List Int := [0, -4, 0, 1]

/-- Every nonzero complex root of the spin-two polynomial has squared modulus exactly three. -/
theorem spin2_root_modulus {z : Cx K} (h : peval spin2Contracting z = 0) (hz : z ≠ 0) : z.normSq = 3 := by
  have hp : 0 < z.normSq := by
    cases Cx.eq_zero_or z with
    | inl e => exact absurd e hz
    | inr e => exact e
  have h3 : z * z * z * (z * z - z + 3) = 0 := lcx1 [z] 1 h
  have hw : (z * z - z + 3).normSq = 0 := by
    have e : z.normSq * z.normSq * z.normSq * (z * z - z + 3).normSq = 0 := by
      rw [← Cx.normSq_mul, ← Cx.normSq_mul, ← Cx.normSq_mul, h3]
      exact ring_eq (a := (0 : K) * 0 + 0 * 0) (b := 0) []
    exact eq_zero_of_mul (mul_ne_zero (mul_ne_zero (ne_of_gt hp) (ne_of_gt hp)) (ne_of_gt hp)) e
  have hq : z * z - z + 3 = 0 := by
    cases Cx.eq_zero_or (z * z - z + 3) with
    | inl e => exact e
    | inr e => exact absurd hw (ne_of_gt e)
  cases z with
  | mk x y =>
    have hr : x * x - y * y - x + 3 = 0 := congrArg Cx.re hq
    have hi : x * y + y * x - y + 0 = 0 := congrArg Cx.im hq
    have hy : y * (2 * x - 1) = 0 := lc1 [x, y] 1 hi
    cases mul_eq_zero hy with
    | inl e =>
      rw [e] at hr
      have k : (0 : K) < (2 * x - 1) * (2 * x - 1) + 11 := add_pos' (sq_nonneg _) (lit_pos 11)
      exact absurd (lc1 [x] 4 hr : (2 * x - 1) * (2 * x - 1) + 11 = 0) (ne_of_gt k)
    | inr e =>
      show x * x + y * y = 3
      exact lc2 [x, y] (-1) hr x e

/-- **Icosahedral dichotomy.** The spin-two polynomial of every spin-one contracting gate has all nonzero roots
of squared modulus `3 > 1`, and the spin-one polynomial of every spin-two nilpotent gate has the root `2`. -/
theorem a5_dichotomy :
    (∀ z : Cx K, peval spin2Contracting z = 0 → z ≠ 0 → (1 : K) < z.normSq) ∧
      peval spin1Nilpotent (2 : Cx K) = 0 ∧ (1 : K) < (2 : Cx K).normSq := by
  refine ⟨?_, ring_eq [], ?_⟩
  · intro z h hz
    rw [spin2_root_modulus h hz]; exact lt_shift [] (lit_pos 2)
  · show (1 : K) < 2 * 2 + 0 * 0
    exact lt_shift [] (lit_pos 3)
end
end HigherRankBarrington
