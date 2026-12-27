import HigherRankBarrington.Su2Det
import HigherRankBarrington.Su2Trace
import HigherRankBarrington.Su2Second
/-
Theorem H2.1, nilpotent locus: the exact gauge conditions and the degree-nine polynomial.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-- The degree-nine polynomial of the nilpotent locus. -/
def n9 : List Int := [-1, -3, 28, 44, -200, 20, 260, -124, -96, 64]

/-- Coefficient of `d` in the linear branch relation. -/
def brA : List Int := [1, 2, -3, -4, 2, 2]

/-- Constant term of the linear branch relation `brA(c) d + brB(c) = 0`. -/
def brB : List Int := [1, 2, -9, 0, 6, -2]

/-- Closure polynomial `2 (1 - c) (1 + c)^2 - 1`, nonnegative exactly on the closure window. -/
def windowP : List Int := [1, 2, -2, -2]

/-- Trace of the gate operator as a form in the gauge coordinates. -/
def traceF {K : Type u} [Ops K] (c s Q fi d C S C' S' : K) : K :=
  C * (s * Q * (Ops.num 2 * c * (Ops.num 2 * (c * c) + c - Ops.num 2) * fi
      + Ops.num 2 * (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d))
    + S * (-(Ops.num 2 * Q * (c - Ops.num 1) * (Ops.num 1 + c) * (Ops.num 1 + d) * (Ops.num 2 * c + Ops.num 1)))
    + C' * (s * Q * (Ops.num 2 * c * (c + Ops.num 2) * fi + Ops.num 2 * (c - Ops.num 1) * d))
    + S' * (Ops.num 2 * Q * (c - Ops.num 1) * (Ops.num 1 + c) * (Ops.num 1 + d)) + Ops.num 4 * c * fi

/-- Second symmetric function of the gate operator as a form in the gauge coordinates. -/
def secondF {K : Type u} [Ops K] (c s Q fi d C S C' S' : K) : K :=
  (S * C' - C * S') * (s * (Ops.num 2 * (c * c) * (Ops.num 2 * c + Ops.num 3) * (fi * fi)
      + Ops.num 2 * (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d * fi))
    + (C * (Ops.num 8 * Q * s * ((Ops.num 2 * (c * c * c) + c * c - c - Ops.num 1) * fi
          + (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d))
      + S * (-(Ops.num 8 * Q * c * (c - Ops.num 1) * (Ops.num 1 + d) * (Ops.num 2 * c + Ops.num 1)))
      + C' * (-(Ops.num 8 * Q * s * ((c * c - c - Ops.num 1) * fi + (c - Ops.num 1) * d)))
      + S' * (Ops.num 8 * Q * c * (c - Ops.num 1) * (Ops.num 1 + d)))

/-- The gauge scalar: the nilpotent gauge has cosine `Q s gaugeB(c, d)`. -/
def gaugeB {K : Type u} [Ops K] (c d : K) : K :=
  (Ops.num 1 + d) * (Ops.num 2 * (c * c * c) - Ops.num 2 * c - Ops.num 1) + c * c * (d + Ops.num 2)

section
variable {K : Type u} [ORing K] {c s P Q fi : K}

/-- Trace law in the packaged form. -/
theorem su2_trace_form (h : Su2Gate c s P Q fi) (C S C' S' : K) :
    (gateS c s P Q C S C' S').trace = traceF c s Q fi (dAx P Q) C S C' S' := su2_trace_law h C S C' S'

/-- Second symmetric function in the packaged form. -/
theorem su2_second_form (h : Su2Gate c s P Q fi) {C S C' S' : K} (h1 : C * C + S * S = 1)
    (h2 : C' * C' + S' * S' = 1) :
    (gateS c s P Q C S C' S').second = secondF c s Q fi (dAx P Q) C S C' S' := su2_second_law h h1 h2

theorem one_ne_zero : (1 : K) ≠ 0 := ne_of_gt zero_lt_one

/-- Nondegeneracy facts of a closed gate. -/
theorem gate_nonzero (h : Su2Gate c s P Q fi) :
    P ≠ 0 ∧ Q ≠ 0 ∧ s ≠ 0 ∧ c - 1 ≠ 0 ∧ 1 + c ≠ 0 ∧ fi ≠ 0 := by
  have hc := h.closure
  have hi := h.inv
  have hs := h.circle
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro e; rw [e] at hc
    exact one_ne_zero (lc1 [c, Q] (-1) hc)
  · intro e; rw [e] at hc
    exact one_ne_zero (lc1 [c, P] (-1) hc)
  · intro e; rw [e] at hs
    exact one_ne_zero (lc2 [c, P, Q] (-1) hc (-(8 * (1 + c) * (P * P * (Q * Q)))) hs)
  · intro e
    exact one_ne_zero (lc2 [c, P, Q] (-1) hc (-(8 * ((1 + c) * (1 + c)) * (P * P * (Q * Q)))) e)
  · intro e
    exact one_ne_zero (lc2 [c, fi] (-1) hi fi e)
  · intro e; rw [e] at hi
    exact one_ne_zero (lc1 [c] (-1) hi)

/-- Two unit vectors with vanishing cross product agree up to a common sign. -/
theorem unit_parallel {C S C' S' : K} (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1)
    (hd : S * C' - C * S' = 0) : (C' = C ∧ S' = S) ∨ (C' = -C ∧ S' = -S) := by
  have hC : C' = C * (C * C' + S * S') := lc2 [C, S, C', S'] (-C') h1 S hd
  have hS : S' = S * (C * C' + S * S') := lc2 [C, S, C', S'] (-S') h1 (-C) hd
  have hr : (C * C' + S * S' - 1) * (C * C' + S * S' + 1) = 0 :=
    lc3 [C, S, C', S'] (C' * C' + S' * S') h1 1 h2 (-(S * C' - C * S')) hd
  cases mul_eq_zero hr with
  | inl h =>
    refine .inl ⟨?_, ?_⟩
    · exact lc2 [C, S, C', S'] 1 hC C h
    · exact lc2 [C, S, C', S'] 1 hS S h
  | inr h =>
    refine .inr ⟨?_, ?_⟩
    · exact lc2 [C, S, C', S'] 1 hC C h
    · exact lc2 [C, S, C', S'] 1 hS S h

/-- The closure relation in terms of `d`. -/
theorem closure_d (h : Su2Gate c s P Q fi) :
    2 * (c - 1) * ((1 + c) * (1 + c)) * (dAx P Q * dAx P Q - 1) = 1 := by
  unfold dAx
  exact lc2 [c, P, Q] 1 h.closure
    (2 * (c - 1) * ((1 + c) * (1 + c)) * (P * P + Q * Q + 1)) h.axes

/-- **Nilpotent gauges of a closed SU(2) gate with `c != 0`.** The gate operator has zero cube exactly when
the second gauge is the first one turned by pi, the first gauge is the stated one, and `c, d` satisfy
the linear branch relation. -/
theorem su2_nilpotent_iff (h : Su2Gate c s P Q fi) (hc : c ≠ 0) {C S C' S' : K}
    (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1) :
    ((gateS c s P Q C S C' S').mul (gateS c s P Q C S C' S')).mul (gateS c s P Q C S C' S') = M3.zero ↔
      (C' = -C ∧ S' = -S) ∧ (C = Q * s * gaugeB c (dAx P Q) ∧ c * S = s * C) ∧
        peval brA c * dAx P Q + peval brB c = 0 := by
  have nz := gate_nonzero h
  have hQ := nz.2.1
  have hs := nz.2.2.1
  have hm := nz.2.2.2.1
  have hf := nz.2.2.2.2.1
  have hfi := nz.2.2.2.2.2
  have hcl := closure_d h
  have hd1 : 1 + (P * P - Q * Q) ≠ 0 := by
    intro e
    exact mul_ne_zero (mul_ne_zero (lit_ne 2) nz.1) nz.1 (lc2 [P, Q] 1 e 1 h.axes)
  have hq2 : 2 * (Q * Q) = 1 - dAx P Q := by unfold dAx; exact lc1 [P, Q] 1 h.axes
  rw [M3.cube_zero_iff, su2_det_law h h1 h2, su2_second_form h h1 h2, su2_trace_form h]
  have hci := h.circle
  have hinv := h.inv
  unfold dAx at *
  generalize P * P - Q * Q = d at *
  constructor
  · intro hn
    have hT := hn.1
    have hE := hn.2.1
    have hD : S * C' - C * S' = 0 := by
      refine eq_zero_of_mul ?_ hn.2.2
      exact mul_ne_zero (mul_ne_zero (lit_ne 8) (mul_ne_zero hc hs)) hfi
    cases unit_parallel h1 h2 hD with
    | inl k =>
      rw [k.1, k.2] at hT hE
      have e : 16 * (c * c) * fi = 0 :=
        cert [c, s, Q, fi, d, C, S] (16 * (X 0 * X 0) * X 3) 0 [(4 * X 0, traceF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (X 5) (X 6), 0),
          (-(1 + X 0), secondF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (X 5) (X 6), 0)] ⟨hT, hE, trivial⟩
      exact absurd e (mul_ne_zero (mul_ne_zero (lit_ne 16) (mul_ne_zero hc hc)) hfi)
    | inr k =>
      rw [k.1, k.2] at hT hE
      have e : 16 * Q * (c - 1) * (1 + c) * (1 + d) * (s * C - c * S) = 0 :=
        cert [c, s, Q, fi, d, C, S] (16 * X 2 * (X 0 - 1) * (1 + X 0) * (1 + X 4) * (X 1 * X 5 - X 0 * X 6)) 0
          [(1, secondF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (-X 5) (-X 6), 0),
            (-(16 * X 5 * X 2 * X 1 * (X 0 - 1) * (1 + X 0)), X 3 * (1 + X 0), 1)] ⟨hE, hinv, trivial⟩
      have e1 : s * C - c * S = 0 := eq_zero_of_mul (mul_ne_zero (mul_ne_zero (mul_ne_zero
        (mul_ne_zero (lit_ne 16) hQ) hm) hf) hd1) e
      have hcc : C * C = c * c :=
        lcx3 [c, s, Q, fi, d, C, S] (X 0 * X 0) (-(X 5 * X 5))
          (X 1 * X 5 + X 0 * X 6) h1 hci e1
      have hC0 : C ≠ 0 := by
        intro e; rw [e] at hcc
        exact mul_ne_zero hc hc (lc1 [c] (-1) hcc)
      have e2 : 4 * C * (C - Q * s * gaugeB c d) = 0 := by
        exact cert [c, s, Q, fi, d, C, S] (4 * X 5 * (X 5 - (X 2 * X 1 * gaugeB (X 0) (X 4)))) 0
          [(X 0 * (1 + X 0), traceF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (-X 5) (-X 6), 0),
            (-(4 * X 2 * (X 0 - 1) * (1 + X 0) ^ 3 * (X 4 + 1)), X 1 * X 5 - X 0 * X 6, 0),
            (-(4 * (X 0 * X 0) * (X 5 * X 2 * (X 0 * X 0) * X 1 - 2 * X 5 * X 2 * X 1 + 1)), X 3 * (1 + X 0), 1),
            (4, X 5 * X 5, X 0 * X 0)] ⟨hT, e1, hinv, hcc, trivial⟩
      have e3 : C = Q * s * gaugeB c d := by
        have e4 := eq_zero_of_mul (mul_ne_zero (lit_ne 4) hC0) e2
        exact lc1 [C, Q * s * gaugeB c d] 1 e4
      refine ⟨k, ⟨e3, lc1 [c, s, C, S] (-1) e1⟩, ?_⟩
      have e5 : (1 - d) * (-(c - 1) * (1 + c)) * (gaugeB c d * gaugeB c d) = 2 * (c * c) := by
        rw [← hcc, e3]
        exact lcx2 [c, s, Q, d, gaugeB c d] (-((1 - X 0 * X 0) * (X 4 * X 4)))
          (-(2 * (X 2 * X 2) * (X 4 * X 4))) hq2 hci
      have e6 : 2 * ((c - 1) * (c - 1)) * (1 + c) ^ 5 * (peval brA c * d + peval brB c) = 0 := by
        exact cert [c, d] (2 * ((X 0 - 1) * (X 0 - 1)) * (1 + X 0) ^ 5 * (pevEx brA (X 0) * X 1 + pevEx brB (X 0))) 0
          [(4 * ((X 0 - 1) * (X 0 - 1)) * (1 + X 0) ^ 4, (1 - X 1) * (-(X 0 - 1) * (1 + X 0)) * (gaugeB (X 0) (X 1) * gaugeB (X 0) (X 1)), 2 * (X 0 * X 0)),
            (2 * ((1 - X 0) * (X 0 - 1) ^ 2 * (1 + X 0) ^ 4 * (2 * X 0 + 1)
              * (2 * X 0 ^ 3 * X 1 + 2 * X 0 ^ 3 + X 0 ^ 2 * X 1 + 3 * X 0 ^ 2 - 2 * X 0 * X 1 - 2 * X 0 - X 1 - 1)),
              2 * (X 0 - 1) * ((1 + X 0) * (1 + X 0)) * (X 1 * X 1 - 1), 1)] ⟨e5, hcl, trivial⟩
      refine eq_zero_of_mul (mul_ne_zero (mul_ne_zero (lit_ne 2) (mul_ne_zero hm hm)) ?_) e6
      exact pow_ne hf 5
  · intro hn
    have e1 : s * C - c * S = 0 := lc1 [c, s, C, S] (-1) hn.2.1.2
    have hcc : C * C = c * c :=
      lcx3 [c, s, Q, fi, d, C, S] (X 0 * X 0) (-(X 5 * X 5))
        (X 1 * X 5 + X 0 * X 6) h1 hci e1
    have hC0 : C ≠ 0 := by
      intro e; rw [e] at hcc
      exact mul_ne_zero hc hc (lc1 [c] (-1) hcc)
    have hB := hn.2.1.1
    have k := hn.1
    rw [k.1, k.2]
    refine ⟨?_, ?_, ?_⟩
    · refine eq_zero_of_mul (mul_ne_zero hc hf) ?_
      exact cert [c, s, Q, fi, d, C, S] (X 0 * (1 + X 0) * traceF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (-X 5) (-X 6)) 0
        [(4 * X 2 * (X 0 - 1) * (1 + X 0) ^ 3 * (X 4 + 1), X 1 * X 5 - X 0 * X 6, 0),
          (4 * (X 0 * X 0) * (X 5 * X 2 * (X 0 * X 0) * X 1 - 2 * X 5 * X 2 * X 1 + 1), X 3 * (1 + X 0), 1),
          (-4, X 5 * X 5, X 0 * X 0), (4 * X 5, X 5, (X 2 * X 1 * gaugeB (X 0) (X 4)))] ⟨e1, hinv, hcc, hB, trivial⟩
    · exact cert [c, s, Q, fi, d, C, S] (secondF (X 0) (X 1) (X 2) (X 3) (X 4) (X 5) (X 6) (-X 5) (-X 6)) 0
        [(16 * X 2 * (X 0 - 1) * (1 + X 0) * (1 + X 4), X 1 * X 5 - X 0 * X 6, 0),
          (16 * X 5 * X 2 * X 1 * (X 0 - 1) * (1 + X 0), X 3 * (1 + X 0), 1)] ⟨e1, hinv, trivial⟩
    · exact ring_eq [c, s, fi, C, S]

/-- **Existence of the gauge.** Whenever `c, d` satisfy the linear branch relation, the gate has a gauge
with vanishing cube. -/
theorem su2_nilpotent_exists (h : Su2Gate c s P Q fi) (hc : c ≠ 0)
    (hr : peval brA c * dAx P Q + peval brB c = 0) :
    ∃ C S : K, C * C + S * S = 1 ∧
      ((gateS c s P Q C S (-C) (-S)).mul (gateS c s P Q C S (-C) (-S))).mul
        (gateS c s P Q C S (-C) (-S)) = M3.zero := by
  have nz := gate_nonzero h
  have hm := nz.2.2.2.1
  have hf := nz.2.2.2.2.1
  have hcl := closure_d h
  have hci := h.circle
  have hq2 : 2 * (Q * Q) = 1 - dAx P Q := by unfold dAx; exact lc1 [P, Q] 1 h.axes
  have key : Q * s * gaugeB c (dAx P Q) = c ∨ Q * s * gaugeB c (dAx P Q) = -c := by
    generalize dAx P Q = d at *
    have e5 : 4 * ((c - 1) * (c - 1)) * (1 + c) ^ 4 *
        ((1 - d) * (-(c - 1) * (1 + c)) * (gaugeB c d * gaugeB c d) - 2 * (c * c)) = 0 := by
      exact cert [c, d] (4 * ((X 0 - 1) * (X 0 - 1)) * (1 + X 0) ^ 4 * ((1 - X 1) * (-(X 0 - 1) * (1 + X 0)) * (gaugeB (X 0) (X 1) * gaugeB (X 0) (X 1)) - 2 * (X 0 * X 0))) 0
        [(2 * ((X 0 - 1) * (X 0 - 1)) * (1 + X 0) ^ 5, pevEx brA (X 0) * X 1 + pevEx brB (X 0), 0),
          (-(2 * ((1 - X 0) * (X 0 - 1) ^ 2 * (1 + X 0) ^ 4 * (2 * X 0 + 1)
              * (2 * X 0 ^ 3 * X 1 + 2 * X 0 ^ 3 + X 0 ^ 2 * X 1 + 3 * X 0 ^ 2 - 2 * X 0 * X 1 - 2 * X 0 - X 1 - 1))),
            2 * (X 0 - 1) * ((1 + X 0) * (1 + X 0)) * (X 1 * X 1 - 1), 1)] ⟨hr, hcl, trivial⟩
    have e6 := eq_zero_of_mul (mul_ne_zero (mul_ne_zero (lit_ne 4) (mul_ne_zero hm hm)) (pow_ne hf 4)) e5
    have e7 : 2 * ((Q * s * gaugeB c d - c) * (Q * s * gaugeB c d + c)) = 0 :=
      lcx3 [c, s, Q, d, gaugeB c d] 1 ((1 - X 0 * X 0) * (X 4 * X 4)) (2 * (X 2 * X 2) * (X 4 * X 4)) e6 hq2 hci
    cases mul_eq_zero (eq_zero_of_mul (lit_ne 2) e7) with
    | inl e => exact .inl (lc1 [Q * s * gaugeB c d, c] 1 e)
    | inr e => exact .inr (lc1 [Q * s * gaugeB c d, c] 1 e)
  cases key with
  | inl e =>
    have h1 : c * c + s * s = 1 := lc1 [c, s] 1 hci
    refine ⟨c, s, h1, (su2_nilpotent_iff h hc h1 ?_).2 ⟨⟨rfl, rfl⟩, ⟨e.symm, ring_eq [c, s]⟩, hr⟩⟩
    exact lc1 [c, s] 1 hci
  | inr e =>
    have h1 : -c * -c + -s * -s = 1 := lc1 [c, s] 1 hci
    refine ⟨-c, -s, h1, (su2_nilpotent_iff h hc h1 ?_).2 ⟨⟨rfl, rfl⟩, ⟨e.symm, ring_eq [c, s]⟩, hr⟩⟩
    exact lc1 [c, s] 1 hci

/-- **Degree-nine elimination.** The branch relation and closure force `N_9(c) = 0`. -/
theorem branch_forces_n9 (h : Su2Gate c s P Q fi)
    (hr : peval brA c * dAx P Q + peval brB c = 0) : peval n9 c = 0 := by
  have nz := gate_nonzero h
  have hcl := closure_d h
  generalize dAx P Q = d at *
  refine eq_zero_of_mul (mul_ne_zero nz.2.2.2.1 (pow_ne nz.2.2.2.2.1 2)) ?_
  exact lcx2 [c, d] (-(2 * (X 0 - 1) * (1 + X 0) ^ 2 * (pevEx brB (X 0) - pevEx brA (X 0) * X 1)))
    (-(pevEx brA (X 0) * pevEx brA (X 0))) hr hcl

/-- At `c = 0` the two characteristic equations become bilinear in the gauge vectors. -/
theorem c0_forms (h : Su2Gate (0 : K) s P Q fi) (C S C' S' : K) :
    (traceF 0 s Q fi (dAx P Q) C S C' S' = 0 ↔
      s * dAx P Q * (C + C') = (1 + dAx P Q) * (S - S')) ∧
    (secondF 0 s Q fi (dAx P Q) C S C' S' = 0 ↔
      4 * Q * (1 + dAx P Q) * (C' - C) = dAx P Q * (S * C' - C * S')) := by
  have nz := gate_nonzero h
  have hf : fi = 1 := lc1 [fi] 1 h.inv
  rw [hf]
  generalize dAx P Q = d
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro e
    have e2 : -(2 * Q) * (s * d * (C + C') - (1 + d) * (S - S')) = 0 :=
      cert [s, Q, d, C, S, C', S'] (-(2 * X 1) * (X 0 * X 2 * (X 3 + X 5) - (1 + X 2) * (X 4 - X 6))) 0
        [(1, traceF 0 (X 0) (X 1) 1 (X 2) (X 3) (X 4) (X 5) (X 6), 0)] ⟨e, trivial⟩
    have e3 : 2 * Q * (s * d * (C + C') - (1 + d) * (S - S')) = 0 := lcx1 [Q, s * d * (C + C'), (1 + d) * (S - S')] (-1) e2
    exact lc1 [s * d * (C + C'), (1 + d) * (S - S')] 1 (eq_zero_of_mul (mul_ne_zero (lit_ne 2) nz.2.1) e3)
  · intro e
    exact cert [s, Q, d, C, S, C', S'] (traceF 0 (X 0) (X 1) 1 (X 2) (X 3) (X 4) (X 5) (X 6)) 0
      [(-(2 * X 1), X 0 * X 2 * (X 3 + X 5), (1 + X 2) * (X 4 - X 6))] ⟨e, trivial⟩
  · intro e
    have e2 : 2 * s * (4 * Q * (1 + d) * (C' - C) - d * (S * C' - C * S')) = 0 :=
      cert [s, Q, d, C, S, C', S'] (2 * X 0 * (4 * X 1 * (1 + X 2) * (X 5 - X 3)
          - X 2 * (X 4 * X 5 - X 3 * X 6))) 0
        [(1, secondF 0 (X 0) (X 1) 1 (X 2) (X 3) (X 4) (X 5) (X 6), 0)] ⟨e, trivial⟩
    exact lc1 [4 * Q * (1 + d) * (C' - C), d * (S * C' - C * S')] 1
      (eq_zero_of_mul (mul_ne_zero (lit_ne 2) nz.2.2.1) e2)
  · intro e
    exact cert [s, Q, d, C, S, C', S'] (secondF 0 (X 0) (X 1) 1 (X 2) (X 3) (X 4) (X 5) (X 6)) 0
      [(2 * X 0, 4 * X 1 * (1 + X 2) * (X 5 - X 3), X 2 * (X 4 * X 5 - X 3 * X 6))] ⟨e, trivial⟩

/-- **Splitting at `c = 0`.** There the determinant vanishes for every gauge. The cube vanishes exactly on
two families: equal gauges with `C = 0`, or gauges that differ by the angle with cosine `d` and sine
`s d`, with the first gauge on one line. Each family meets the unit circle in at most two points. -/
theorem su2_nilpotent_c0 (h : Su2Gate (0 : K) s P Q fi) {C S C' S' : K}
    (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1) :
    ((gateS 0 s P Q C S C' S').mul (gateS 0 s P Q C S C' S')).mul (gateS 0 s P Q C S C' S') = M3.zero ↔
      (C = 0 ∧ C' = 0 ∧ S' = S) ∨
      (C' = dAx P Q * C + s * dAx P Q * S ∧ S' = dAx P Q * S - s * dAx P Q * C ∧
        8 * Q * (1 + dAx P Q) * (s * dAx P Q * S - (1 - dAx P Q) * C) = s) := by
  have nz := gate_nonzero h
  have hQ := nz.2.1
  have hs := nz.2.2.1
  have hcl := closure_d h
  have hd1 : 1 + dAx P Q ≠ 0 := by
    intro e
    unfold dAx at e
    exact mul_ne_zero (mul_ne_zero (lit_ne 2) nz.1) nz.1 (lc2 [P, Q] 1 e 1 h.axes)
  have hq2 : 2 * (Q * Q) = 1 - dAx P Q := by unfold dAx; exact lc1 [P, Q] 1 h.axes
  have hci : s * s = 1 := lc1 [s] 1 h.circle
  have fo := c0_forms h C S C' S'
  rw [M3.cube_zero_iff, su2_det_law h h1 h2, su2_second_form h h1 h2, su2_trace_form h, fo.1, fo.2]
  generalize dAx P Q = d at *
  have hd2 : 2 * (d * d) = 1 := lc1 [d] (-1) hcl
  constructor
  · intro hn
    have hT := hn.1
    have hE := hn.2.1
    have hK : C' = C * (C * C' + S * S') + S * (S * C' - C * S') := lc1 [C, S, C', S'] (-C') h1
    have hL : S' = S * (C * C' + S * S') - C * (S * C' - C * S') := lc1 [C, S, C', S'] (-S') h1
    have hrx : (C * C' + S * S') * (C * C' + S * S') + (S * C' - C * S') * (S * C' - C * S') = 1 :=
      lc2 [C, S, C', S'] (C' * C' + S' * S') h1 1 h2
    generalize C * C' + S * S' = r at *
    generalize hx : S * C' - C * S' = x at *
    have e1 : (s * d * (1 + r) - (1 + d) * x) * (C + C') = 0 := by
      rw [hK, hL] at hT; rw [hK]
      exact lcx2 [s, d, C, S, r, x] (1 + X 4) (-(X 3 * (1 + X 1))) hT hrx
    cases mul_eq_zero e1 with
    | inr k =>
      have hC' : C' = -C := lc1 [C, C'] 1 k
      have hS : S' = S := by
        have e2 : (1 + d) * (S - S') = 0 := lc2 [s, d, C, C', S, S'] (-1) hT (s * d) k
        exact lc1 [S, S'] (-1) (eq_zero_of_mul hd1 e2)
      refine .inl ?_
      have hC : C = 0 := by
        have e3 : 2 * (C * (d * S - 4 * Q * (1 + d))) = 0 := by
          rw [← hx, hC', hS] at hE
          exact lcx1 [Q, d, C, S] 1 hE
        have e3 := eq_zero_of_mul (lit_ne 2) e3
        cases mul_eq_zero e3 with
        | inl k => exact k
        | inr k =>
          have u : 8 * (1 + d) = 1 - C * C :=
            lcx4 [Q, d, C, S] (-(2 * (X 1 * X 3 + 4 * X 0 * (1 + X 1)))) (-(16 * ((1 + X 1) * (1 + X 1))))
              (8 * (1 + X 1) + X 3 * X 3) 1 k hq2 hd2 h1
          have v : 17 + (14 * (C * C) + C * C * (C * C)) = 0 :=
            lcx2 [d, C] (7 + X 1 * X 1 - 8 * X 0) 32 u hd2
          have w : (0 : K) < 17 + (14 * (C * C) + C * C * (C * C)) :=
            add_pos (lit_pos 17) (add_nonneg (mul_nonneg (le_of_lt (lit_pos 14)) (sq_nonneg C)) (sq_nonneg (C * C)))
          exact absurd v (ne_of_gt w)
      exact ⟨hC, by rw [hC', hC]; exact ring_eq (b := 0) [], hS⟩
    | inl k =>
      have hr1 : 1 + r ≠ 0 := by
        intro e
        have ex : x = 0 := eq_zero_of_mul hd1 (lc2 [s, d, r, x] (-1) k (s * d) e)
        rw [ex] at hK hL hE
        have eS : S = 0 := by
          refine eq_zero_of_mul (mul_ne_zero (lit_ne 2) hd1) ?_
          exact lcx4 [s, d, C, S, C', S', r] (-1) (X 0 * X 1) (1 + X 1)
            (X 0 * X 1 * X 2 + (1 + X 1) * X 3) hT hK hL e
        have eC : C = 0 := by
          refine eq_zero_of_mul (mul_ne_zero (mul_ne_zero (lit_ne 16) hQ) hd1) ?_
          exact lcx3 [Q, d, C, S, C', r] (-2) (8 * X 0 * (1 + X 1)) (8 * X 0 * (1 + X 1) * X 2) hE hK e
        rw [eS, eC] at h1
        exact one_ne_zero (lc1 [] (-1) h1)
      have e2 : (1 + r) * (d * d * (1 + r) - (1 + d) * (1 + d) * (1 - r)) = 0 :=
        lcx3 [s, d, r, x] (X 0 * X 1 * (1 + X 2) + (1 + X 1) * X 3) (-(X 1 * X 1 * ((1 + X 2) * (1 + X 2))))
          ((1 + X 1) * (1 + X 1)) k hci hrx
      have e3 := eq_zero_of_mul hr1 e2
      have hr : r = d := by
        have e4 : 2 * (1 + d) * (r - d) = 0 := lc2 [d, r] 1 e3 (-(r + 1)) hd2
        exact lc1 [r, d] 1 (eq_zero_of_mul (mul_ne_zero (lit_ne 2) hd1) e4)
      have hxv : x = s * d := by
        rw [hr] at k
        have e4 : (1 + d) * (x - s * d) = 0 := lc1 [s, d, x] (-1) k
        exact lc1 [x, s * d] 1 (eq_zero_of_mul hd1 e4)
      rw [hr, hxv] at hK hL
      rw [hxv, hK] at hE
      exact .inr ⟨lc1 [s, d, C, S, C'] 1 hK, lc1 [s, d, C, S, S'] 1 hL,
        lcx2 [s, Q, d, C, S] 2 (X 0) hE hd2⟩
  · intro hn
    refine ⟨?_, ?_, ring_eq [s, fi, C, S, C', S']⟩
    · cases hn with
      | inl k => rw [k.1, k.2.1, k.2.2]; exact ring_eq [s, d, S]
      | inr k => rw [k.1, k.2.1]; exact lcx2 [s, d, C, S] (X 1 * X 1 * X 3) (X 3) hci hd2
    · cases hn with
      | inl k => rw [k.1, k.2.1, k.2.2]; exact ring_eq [Q, d, S]
      | inr k =>
        have k3 := k.2.2
        rw [k.1, k.2.1]
        have e : 2 * (4 * Q * (1 + d) * (d * C + s * d * S - C)
            - d * (S * (d * C + s * d * S) - C * (d * S - s * d * C))) = 0 :=
          lcx3 [s, Q, d, C, S] 1 (-(2 * X 0 * (X 2 * X 2))) (-(X 0)) k3 h1 hd2
        exact lc1 [4 * Q * (1 + d) * (d * C + s * d * S - C),
          d * (S * (d * C + s * d * S) - C * (d * S - s * d * C))] 1 (eq_zero_of_mul (lit_ne 2) e)
end
end HigherRankBarrington
