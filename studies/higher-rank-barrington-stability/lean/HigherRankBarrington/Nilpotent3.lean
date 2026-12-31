import HigherRankBarrington.Mat3
/-
Nilpotency of a three by three matrix over an ordered ring: the cube vanishes exactly when the trace,
the second symmetric function and the determinant vanish.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-- Matrix equality from equality of entries. -/
theorem M3.ext' {K : Type u} {A B : M3 K} (h1 : A.a11 = B.a11) (h2 : A.a12 = B.a12) (h3 : A.a13 = B.a13)
    (h4 : A.a21 = B.a21) (h5 : A.a22 = B.a22) (h6 : A.a23 = B.a23) (h7 : A.a31 = B.a31)
    (h8 : A.a32 = B.a32) (h9 : A.a33 = B.a33) : A = B := by
  cases A; cases B; cases h1; cases h2; cases h3; cases h4; cases h5; cases h6; cases h7; cases h8
  cases h9; rfl

/-- The zero matrix. -/
def M3.zero {K : Type u} [Ops K] : M3 K := ⟨Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0,
  Ops.num 0, Ops.num 0, Ops.num 0⟩

/-- Entrywise scalar multiple. -/
def M3.smul {K : Type u} [Ops K] (k : K) (A : M3 K) : M3 K :=
  ⟨k * A.a11, k * A.a12, k * A.a13, k * A.a21, k * A.a22, k * A.a23, k * A.a31, k * A.a32, k * A.a33⟩

section
variable {K : Type u} [CRing K]

/-- Determinant of a product. -/
theorem M3.det_mul (A B : M3 K) : (A.mul B).det = A.det * B.det :=
  cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33,
      B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
    ((⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ : M3 Ex).mul
      ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩).det
    ((⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ : M3 Ex).det *
      (⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩ : M3 Ex).det) [] trivial

/-- Cayley-Hamilton in the form `A^3 = t A^2 - e A + d`. -/
theorem M3.cayley_hamilton (A : M3 K) :
    (A.mul A).mul A = (((A.mul A).smul A.trace).sub (A.smul A.second)).add
      ⟨A.det, 0, 0, 0, A.det, 0, 0, 0, A.det⟩ := by
  cases A with
  | mk a b c d e f g h i =>
    refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a11) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a11 - A.second * A.a11 + A.det)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a12) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a12 - A.second * A.a12 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a13) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a13 - A.second * A.a13 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a21) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a21 - A.second * A.a21 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a22) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a22 - A.second * A.a22 + A.det)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a23) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a23 - A.second * A.a23 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a31) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a31 - A.second * A.a31 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a32) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a32 - A.second * A.a32 + 0)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
    · exact cert [a, b, c, d, e, f, g, h, i]
        ((fun A : M3 Ex => ((A.mul A).mul A).a33) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
        ((fun A : M3 Ex => A.trace * (A.mul A).a33 - A.second * A.a33 + A.det)
          ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial

/-- `tr A^3 = t^3 - 3 t e + 3 d`. -/
theorem M3.trace_cube (A : M3 K) : ((A.mul A).mul A).trace
    = A.trace * A.trace * A.trace - 3 * (A.trace * A.second) + 3 * A.det :=
  cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
    ((fun A : M3 Ex => ((A.mul A).mul A).trace) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
    ((fun A : M3 Ex => A.trace * A.trace * A.trace - 3 * (A.trace * A.second) + 3 * A.det)
      ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial

end

section
variable {K : Type u} [ORing K]

theorem eq_zero_or (a : K) : a = 0 ∨ a ≠ 0 := by
  cases lt_tri a 0 with
  | inl h => exact .inr (ne_of_lt h)
  | inr h => cases h with
    | inl h => exact .inl h
    | inr h => exact .inr (ne_of_gt h)

theorem mul_eq_zero {a b : K} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  cases eq_zero_or a with
  | inl h' => exact .inl h'
  | inr h' => exact .inr (eq_zero_of_mul h' h)

/-- **Nilpotency criterion.** `A^3 = 0` exactly when all three characteristic coefficients vanish. -/
theorem M3.cube_zero_iff (A : M3 K) :
    (A.mul A).mul A = M3.zero ↔ A.trace = 0 ∧ A.second = 0 ∧ A.det = 0 := by
  constructor
  · intro h
    have hd3 : A.det * A.det * A.det = 0 := by
      rw [← M3.det_mul, ← M3.det_mul, h]
      exact ring_eq (a := (0 : K) * (0 * 0 - 0 * 0) - 0 * (0 * 0 - 0 * 0) + 0 * (0 * 0 - 0 * 0)) []
    have hd : A.det = 0 := by
      cases mul_eq_zero hd3 with
      | inl h => exact eq_zero_of_sq h
      | inr h => exact h
    have ht : ((A.mul A).mul A).trace = 0 := by
      rw [h]; exact ring_eq (a := (0 : K) + 0 + 0) []
    rw [M3.trace_cube, hd] at ht
    have k1 : A.trace * (A.trace * A.trace - 3 * A.second) = 0 :=
      lc1 [A.trace, A.second] 1 ht
    have hc2 : A.second * A.second * A.second = 0 := by
      have e : ((A.mul A).mul A).second = 0 := by
        rw [h]; exact ring_eq (a := ((0 : K) * 0 - 0 * 0) + (0 * 0 - 0 * 0) + (0 * 0 - 0 * 0)) []
      have e2 : ((A.mul A).mul A).second = A.second * A.second * A.second
          - 3 * (A.trace * A.second * A.det) + 3 * (A.det * A.det) :=
        cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
          ((fun A : M3 Ex => ((A.mul A).mul A).second) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩)
          ((fun A : M3 Ex => A.second * A.second * A.second - 3 * (A.trace * A.second * A.det)
              + 3 * (A.det * A.det)) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩) [] trivial
      rw [e, hd] at e2
      exact lc1 [A.trace, A.second] (-1) e2
    have hE : A.second = 0 := by
      cases mul_eq_zero hc2 with
      | inl h => exact eq_zero_of_sq h
      | inr h => exact h
    rw [hE] at k1
    have hT : A.trace = 0 := by
      cases mul_eq_zero k1 with
      | inl h => exact h
      | inr h => exact eq_zero_of_sq (lc1 [A.trace] 1 h)
    exact ⟨hT, hE, hd⟩
  · intro h
    rw [M3.cayley_hamilton, h.1, h.2.1, h.2.2]
    refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · exact ring_eq (a := 0 * (A.mul A).a11 - 0 * A.a11 + 0) (b := 0) [(A.mul A).a11, A.a11]
    · exact ring_eq (a := 0 * (A.mul A).a12 - 0 * A.a12 + 0) (b := 0) [(A.mul A).a12, A.a12]
    · exact ring_eq (a := 0 * (A.mul A).a13 - 0 * A.a13 + 0) (b := 0) [(A.mul A).a13, A.a13]
    · exact ring_eq (a := 0 * (A.mul A).a21 - 0 * A.a21 + 0) (b := 0) [(A.mul A).a21, A.a21]
    · exact ring_eq (a := 0 * (A.mul A).a22 - 0 * A.a22 + 0) (b := 0) [(A.mul A).a22, A.a22]
    · exact ring_eq (a := 0 * (A.mul A).a23 - 0 * A.a23 + 0) (b := 0) [(A.mul A).a23, A.a23]
    · exact ring_eq (a := 0 * (A.mul A).a31 - 0 * A.a31 + 0) (b := 0) [(A.mul A).a31, A.a31]
    · exact ring_eq (a := 0 * (A.mul A).a32 - 0 * A.a32 + 0) (b := 0) [(A.mul A).a32, A.a32]
    · exact ring_eq (a := 0 * (A.mul A).a33 - 0 * A.a33 + 0) (b := 0) [(A.mul A).a33, A.a33]
end
end HigherRankBarrington
