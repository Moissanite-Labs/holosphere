import HigherRankBarrington.NRing
import HigherRankBarrington.Norm
import HigherRankBarrington.Su2Gate
/-
Theorem H2.2, sharp failure: the SU(2) gate placed in SO(3) inside SU(3), with the dual vector
`diag(1, 1, -2)` transported by `Ad(b a)`.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K]

/-- The identity matrix. -/
def M3.one {K : Type u} [Ops K] : M3 K := ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1, Ops.num 0,
  Ops.num 0, Ops.num 0, Ops.num 1⟩

/-- Entrywise negation. -/
def M3.neg {K : Type u} [Ops K] (A : M3 K) : M3 K :=
  ⟨-A.a11, -A.a12, -A.a13, -A.a21, -A.a22, -A.a23, -A.a31, -A.a32, -A.a33⟩

theorem M3.mul_assoc' (A B C : M3 K) : (A.mul B).mul C = A.mul (B.mul C) := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a11) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a11) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a12) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a12) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a13) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a13) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a21) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a21) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a22) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a22) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a23) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a23) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a31) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a31) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a32) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a32) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial
  · exact cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33,
        C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33]
      ((fun A B C : M3 Ex => ((A.mul B).mul C).a33) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩)
      ((fun A B C : M3 Ex => (A.mul (B.mul C)).a33) ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩
        ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩
        ⟨X 18, X 19, X 20, X 21, X 22, X 23, X 24, X 25, X 26⟩) [] trivial

theorem M3.mul_add' (A B C : M3 K) : A.mul (B.add C) = (A.mul B).add (A.mul C) := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact ring_eq (a := (A.a11 * (B.a11 + C.a11) + A.a12 * (B.a21 + C.a21) + A.a13 * (B.a31 + C.a31))) (b := (A.a11 * B.a11 + A.a12 * B.a21 + A.a13 * B.a31) + (A.a11 * C.a11 + A.a12 * C.a21 + A.a13 * C.a31)) [A.a11, A.a12, A.a13, B.a11, B.a21, B.a31, C.a11, C.a21, C.a31]
  · exact ring_eq (a := (A.a11 * (B.a12 + C.a12) + A.a12 * (B.a22 + C.a22) + A.a13 * (B.a32 + C.a32))) (b := (A.a11 * B.a12 + A.a12 * B.a22 + A.a13 * B.a32) + (A.a11 * C.a12 + A.a12 * C.a22 + A.a13 * C.a32)) [A.a11, A.a12, A.a13, B.a12, B.a22, B.a32, C.a12, C.a22, C.a32]
  · exact ring_eq (a := (A.a11 * (B.a13 + C.a13) + A.a12 * (B.a23 + C.a23) + A.a13 * (B.a33 + C.a33))) (b := (A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33) + (A.a11 * C.a13 + A.a12 * C.a23 + A.a13 * C.a33)) [A.a11, A.a12, A.a13, B.a13, B.a23, B.a33, C.a13, C.a23, C.a33]
  · exact ring_eq (a := (A.a21 * (B.a11 + C.a11) + A.a22 * (B.a21 + C.a21) + A.a23 * (B.a31 + C.a31))) (b := (A.a21 * B.a11 + A.a22 * B.a21 + A.a23 * B.a31) + (A.a21 * C.a11 + A.a22 * C.a21 + A.a23 * C.a31)) [A.a21, A.a22, A.a23, B.a11, B.a21, B.a31, C.a11, C.a21, C.a31]
  · exact ring_eq (a := (A.a21 * (B.a12 + C.a12) + A.a22 * (B.a22 + C.a22) + A.a23 * (B.a32 + C.a32))) (b := (A.a21 * B.a12 + A.a22 * B.a22 + A.a23 * B.a32) + (A.a21 * C.a12 + A.a22 * C.a22 + A.a23 * C.a32)) [A.a21, A.a22, A.a23, B.a12, B.a22, B.a32, C.a12, C.a22, C.a32]
  · exact ring_eq (a := (A.a21 * (B.a13 + C.a13) + A.a22 * (B.a23 + C.a23) + A.a23 * (B.a33 + C.a33))) (b := (A.a21 * B.a13 + A.a22 * B.a23 + A.a23 * B.a33) + (A.a21 * C.a13 + A.a22 * C.a23 + A.a23 * C.a33)) [A.a21, A.a22, A.a23, B.a13, B.a23, B.a33, C.a13, C.a23, C.a33]
  · exact ring_eq (a := (A.a31 * (B.a11 + C.a11) + A.a32 * (B.a21 + C.a21) + A.a33 * (B.a31 + C.a31))) (b := (A.a31 * B.a11 + A.a32 * B.a21 + A.a33 * B.a31) + (A.a31 * C.a11 + A.a32 * C.a21 + A.a33 * C.a31)) [A.a31, A.a32, A.a33, B.a11, B.a21, B.a31, C.a11, C.a21, C.a31]
  · exact ring_eq (a := (A.a31 * (B.a12 + C.a12) + A.a32 * (B.a22 + C.a22) + A.a33 * (B.a32 + C.a32))) (b := (A.a31 * B.a12 + A.a32 * B.a22 + A.a33 * B.a32) + (A.a31 * C.a12 + A.a32 * C.a22 + A.a33 * C.a32)) [A.a31, A.a32, A.a33, B.a12, B.a22, B.a32, C.a12, C.a22, C.a32]
  · exact ring_eq (a := (A.a31 * (B.a13 + C.a13) + A.a32 * (B.a23 + C.a23) + A.a33 * (B.a33 + C.a33))) (b := (A.a31 * B.a13 + A.a32 * B.a23 + A.a33 * B.a33) + (A.a31 * C.a13 + A.a32 * C.a23 + A.a33 * C.a33)) [A.a31, A.a32, A.a33, B.a13, B.a23, B.a33, C.a13, C.a23, C.a33]

theorem M3.add_mul'' (A B C : M3 K) : (A.add B).mul C = (A.mul C).add (B.mul C) := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact ring_eq (a := ((A.a11 + B.a11) * C.a11 + (A.a12 + B.a12) * C.a21 + (A.a13 + B.a13) * C.a31)) (b := (A.a11 * C.a11 + A.a12 * C.a21 + A.a13 * C.a31) + (B.a11 * C.a11 + B.a12 * C.a21 + B.a13 * C.a31)) [A.a11, A.a12, A.a13, B.a11, B.a12, B.a13, C.a11, C.a21, C.a31]
  · exact ring_eq (a := ((A.a11 + B.a11) * C.a12 + (A.a12 + B.a12) * C.a22 + (A.a13 + B.a13) * C.a32)) (b := (A.a11 * C.a12 + A.a12 * C.a22 + A.a13 * C.a32) + (B.a11 * C.a12 + B.a12 * C.a22 + B.a13 * C.a32)) [A.a11, A.a12, A.a13, B.a11, B.a12, B.a13, C.a12, C.a22, C.a32]
  · exact ring_eq (a := ((A.a11 + B.a11) * C.a13 + (A.a12 + B.a12) * C.a23 + (A.a13 + B.a13) * C.a33)) (b := (A.a11 * C.a13 + A.a12 * C.a23 + A.a13 * C.a33) + (B.a11 * C.a13 + B.a12 * C.a23 + B.a13 * C.a33)) [A.a11, A.a12, A.a13, B.a11, B.a12, B.a13, C.a13, C.a23, C.a33]
  · exact ring_eq (a := ((A.a21 + B.a21) * C.a11 + (A.a22 + B.a22) * C.a21 + (A.a23 + B.a23) * C.a31)) (b := (A.a21 * C.a11 + A.a22 * C.a21 + A.a23 * C.a31) + (B.a21 * C.a11 + B.a22 * C.a21 + B.a23 * C.a31)) [A.a21, A.a22, A.a23, B.a21, B.a22, B.a23, C.a11, C.a21, C.a31]
  · exact ring_eq (a := ((A.a21 + B.a21) * C.a12 + (A.a22 + B.a22) * C.a22 + (A.a23 + B.a23) * C.a32)) (b := (A.a21 * C.a12 + A.a22 * C.a22 + A.a23 * C.a32) + (B.a21 * C.a12 + B.a22 * C.a22 + B.a23 * C.a32)) [A.a21, A.a22, A.a23, B.a21, B.a22, B.a23, C.a12, C.a22, C.a32]
  · exact ring_eq (a := ((A.a21 + B.a21) * C.a13 + (A.a22 + B.a22) * C.a23 + (A.a23 + B.a23) * C.a33)) (b := (A.a21 * C.a13 + A.a22 * C.a23 + A.a23 * C.a33) + (B.a21 * C.a13 + B.a22 * C.a23 + B.a23 * C.a33)) [A.a21, A.a22, A.a23, B.a21, B.a22, B.a23, C.a13, C.a23, C.a33]
  · exact ring_eq (a := ((A.a31 + B.a31) * C.a11 + (A.a32 + B.a32) * C.a21 + (A.a33 + B.a33) * C.a31)) (b := (A.a31 * C.a11 + A.a32 * C.a21 + A.a33 * C.a31) + (B.a31 * C.a11 + B.a32 * C.a21 + B.a33 * C.a31)) [A.a31, A.a32, A.a33, B.a31, B.a32, B.a33, C.a11, C.a21, C.a31]
  · exact ring_eq (a := ((A.a31 + B.a31) * C.a12 + (A.a32 + B.a32) * C.a22 + (A.a33 + B.a33) * C.a32)) (b := (A.a31 * C.a12 + A.a32 * C.a22 + A.a33 * C.a32) + (B.a31 * C.a12 + B.a32 * C.a22 + B.a33 * C.a32)) [A.a31, A.a32, A.a33, B.a31, B.a32, B.a33, C.a12, C.a22, C.a32]
  · exact ring_eq (a := ((A.a31 + B.a31) * C.a13 + (A.a32 + B.a32) * C.a23 + (A.a33 + B.a33) * C.a33)) (b := (A.a31 * C.a13 + A.a32 * C.a23 + A.a33 * C.a33) + (B.a31 * C.a13 + B.a32 * C.a23 + B.a33 * C.a33)) [A.a31, A.a32, A.a33, B.a31, B.a32, B.a33, C.a13, C.a23, C.a33]

theorem M3.one_mul' (A : M3 K) : M3.one.mul A = A := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact ring_eq (a := (1 * A.a11 + 0 * A.a21 + 0 * A.a31)) (b := A.a11) [A.a11, A.a21, A.a31]
  · exact ring_eq (a := (1 * A.a12 + 0 * A.a22 + 0 * A.a32)) (b := A.a12) [A.a12, A.a22, A.a32]
  · exact ring_eq (a := (1 * A.a13 + 0 * A.a23 + 0 * A.a33)) (b := A.a13) [A.a13, A.a23, A.a33]
  · exact ring_eq (a := (0 * A.a11 + 1 * A.a21 + 0 * A.a31)) (b := A.a21) [A.a11, A.a21, A.a31]
  · exact ring_eq (a := (0 * A.a12 + 1 * A.a22 + 0 * A.a32)) (b := A.a22) [A.a12, A.a22, A.a32]
  · exact ring_eq (a := (0 * A.a13 + 1 * A.a23 + 0 * A.a33)) (b := A.a23) [A.a13, A.a23, A.a33]
  · exact ring_eq (a := (0 * A.a11 + 0 * A.a21 + 1 * A.a31)) (b := A.a31) [A.a11, A.a21, A.a31]
  · exact ring_eq (a := (0 * A.a12 + 0 * A.a22 + 1 * A.a32)) (b := A.a32) [A.a12, A.a22, A.a32]
  · exact ring_eq (a := (0 * A.a13 + 0 * A.a23 + 1 * A.a33)) (b := A.a33) [A.a13, A.a23, A.a33]

theorem M3.mul_one'' (A : M3 K) : A.mul M3.one = A := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact ring_eq (a := (A.a11 * 1 + A.a12 * 0 + A.a13 * 0)) (b := A.a11) [A.a11, A.a12, A.a13]
  · exact ring_eq (a := (A.a11 * 0 + A.a12 * 1 + A.a13 * 0)) (b := A.a12) [A.a11, A.a12, A.a13]
  · exact ring_eq (a := (A.a11 * 0 + A.a12 * 0 + A.a13 * 1)) (b := A.a13) [A.a11, A.a12, A.a13]
  · exact ring_eq (a := (A.a21 * 1 + A.a22 * 0 + A.a23 * 0)) (b := A.a21) [A.a21, A.a22, A.a23]
  · exact ring_eq (a := (A.a21 * 0 + A.a22 * 1 + A.a23 * 0)) (b := A.a22) [A.a21, A.a22, A.a23]
  · exact ring_eq (a := (A.a21 * 0 + A.a22 * 0 + A.a23 * 1)) (b := A.a23) [A.a21, A.a22, A.a23]
  · exact ring_eq (a := (A.a31 * 1 + A.a32 * 0 + A.a33 * 0)) (b := A.a31) [A.a31, A.a32, A.a33]
  · exact ring_eq (a := (A.a31 * 0 + A.a32 * 1 + A.a33 * 0)) (b := A.a32) [A.a31, A.a32, A.a33]
  · exact ring_eq (a := (A.a31 * 0 + A.a32 * 0 + A.a33 * 1)) (b := A.a33) [A.a31, A.a32, A.a33]

/-- Three by three matrices over a commutative ring form an associative ring. -/
instance instNRingM3 : NRing (M3 K) where
  add := M3.add
  mul := M3.mul
  neg := M3.neg
  sub := M3.sub
  zero := M3.zero
  one := M3.one
  add_assoc _ _ _ := M3.ext' (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _)
    (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _)
  add_comm _ _ := M3.ext' (add_comm _ _) (add_comm _ _) (add_comm _ _) (add_comm _ _) (add_comm _ _)
    (add_comm _ _) (add_comm _ _) (add_comm _ _) (add_comm _ _)
  zero_add _ := M3.ext' (zero_add _) (zero_add _) (zero_add _) (zero_add _) (zero_add _) (zero_add _)
    (zero_add _) (zero_add _) (zero_add _)
  add_neg _ := M3.ext' (add_neg _) (add_neg _) (add_neg _) (add_neg _) (add_neg _) (add_neg _)
    (add_neg _) (add_neg _) (add_neg _)
  sub_eq _ _ := M3.ext' (sub_eq _ _) (sub_eq _ _) (sub_eq _ _) (sub_eq _ _) (sub_eq _ _) (sub_eq _ _)
    (sub_eq _ _) (sub_eq _ _) (sub_eq _ _)
  mul_assoc := M3.mul_assoc'
  one_mul := M3.one_mul'
  mul_one := M3.mul_one''
  mul_add := M3.mul_add'
  add_mul := M3.add_mul''

/-- Multiplying a row by an orthogonal matrix keeps its length. -/
theorem row_isometry {p11 p12 p13 p21 p22 p23 p31 p32 p33 : K}
    (h : (⟨p11, p12, p13, p21, p22, p23, p31, p32, p33⟩ : M3 K).mul
      (⟨p11, p12, p13, p21, p22, p23, p31, p32, p33⟩ : M3 K).tr = M3.one) (x y z : K) :
    (x * p11 + y * p21 + z * p31) * (x * p11 + y * p21 + z * p31)
      + (x * p12 + y * p22 + z * p32) * (x * p12 + y * p22 + z * p32)
      + (x * p13 + y * p23 + z * p33) * (x * p13 + y * p23 + z * p33) = x * x + y * y + z * z := by
  have h11 : p11 * p11 + p12 * p12 + p13 * p13 = 1 := congrArg M3.a11 h
  have h22 : p21 * p21 + p22 * p22 + p23 * p23 = 1 := congrArg M3.a22 h
  have h33 : p31 * p31 + p32 * p32 + p33 * p33 = 1 := congrArg M3.a33 h
  have h12 : p11 * p21 + p12 * p22 + p13 * p23 = 0 := congrArg M3.a12 h
  have h13 : p11 * p31 + p12 * p32 + p13 * p33 = 0 := congrArg M3.a13 h
  have h23 : p21 * p31 + p22 * p32 + p23 * p33 = 0 := congrArg M3.a23 h
  exact cert [p11, p12, p13, p21, p22, p23, p31, p32, p33, x, y, z]
    ((fun x y z : Ex => (x * X 0 + y * X 3 + z * X 6) * (x * X 0 + y * X 3 + z * X 6)
      + (x * X 1 + y * X 4 + z * X 7) * (x * X 1 + y * X 4 + z * X 7)
      + (x * X 2 + y * X 5 + z * X 8) * (x * X 2 + y * X 5 + z * X 8)) (X 9) (X 10) (X 11))
    (X 9 * X 9 + X 10 * X 10 + X 11 * X 11)
    [(X 9 * X 9, X 0 * X 0 + X 1 * X 1 + X 2 * X 2, 1), (X 10 * X 10, X 3 * X 3 + X 4 * X 4 + X 5 * X 5, 1),
      (X 11 * X 11, X 6 * X 6 + X 7 * X 7 + X 8 * X 8, 1),
      (2 * X 9 * X 10, X 0 * X 3 + X 1 * X 4 + X 2 * X 5, 0),
      (2 * X 9 * X 11, X 0 * X 6 + X 1 * X 7 + X 2 * X 8, 0),
      (2 * X 10 * X 11, X 3 * X 6 + X 4 * X 7 + X 5 * X 8, 0)] ⟨h11, h22, h33, h12, h13, h23, trivial⟩

theorem M3.normSq_mul_right (M p : M3 K) (h : p.mul p.tr = M3.one) : (M.mul p).normSq = M.normSq := by
  cases p with
  | mk p11 p12 p13 p21 p22 p23 p31 p32 p33 =>
    have k := row_isometry h
    show _ + _ + _ = _ + _ + _
    exact congr (congrArg _ (congr (congrArg _ (k M.a11 M.a12 M.a13)) (k M.a21 M.a22 M.a23)))
      (k M.a31 M.a32 M.a33)

theorem M3.normSq_tr (M : M3 K) : M.tr.normSq = M.normSq :=
  ring_eq (a := M.a11 * M.a11 + M.a21 * M.a21 + M.a31 * M.a31 + (M.a12 * M.a12 + M.a22 * M.a22 + M.a32 * M.a32)
    + (M.a13 * M.a13 + M.a23 * M.a23 + M.a33 * M.a33)) (b := M.a11 * M.a11 + M.a12 * M.a12 + M.a13 * M.a13
    + (M.a21 * M.a21 + M.a22 * M.a22 + M.a23 * M.a23) + (M.a31 * M.a31 + M.a32 * M.a32 + M.a33 * M.a33))
    [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]

theorem M3.tr_mul (A B : M3 K) : (A.mul B).tr = B.tr.mul A.tr := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact ring_eq (a := (A.a11 * B.a11 + A.a12 * B.a21 + A.a13 * B.a31)) (b := (B.a11 * A.a11 + B.a21 * A.a12 + B.a31 * A.a13)) [A.a11, A.a12, A.a13, B.a11, B.a21, B.a31]
  · exact ring_eq (a := (A.a21 * B.a11 + A.a22 * B.a21 + A.a23 * B.a31)) (b := (B.a11 * A.a21 + B.a21 * A.a22 + B.a31 * A.a23)) [A.a21, A.a22, A.a23, B.a11, B.a21, B.a31]
  · exact ring_eq (a := (A.a31 * B.a11 + A.a32 * B.a21 + A.a33 * B.a31)) (b := (B.a11 * A.a31 + B.a21 * A.a32 + B.a31 * A.a33)) [A.a31, A.a32, A.a33, B.a11, B.a21, B.a31]
  · exact ring_eq (a := (A.a11 * B.a12 + A.a12 * B.a22 + A.a13 * B.a32)) (b := (B.a12 * A.a11 + B.a22 * A.a12 + B.a32 * A.a13)) [A.a11, A.a12, A.a13, B.a12, B.a22, B.a32]
  · exact ring_eq (a := (A.a21 * B.a12 + A.a22 * B.a22 + A.a23 * B.a32)) (b := (B.a12 * A.a21 + B.a22 * A.a22 + B.a32 * A.a23)) [A.a21, A.a22, A.a23, B.a12, B.a22, B.a32]
  · exact ring_eq (a := (A.a31 * B.a12 + A.a32 * B.a22 + A.a33 * B.a32)) (b := (B.a12 * A.a31 + B.a22 * A.a32 + B.a32 * A.a33)) [A.a31, A.a32, A.a33, B.a12, B.a22, B.a32]
  · exact ring_eq (a := (A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33)) (b := (B.a13 * A.a11 + B.a23 * A.a12 + B.a33 * A.a13)) [A.a11, A.a12, A.a13, B.a13, B.a23, B.a33]
  · exact ring_eq (a := (A.a21 * B.a13 + A.a22 * B.a23 + A.a23 * B.a33)) (b := (B.a13 * A.a21 + B.a23 * A.a22 + B.a33 * A.a23)) [A.a21, A.a22, A.a23, B.a13, B.a23, B.a33]
  · exact ring_eq (a := (A.a31 * B.a13 + A.a32 * B.a23 + A.a33 * B.a33)) (b := (B.a13 * A.a31 + B.a23 * A.a32 + B.a33 * A.a33)) [A.a31, A.a32, A.a33, B.a13, B.a23, B.a33]

/-- Orthogonal conjugation keeps the Frobenius norm. -/
theorem M3.normSq_conj (M p : M3 K) (h : p.mul p.tr = M3.one) :
    ((p.tr.mul M).mul p).normSq = M.normSq := by
  rw [M3.normSq_mul_right _ p h, ← M3.normSq_tr, M3.tr_mul]
  show (M.tr.mul p).normSq = _
  rw [M3.normSq_mul_right _ _ h, M3.normSq_tr]

theorem M3.normSq_sub_comm (A B : M3 K) : (A.sub B).normSq = (B.sub A).normSq :=
  cert [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13, B.a21, B.a22, B.a23,
      B.a31, B.a32, B.a33]
    ((⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ : M3 Ex).sub
      ⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩).normSq
    ((⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩ : M3 Ex).sub
      ⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩).normSq [] trivial

variable {c s P Q : K}

/-- The displacement of `diag(1, 1, -2)` by `Ad a`, an exact multiple of `c^2 s^2`. -/
theorem displace_A (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    ((((rotA c s P Q).mul hMat).mul (rotA c s P Q).tr).sub hMat).normSq = 72 * (c * c) * (s * s) :=
  cert [c, s, P, Q]
    ((((rotA (X 0) (X 1) (X 2) (X 3)).mul hMat).mul (rotA (X 0) (X 1) (X 2) (X 3)).tr).sub hMat).normSq
    (72 * (X 0 * X 0) * (X 1 * X 1))
    [(pk 4 [0xc0006, 0x240024, 0xc0004, 0x240042, 0x180022, 0xd0002, 0xc0060, 0xc0040, 0xd0020,
        0xd0000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x300026, 0x480244, 0x482044, 0x480044, 0x300462, 0x602262, 0x300262, 0x304062,
        0x302062, 0x300062, 0x600022, 0xc0680, 0x242480, 0xc0480, 0x244280, 0x182280, 0xc0280,
        0xc6080, 0xc4080, 0xc2080, 0xc0080, 0x190240, 0x192040, 0x190040], X 2 * X 2 + X 3 * X 3,
        1)]
    ⟨h1, h2, trivial⟩

theorem rotA_orth (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    (rotA c s P Q).tr.mul (rotA c s P Q) = M3.one := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a11 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a12 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a13 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a21 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a22 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a23 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a31 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a32 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotA (X 0) (X 1) (X 2) (X 3)).tr.mul (rotA (X 0) (X 1) (X 2) (X 3))).a33 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩

/-- The displacement of `diag(1, 1, -2)` by `Ad b`, an exact multiple of `c^2 s^2`. -/
theorem displace_B (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    ((((rotB c s P Q).mul hMat).mul (rotB c s P Q).tr).sub hMat).normSq = 72 * (c * c) * (s * s) :=
  cert [c, s, P, Q]
    ((((rotB (X 0) (X 1) (X 2) (X 3)).mul hMat).mul (rotB (X 0) (X 1) (X 2) (X 3)).tr).sub hMat).normSq
    (72 * (X 0 * X 0) * (X 1 * X 1))
    [(pk 4 [0xc0006, 0x240024, 0xc0004, 0x240042, 0x180022, 0xd0002, 0xc0060, 0xc0040, 0xd0020,
        0xd0000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x300026, 0x480244, 0x482044, 0x480044, 0x300462, 0x602262, 0x300262, 0x304062,
        0x302062, 0x300062, 0x600022, 0xc0680, 0x242480, 0xc0480, 0x244280, 0x182280, 0xc0280,
        0xc6080, 0xc4080, 0xc2080, 0xc0080, 0x190240, 0x192040, 0x190040], X 2 * X 2 + X 3 * X 3,
        1)]
    ⟨h1, h2, trivial⟩

theorem rotB_orth (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    (rotB c s P Q).tr.mul (rotB c s P Q) = M3.one := by
  refine M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a11 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a12 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a13 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a21 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a22 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a23 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a31 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a32 0
      [(0, X 1 * X 1 + X 0 * X 0, 1),
      (0, X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩
  · exact cert [c, s, P, Q] ((rotB (X 0) (X 1) (X 2) (X 3)).tr.mul (rotB (X 0) (X 1) (X 2) (X 3))).a33 1
      [(pk 4 [0x20002, 0x20020, 0x20000], X 1 * X 1 + X 0 * X 0, 1),
      (pk 4 [0x40022, 0x20240, 0x22040, 0x20040], X 2 * X 2 + X 3 * X 3, 1)] ⟨h1, h2, trivial⟩

/-- Transposed first half of the gate, applied to a matrix `z` and conjugated by the gauge `p`. -/
def adjointU (a b p z : M3 K) : M3 K :=
  (p.tr.mul ((((b.mul a.tr).mul b.tr).mul z).mul ((b.mul a).mul b.tr) |>.sub
    (((a.tr.mul b.tr).mul z).mul (b.mul a)))).mul p

/-- Transposed second half of the gate, applied to a matrix `z` and conjugated by the gauge `q`. -/
def adjointV (a b q z : M3 K) : M3 K :=
  (q.tr.mul ((((a.tr.mul b.tr).mul z).mul (b.mul a)).sub ((b.tr.mul z).mul b))).mul q

/-- The dual vector `diag(1, 1, -2)` transported by `Ad(b a)`. -/
def transported (a b : M3 K) : M3 K := (((b.mul a).mul hMat).mul a.tr).mul b.tr

/-- **Exact displacement.** Both transposed halves send the transported vector to norm squared
`72 c^2 s^2`, for every orthogonal gauge. The vector itself has norm squared six. -/
theorem transported_norms (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) (p q : M3 K)
    (hp : p.mul p.tr = M3.one) (hq : q.mul q.tr = M3.one) :
    (adjointU (rotA c s P Q) (rotB c s P Q) p (transported (rotA c s P Q) (rotB c s P Q))).normSq
        = 72 * (c * c) * (s * s) ∧
      (adjointV (rotA c s P Q) (rotB c s P Q) q (transported (rotA c s P Q) (rotB c s P Q))).normSq
        = 72 * (c * c) * (s * s) := by
  have oa := rotA_orth (P := P) (Q := Q) h1 h2
  have ob := rotB_orth (P := P) (Q := Q) h1 h2
  constructor
  · have e : adjointU (rotA c s P Q) (rotB c s P Q) p (transported (rotA c s P Q) (rotB c s P Q))
        = (p.tr.mul ((((rotB c s P Q).mul hMat).mul (rotB c s P Q).tr).sub hMat)).mul p :=
      NRing.transport_first (R := M3 K) _ _ _ _ p p.tr hMat oa ob
    rw [e, M3.normSq_conj _ p hp, displace_B h1 h2]
  · have e : adjointV (rotA c s P Q) (rotB c s P Q) q (transported (rotA c s P Q) (rotB c s P Q))
        = (q.tr.mul ((hMat : M3 K).sub (((rotA c s P Q).mul hMat).mul (rotA c s P Q).tr))).mul q :=
      NRing.transport_second (R := M3 K) _ _ _ _ q q.tr hMat oa ob
    rw [e, M3.normSq_conj _ q hq, M3.normSq_sub_comm, displace_A h1 h2]
end

section
variable {K : Type u} [ORing K] {s P Q : K}

/-- **Exact failure at `c = 1/8`.** Each half has relative squared norm `189/1024`, the sum is `189/512`,
and it is below one. The parameter `e` is the element `1/8`. -/
theorem su3_pointwise_failure {e : K} (he : 8 * e = 1) (h1 : s * s + e * e = 1) (h2 : P * P + Q * Q = 1)
    (p q : M3 K) (hp : p.mul p.tr = M3.one) (hq : q.mul q.tr = M3.one) :
    1024 * (adjointU (rotA e s P Q) (rotB e s P Q) p (transported (rotA e s P Q) (rotB e s P Q))).normSq
        = 189 * (hMat : M3 K).normSq ∧
      1024 * (adjointV (rotA e s P Q) (rotB e s P Q) q (transported (rotA e s P Q) (rotB e s P Q))).normSq
        = 189 * (hMat : M3 K).normSq ∧
      512 * ((adjointU (rotA e s P Q) (rotB e s P Q) p (transported (rotA e s P Q) (rotB e s P Q))).normSq
        + (adjointV (rotA e s P Q) (rotB e s P Q) q (transported (rotA e s P Q) (rotB e s P Q))).normSq)
        = 189 * (hMat : M3 K).normSq ∧
      (189 : K) < 512 := by
  have t := transported_norms (P := P) (Q := Q) h1 h2 p q hp hq
  have hv : 1024 * (72 * (e * e) * (s * s)) = 189 * (6 : K) :=
    lcx2 [e, s] (1024 * 72 * (X 0 * X 0)) 
      (1152 * (8 * X 0 + 1) - 18 * (8 * X 0 + 1) * (8 * X 0 * (8 * X 0) + 1)) h1 he
  rw [t.1, t.2, hMat_normSq]
  refine ⟨hv, hv, ?_, lt_shift [] (lit_pos 323)⟩
  exact lc1 [e, s] 1 hv
end
end HigherRankBarrington
