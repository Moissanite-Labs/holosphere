import HigherRankBarrington.IntPoly
/-
Exact arithmetic in `Z[x] / (x^4 - p x^2 - q)` and matrices given as lists of rows, for the explicit
refresh-depth and rank certificates.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing

/-- Elements `c0 + c1 x + c2 x^2 + c3 x^3` with `x^4 = p x^2 + q`. -/
structure QE (p q : Int) where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int

theorem QE.ext' {p q : Int} {a b : QE p q} (h0 : a.c0 = b.c0) (h1 : a.c1 = b.c1) (h2 : a.c2 = b.c2)
    (h3 : a.c3 = b.c3) : a = b := by
  cases a; cases b; cases h0; cases h1; cases h2; cases h3; rfl

namespace QE
variable {p q : Int}

/-- Product reduced by `x^4 = p x^2 + q`. -/
def mul (a b : QE p q) : QE p q :=
  let d4 := a.c1 * b.c3 + a.c2 * b.c2 + a.c3 * b.c1
  let d5 := a.c2 * b.c3 + a.c3 * b.c2
  let d6 := a.c3 * b.c3
  ⟨a.c0 * b.c0 + q * (d4 + p * d6), a.c0 * b.c1 + a.c1 * b.c0 + q * d5,
    a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 + (p * (d4 + p * d6) + q * d6),
    a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0 + p * d5⟩

/-- Commutative ring structure. -/
instance instCRingQE : CRing (QE p q) where
  add a b := ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩
  mul := mul
  neg a := ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩
  sub a b := ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩
  nat n := ⟨nat n, nat 0, nat 0, nat 0⟩
  add_assoc _ _ _ := QE.ext' (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _) (add_assoc _ _ _)
  add_comm _ _ := QE.ext' (add_comm _ _) (add_comm _ _) (add_comm _ _) (add_comm _ _)
  mul_assoc a b c := QE.ext'
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] ((X 0 *
      X 4 + X 13 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7))) * X 8 + X 13 *
      (((X 0 * X 5 + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) * X 11 + (X 0 * X 6 + X 1 * X 5
      + X 2 * X 4 + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7)) + X 13 *
      (X 3 * X 7))) * X 10 + (X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12 * (X 2 * X 7 +
      X 3 * X 6)) * X 9) + X 12 * ((X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12 * (X 2 *
      X 7 + X 3 * X 6)) * X 11))) (X 0 * (X 4 * X 8 + X 13 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X
      9) + X 12 * (X 7 * X 11))) + X 13 * ((X 1 * (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 * X
      8 + X 12 * (X 6 * X 11 + X 7 * X 10)) + X 2 * (X 4 * X 10 + X 5 * X 9 + X 6 * X 8 + (X 12 *
      ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11)) + X 13 * (X 7 * X 11))) + X 3
      * (X 4 * X 9 + X 5 * X 8 + X 13 * (X 6 * X 11 + X 7 * X 10))) + X 12 * (X 3 * (X 4 * X 11 +
      X 5 * X 10 + X 6 * X 9 + X 7 * X 8 + X 12 * (X 6 * X 11 + X 7 * X 10))))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] ((X 0 *
      X 4 + X 13 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7))) * X 9 + (X 0 * X 5
      + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) * X 8 + X 13 * ((X 0 * X 6 + X 1 * X 5 + X 2
      * X 4 + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7)) + X 13 * (X 3 *
      X 7))) * X 11 + (X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12 * (X 2 * X 7 + X 3 *
      X 6)) * X 10)) (X 0 * (X 4 * X 9 + X 5 * X 8 + X 13 * (X 6 * X 11 + X 7 * X 10)) + X 1 * (X
      4 * X 8 + X 13 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11))) + X 13 * (X
      2 * (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 * X 8 + X 12 * (X 6 * X 11 + X 7 * X 10)) +
      X 3 * (X 4 * X 10 + X 5 * X 9 + X 6 * X 8 + (X 12 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9)
      + X 12 * (X 7 * X 11)) + X 13 * (X 7 * X 11))))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] ((X 0 *
      X 4 + X 13 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7))) * X 10 + (X 0 * X
      5 + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) * X 9 + (X 0 * X 6 + X 1 * X 5 + X 2 * X 4
      + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7)) + X 13 * (X 3 * X 7)))
      * X 8 + (X 12 * (((X 0 * X 5 + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) * X 11 + (X 0 *
      X 6 + X 1 * X 5 + X 2 * X 4 + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 *
      X 7)) + X 13 * (X 3 * X 7))) * X 10 + (X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12
      * (X 2 * X 7 + X 3 * X 6)) * X 9) + X 12 * ((X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4
      + X 12 * (X 2 * X 7 + X 3 * X 6)) * X 11)) + X 13 * ((X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X
      3 * X 4 + X 12 * (X 2 * X 7 + X 3 * X 6)) * X 11))) (X 0 * (X 4 * X 10 + X 5 * X 9 + X 6 *
      X 8 + (X 12 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11)) + X 13 * (X 7 *
      X 11))) + X 1 * (X 4 * X 9 + X 5 * X 8 + X 13 * (X 6 * X 11 + X 7 * X 10)) + X 2 * (X 4 * X
      8 + X 13 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11))) + (X 12 * ((X 1 *
      (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 * X 8 + X 12 * (X 6 * X 11 + X 7 * X 10)) + X 2
      * (X 4 * X 10 + X 5 * X 9 + X 6 * X 8 + (X 12 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X
      12 * (X 7 * X 11)) + X 13 * (X 7 * X 11))) + X 3 * (X 4 * X 9 + X 5 * X 8 + X 13 * (X 6 * X
      11 + X 7 * X 10))) + X 12 * (X 3 * (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 * X 8 + X 12
      * (X 6 * X 11 + X 7 * X 10)))) + X 13 * (X 3 * (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 *
      X 8 + X 12 * (X 6 * X 11 + X 7 * X 10))))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] ((X 0 *
      X 4 + X 13 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7))) * X 11 + (X 0 * X
      5 + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) * X 10 + (X 0 * X 6 + X 1 * X 5 + X 2 * X 4
      + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 * (X 3 * X 7)) + X 13 * (X 3 * X 7)))
      * X 9 + (X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12 * (X 2 * X 7 + X 3 * X 6)) *
      X 8 + X 12 * ((X 0 * X 6 + X 1 * X 5 + X 2 * X 4 + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 *
      X 5) + X 12 * (X 3 * X 7)) + X 13 * (X 3 * X 7))) * X 11 + (X 0 * X 7 + X 1 * X 6 + X 2 * X
      5 + X 3 * X 4 + X 12 * (X 2 * X 7 + X 3 * X 6)) * X 10)) (X 0 * (X 4 * X 11 + X 5 * X 10 +
      X 6 * X 9 + X 7 * X 8 + X 12 * (X 6 * X 11 + X 7 * X 10)) + X 1 * (X 4 * X 10 + X 5 * X 9 +
      X 6 * X 8 + (X 12 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11)) + X 13 *
      (X 7 * X 11))) + X 2 * (X 4 * X 9 + X 5 * X 8 + X 13 * (X 6 * X 11 + X 7 * X 10)) + X 3 *
      (X 4 * X 8 + X 13 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X 9) + X 12 * (X 7 * X 11))) + X 12 *
      (X 2 * (X 4 * X 11 + X 5 * X 10 + X 6 * X 9 + X 7 * X 8 + X 12 * (X 6 * X 11 + X 7 * X 10))
      + X 3 * (X 4 * X 10 + X 5 * X 9 + X 6 * X 8 + (X 12 * ((X 5 * X 11 + X 6 * X 10 + X 7 * X
      9) + X 12 * (X 7 * X 11)) + X 13 * (X 7 * X 11))))) [] trivial)
  mul_comm a b := QE.ext'
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, p, q] (X 0 * X 4 + X 9 * ((X 1 * X 7 +
      X 2 * X 6 + X 3 * X 5) + X 8 * (X 3 * X 7))) (X 4 * X 0 + X 9 * ((X 5 * X 3 + X 6 * X 2 + X
      7 * X 1) + X 8 * (X 7 * X 3))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, p, q] (X 0 * X 5 + X 1 * X 4 + X 9 *
      (X 2 * X 7 + X 3 * X 6)) (X 4 * X 1 + X 5 * X 0 + X 9 * (X 6 * X 3 + X 7 * X 2)) []
      trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, p, q] (X 0 * X 6 + X 1 * X 5 + X 2 * X
      4 + (X 8 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 8 * (X 3 * X 7)) + X 9 * (X 3 * X 7)))
      (X 4 * X 2 + X 5 * X 1 + X 6 * X 0 + (X 8 * ((X 5 * X 3 + X 6 * X 2 + X 7 * X 1) + X 8 * (X
      7 * X 3)) + X 9 * (X 7 * X 3))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, p, q] (X 0 * X 7 + X 1 * X 6 + X 2 * X
      5 + X 3 * X 4 + X 8 * (X 2 * X 7 + X 3 * X 6)) (X 4 * X 3 + X 5 * X 2 + X 6 * X 1 + X 7 * X
      0 + X 8 * (X 6 * X 3 + X 7 * X 2)) [] trivial)
  mul_add a b c := QE.ext'
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] (X 0 *
      (X 4 + X 8) + X 13 * ((X 1 * (X 7 + X 11) + X 2 * (X 6 + X 10) + X 3 * (X 5 + X 9)) + X 12
      * (X 3 * (X 7 + X 11)))) ((X 0 * X 4 + X 13 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) + X 12 *
      (X 3 * X 7))) + (X 0 * X 8 + X 13 * ((X 1 * X 11 + X 2 * X 10 + X 3 * X 9) + X 12 * (X 3 *
      X 11)))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] (X 0 *
      (X 5 + X 9) + X 1 * (X 4 + X 8) + X 13 * (X 2 * (X 7 + X 11) + X 3 * (X 6 + X 10))) ((X 0 *
      X 5 + X 1 * X 4 + X 13 * (X 2 * X 7 + X 3 * X 6)) + (X 0 * X 9 + X 1 * X 8 + X 13 * (X 2 *
      X 11 + X 3 * X 10))) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] (X 0 *
      (X 6 + X 10) + X 1 * (X 5 + X 9) + X 2 * (X 4 + X 8) + (X 12 * ((X 1 * (X 7 + X 11) + X 2 *
      (X 6 + X 10) + X 3 * (X 5 + X 9)) + X 12 * (X 3 * (X 7 + X 11))) + X 13 * (X 3 * (X 7 + X
      11)))) ((X 0 * X 6 + X 1 * X 5 + X 2 * X 4 + (X 12 * ((X 1 * X 7 + X 2 * X 6 + X 3 * X 5) +
      X 12 * (X 3 * X 7)) + X 13 * (X 3 * X 7))) + (X 0 * X 10 + X 1 * X 9 + X 2 * X 8 + (X 12 *
      ((X 1 * X 11 + X 2 * X 10 + X 3 * X 9) + X 12 * (X 3 * X 11)) + X 13 * (X 3 * X 11)))) []
      trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, b.c0, b.c1, b.c2, b.c3, c.c0, c.c1, c.c2, c.c3, p, q] (X 0 *
      (X 7 + X 11) + X 1 * (X 6 + X 10) + X 2 * (X 5 + X 9) + X 3 * (X 4 + X 8) + X 12 * (X 2 *
      (X 7 + X 11) + X 3 * (X 6 + X 10))) ((X 0 * X 7 + X 1 * X 6 + X 2 * X 5 + X 3 * X 4 + X 12
      * (X 2 * X 7 + X 3 * X 6)) + (X 0 * X 11 + X 1 * X 10 + X 2 * X 9 + X 3 * X 8 + X 12 * (X 2
      * X 11 + X 3 * X 10))) [] trivial)
  zero_mul a := QE.ext'
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (0 * X 0 + X 5 * ((0 * X 3 + 0 * X 2 + 0 * X 1) + X 4 *
      (0 * X 3))) 0 [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (0 * X 1 + 0 * X 0 + X 5 * (0 * X 3 + 0 * X 2)) 0 []
      trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (0 * X 2 + 0 * X 1 + 0 * X 0 + (X 4 * ((0 * X 3 + 0 * X
      2 + 0 * X 1) + X 4 * (0 * X 3)) + X 5 * (0 * X 3))) 0 [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (0 * X 3 + 0 * X 2 + 0 * X 1 + 0 * X 0 + X 4 * (0 * X 3
      + 0 * X 2)) 0 [] trivial)
  one_mul a := QE.ext'
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (1 * X 0 + X 5 * ((0 * X 3 + 0 * X 2 + 0 * X 1) + X 4 *
      (0 * X 3))) (X 0) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (1 * X 1 + 0 * X 0 + X 5 * (0 * X 3 + 0 * X 2)) (X 1) []
      trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (1 * X 2 + 0 * X 1 + 0 * X 0 + (X 4 * ((0 * X 3 + 0 * X
      2 + 0 * X 1) + X 4 * (0 * X 3)) + X 5 * (0 * X 3))) (X 2) [] trivial)
    (cert [a.c0, a.c1, a.c2, a.c3, p, q] (1 * X 3 + 0 * X 2 + 0 * X 1 + 0 * X 0 + X 4 * (0 * X 3
      + 0 * X 2)) (X 3) [] trivial)
  zero_add _ := QE.ext' (zero_add _) (zero_add _) (zero_add _) (zero_add _)
  nat_succ n := QE.ext' (nat_succ n) (zero_add _).symm (zero_add _).symm (zero_add _).symm
  add_neg _ := QE.ext' (add_neg _) (add_neg _) (add_neg _) (add_neg _)
  sub_eq _ _ := QE.ext' (sub_eq _ _) (sub_eq _ _) (sub_eq _ _) (sub_eq _ _)

/-- Boolean equality. -/
def beq (a b : QE p q) : Bool :=
  decide (a.c0 = b.c0) && decide (a.c1 = b.c1) && decide (a.c2 = b.c2) && decide (a.c3 = b.c3)

theorem beq_iff (a b : QE p q) : beq a b = true ↔ a = b := by
  constructor
  · intro h
    have h1 := Bool.and_eq_true_iff.1 h
    have h2 := Bool.and_eq_true_iff.1 h1.1
    have h3 := Bool.and_eq_true_iff.1 h2.1
    exact QE.ext' (of_decide_eq_true h3.1) (of_decide_eq_true h3.2) (of_decide_eq_true h2.2)
      (of_decide_eq_true h1.2)
  · intro h
    rw [h]
    exact Bool.and_eq_true_iff.2 ⟨Bool.and_eq_true_iff.2 ⟨Bool.and_eq_true_iff.2
      ⟨decide_eq_true rfl, decide_eq_true rfl⟩, decide_eq_true rfl⟩, decide_eq_true rfl⟩

instance instDecEqQE : DecidableEq (QE p q) := fun a b =>
  decidable_of_iff' (beq a b = true) (beq_iff a b).symm
end QE

/-! ### Matrices as lists of rows -/
section
variable {R : Type u} [CRing R]

/-- Linear combination of rows. -/
def rowComb : List R → List (List R) → List R
  | r :: rs, b :: bs => match rs with
    | [] => b.map (r * ·)
    | _ :: _ => List.zipWith (· + ·) (b.map (r * ·)) (rowComb rs bs)
  | _, _ => []

/-- Matrix product. -/
def mmulL (A B : List (List R)) : List (List R) := A.map (rowComb · B)

/-- Entrywise sum and difference. -/
def maddL (A B : List (List R)) : List (List R) := List.zipWith (List.zipWith (· + ·)) A B
def msubL (A B : List (List R)) : List (List R) := List.zipWith (List.zipWith (· - ·)) A B

/-- Scalar multiple. -/
def msmulL (k : R) (A : List (List R)) : List (List R) := A.map (·.map (k * ·))

/-- Matrix of `X -> G X H^T` on row-major coordinates, the Kronecker product of `G` and `H`. -/
def kronL (G H : List (List R)) : List (List R) :=
  G.flatMap fun g => H.map fun h => g.flatMap fun x => h.map (x * ·)

/-- Identity matrix with the given diagonal entry. -/
def diagL (n : Nat) (k : R) : List (List R) :=
  (List.range n).map fun i => (List.range n).map fun j => cond (Nat.beq i j) k 0

/-- Transpose of a matrix with `n` columns. -/
def transL (n : Nat) (A : List (List R)) : List (List R) :=
  (List.range n).map fun j => A.map fun r => r.getD j 0

/-- Trace. -/
def traceL (A : List (List R)) : R :=
  (List.range A.length).foldr (fun i t => (A.getD i []).getD i 0 + t) 0

/-- Submatrix. -/
def subL (A : List (List R)) (rs cs : List Nat) : List (List R) :=
  rs.map fun r => cs.map fun c => (A.getD r []).getD c 0

/-- Determinant by expansion along the first row, `n` rows deep. -/
def detL : Nat → List (List R) → R
  | 0, _ => 1
  | n + 1, A => match A with
    | [] => 1
    | r :: rs => (List.range (n + 1)).foldr (fun j t =>
        r.getD j 0 * detL n (rs.map (·.eraseIdx j)) - t) 0

/-- `A` has rank exactly `r`: a nonzero multiple factors through dimension `r`, and some `r` by `r` minor is
nonzero. -/
def HasRank (A : List (List R)) (r : Nat) : Prop :=
  (∃ (N : R) (B C : List (List R)), N ≠ 0 ∧ C.length = r ∧ msmulL N A = mmulL B C) ∧
    ∃ rs cs : List Nat, rs.length = r ∧ cs.length = r ∧ detL r (subL A rs cs) ≠ 0
end
end HigherRankBarrington
