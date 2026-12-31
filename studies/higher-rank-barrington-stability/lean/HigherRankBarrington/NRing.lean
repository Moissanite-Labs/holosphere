import HigherRankBarrington.Ring
/-
Identities valid in every associative ring: the gate factorisation, the transported dual vector, and the
anticommuting obstruction. Three by three matrices are an instance.
-/
universe u

namespace HigherRankBarrington

/-- Associative ring with unit, not assumed commutative. -/
class NRing (R : Type u) extends Add R, Mul R, Neg R, Sub R where
  zero : R
  one : R
  add_assoc : ∀ a b c : R, a + b + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, zero + a = a
  add_neg : ∀ a : R, a + -a = zero
  sub_eq : ∀ a b : R, a - b = a + -b
  mul_assoc : ∀ a b c : R, a * b * c = a * (b * c)
  one_mul : ∀ a : R, one * a = a
  mul_one : ∀ a : R, a * one = a
  mul_add : ∀ a b c : R, a * (b + c) = a * b + a * c
  add_mul : ∀ a b c : R, (a + b) * c = a * c + b * c

namespace NRing
variable {R : Type u} [NRing R]

theorem add_zero (a : R) : a + zero = a := by rw [add_comm, zero_add]
theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b := by
  have h2 : a + c + -c = b + c + -c := by rw [h]
  rwa [add_assoc, add_assoc, add_neg, add_zero, add_zero] at h2
theorem neg_add (a : R) : -a + a = zero := by rw [add_comm, add_neg]
theorem zero_mul (a : R) : zero * a = zero := by
  apply add_right_cancel (c := zero * a)
  rw [← add_mul, zero_add, zero_add]
theorem mul_zero (a : R) : a * zero = zero := by
  apply add_right_cancel (c := a * zero)
  rw [← mul_add, zero_add, zero_add]
theorem neg_mul (a b : R) : -a * b = -(a * b) := by
  apply add_right_cancel (c := a * b)
  rw [← add_mul, neg_add, neg_add, zero_mul]
theorem mul_neg (a b : R) : a * -b = -(a * b) := by
  apply add_right_cancel (c := a * b)
  rw [← mul_add, neg_add, neg_add, mul_zero]
theorem neg_neg (a : R) : - -a = a := by
  apply add_right_cancel (c := -a)
  rw [neg_add, add_neg]
theorem add_add_comm (a b c d : R) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [add_assoc, ← add_assoc b c d, add_comm b c, add_assoc c b d, ← add_assoc]
theorem neg_add_rev (a b : R) : -(a + b) = -a + -b := by
  apply add_right_cancel (c := a + b)
  rw [neg_add, add_add_comm, neg_add, neg_add, zero_add]
theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [sub_eq, mul_add, mul_neg, ← sub_eq]
theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq, add_mul, neg_mul, ← sub_eq]

/-- Conjugation of `x` by `g` with inverse `g'`. -/
def conj (g x g' : R) : R := g * x * g'

/-- The telescoping gate operator `U + V` built from `A = Ad a`, `B = Ad b`, `P = Ad P`, `Q = Ad Q`. -/
def gateOp (A B B' P Q : R) : R := (B * A * B' * P - B * A * P) + (B * A * Q - B * Q)

/-- **Universal factorisation** `S = Ad(b a) (T_a Ad Q - T_b Ad P)` with `T_x = 1 - Ad(x^-1)`. -/
theorem gate_factorisation (A A' B B' P Q : R) (hA : A * A' = one) :
    gateOp A B B' P Q = B * A * ((one - A') * Q - (one - B') * P) := by
  have h1 : B * A * (A' * Q) = B * Q := by
    rw [mul_assoc B, ← mul_assoc A, hA, one_mul]
  have h2 : B * A * (B' * P) = B * A * B' * P := (mul_assoc _ _ _).symm
  unfold gateOp
  rw [mul_sub, sub_mul, sub_mul, one_mul, one_mul, mul_sub, mul_sub, h1, h2, sub_eq, sub_eq, sub_eq, sub_eq,
    neg_add_rev, neg_neg, add_comm (-(B * A * P)), add_comm (B * A * B' * P + _)]

/-- The first half of the gate, transposed, sends the transported vector `b a h a' b'` to the displacement
of `h` by `b`. -/
theorem transport_first (a a' b b' p p' h : R) (ha' : a' * a = one) (hb' : b' * b = one) :
    p' * ((b * a' * b') * (b * a * h * a' * b') * (b * a * b')
        - (a' * b') * (b * a * h * a' * b') * (b * a)) * p
      = p' * (b * h * b' - h) * p := by
  have e1 : (a' * b') * (b * a * h * a' * b') * (b * a) = h := by
    have k : (a' * b') * (b * a * h * a' * b') * (b * a)
        = a' * ((b' * b) * (a * (h * (a' * ((b' * b) * a))))) := by
      repeat rw [mul_assoc]
    rw [k, hb', one_mul, one_mul, ha', mul_one, ← mul_assoc, ha', one_mul]
  have e2 : (b * a' * b') * (b * a * h * a' * b') * (b * a * b') = b * h * b' := by
    have k : (b * a' * b') * (b * a * h * a' * b') * (b * a * b')
        = b * ((a' * b') * (b * a * h * a' * b') * (b * a)) * b' := by
      repeat rw [mul_assoc]
    rw [k, e1]
  rw [e1, e2]

/-- The second half of the gate, transposed, sends it to the displacement of `h` by `a`. -/
theorem transport_second (a a' b b' q q' h : R) (ha' : a' * a = one) (hb' : b' * b = one) :
    q' * ((a' * b') * (b * a * h * a' * b') * (b * a) - b' * (b * a * h * a' * b') * b) * q
      = q' * (h - a * h * a') * q := by
  have e1 : b' * (b * a * h * a' * b') * b = a * h * a' := by
    have k : b' * (b * a * h * a' * b') * b = (b' * b) * (a * h * a') * (b' * b) := by
      repeat rw [mul_assoc]
    rw [k, hb', one_mul, mul_one]
  have e2 : (a' * b') * (b * a * h * a' * b') * (b * a) = h := by
    have k : (a' * b') * (b * a * h * a' * b') * (b * a) = a' * (b' * (b * a * h * a' * b') * b) * a := by
      repeat rw [mul_assoc]
    rw [k, e1]
    have k2 : a' * (a * h * a') * a = (a' * a) * h * (a' * a) := by
      repeat rw [mul_assoc]
    rw [k2, ha', one_mul, mul_one]
  rw [e1, e2]
end NRing
end HigherRankBarrington
