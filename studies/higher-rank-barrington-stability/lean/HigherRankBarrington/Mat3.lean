import HigherRankBarrington.IntPoly
/-
Three by three matrices and quaternion rotations over bare ring operations. The operations class
carries no laws, so the same definitions evaluate on ring elements and on reified expressions.
-/
universe u

namespace HigherRankBarrington

/-- Ring operations without laws. -/
class Ops (K : Type u) extends Add K, Mul K, Sub K, Neg K where
  num : Nat → K

instance (priority := low) opsOfCRing {K : Type u} [CRing K] : Ops K := ⟨CSemi.nat⟩
instance opsEx : Ops Ex := ⟨Ex.num⟩

/-- Three by three matrix, row by row. -/
structure M3 (K : Type u) where
  a11 : K
  a12 : K
  a13 : K
  a21 : K
  a22 : K
  a23 : K
  a31 : K
  a32 : K
  a33 : K

namespace M3
variable {K : Type u} [Ops K]
open Ops

/-- Matrix product. -/
def mul (A B : M3 K) : M3 K where
  a11 := A.a11 * B.a11 + A.a12 * B.a21 + A.a13 * B.a31
  a12 := A.a11 * B.a12 + A.a12 * B.a22 + A.a13 * B.a32
  a13 := A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33
  a21 := A.a21 * B.a11 + A.a22 * B.a21 + A.a23 * B.a31
  a22 := A.a21 * B.a12 + A.a22 * B.a22 + A.a23 * B.a32
  a23 := A.a21 * B.a13 + A.a22 * B.a23 + A.a23 * B.a33
  a31 := A.a31 * B.a11 + A.a32 * B.a21 + A.a33 * B.a31
  a32 := A.a31 * B.a12 + A.a32 * B.a22 + A.a33 * B.a32
  a33 := A.a31 * B.a13 + A.a32 * B.a23 + A.a33 * B.a33

/-- Entrywise sum. -/
def add (A B : M3 K) : M3 K :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a13 + B.a13, A.a21 + B.a21, A.a22 + B.a22, A.a23 + B.a23,
    A.a31 + B.a31, A.a32 + B.a32, A.a33 + B.a33⟩

/-- Entrywise difference. -/
def sub (A B : M3 K) : M3 K :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a13 - B.a13, A.a21 - B.a21, A.a22 - B.a22, A.a23 - B.a23,
    A.a31 - B.a31, A.a32 - B.a32, A.a33 - B.a33⟩

/-- Transpose. -/
def tr (A : M3 K) : M3 K := ⟨A.a11, A.a21, A.a31, A.a12, A.a22, A.a32, A.a13, A.a23, A.a33⟩

/-- Trace. -/
def trace (A : M3 K) : K := A.a11 + A.a22 + A.a33

/-- Sum of the principal two by two minors. -/
def second (A : M3 K) : K :=
  (A.a11 * A.a22 - A.a12 * A.a21) + (A.a11 * A.a33 - A.a13 * A.a31)
    + (A.a22 * A.a33 - A.a23 * A.a32)

/-- Determinant. -/
def det (A : M3 K) : K :=
  A.a11 * (A.a22 * A.a33 - A.a23 * A.a32) - A.a12 * (A.a21 * A.a33 - A.a23 * A.a31)
    + A.a13 * (A.a21 * A.a32 - A.a22 * A.a31)

/-- Sum of squares of the entries. -/
def normSq (A : M3 K) : K :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a13 * A.a13 + (A.a21 * A.a21 + A.a22 * A.a22 + A.a23 * A.a23)
    + (A.a31 * A.a31 + A.a32 * A.a32 + A.a33 * A.a33)

/-- Matrix with the given columns. -/
def cols (a b c : K × K × K) : M3 K :=
  ⟨a.1, b.1, c.1, a.2.1, b.2.1, c.2.1, a.2.2, b.2.2, c.2.2⟩
end M3

section
variable {K : Type u} [Ops K]
open Ops

/-- Cross product. -/
def cross (u v : K × K × K) : K × K × K :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1, u.2.2 * v.1 - u.1 * v.2.2, u.1 * v.2.1 - u.2.1 * v.1)

/-- Rotation `v -> q v q^-1` of a unit quaternion `q = w + x i + y j`. -/
def rotXY (w x y : K) : M3 K where
  a11 := w * w + x * x - y * y
  a12 := num 2 * (x * y)
  a13 := num 2 * (w * y)
  a21 := num 2 * (x * y)
  a22 := w * w + y * y - x * x
  a23 := -(num 2 * (w * x))
  a31 := -(num 2 * (w * y))
  a32 := num 2 * (w * x)
  a33 := w * w - x * x - y * y

/-- Rotation by the gauge angle with cosine `C` and sine `S`, fixing the third axis. -/
def rotZ (C S : K) : M3 K := ⟨C, -S, num 0, S, C, num 0, num 0, num 0, num 1⟩
end

/-- Column of a matrix. -/
def M3.c1 {K : Type u} (A : M3 K) : K × K × K := (A.a11, A.a21, A.a31)
/-- Column of a matrix. -/
def M3.c2 {K : Type u} (A : M3 K) : K × K × K := (A.a12, A.a22, A.a32)
/-- Column of a matrix. -/
def M3.c3 {K : Type u} (A : M3 K) : K × K × K := (A.a13, A.a23, A.a33)

/-! ### Evaluation of reified matrices -/
section
variable {K : Type u} [CRing K] (l : List K)

/-- Entrywise evaluation of a reified matrix. -/
def M3.ev (A : M3 Ex) : M3 K :=
  ⟨A.a11.ev l, A.a12.ev l, A.a13.ev l, A.a21.ev l, A.a22.ev l, A.a23.ev l, A.a31.ev l, A.a32.ev l,
    A.a33.ev l⟩

theorem M3.ev_mul (A B : M3 Ex) : (A.mul B).ev l = (A.ev l).mul (B.ev l) := rfl
theorem M3.ev_add (A B : M3 Ex) : (A.add B).ev l = (A.ev l).add (B.ev l) := rfl
theorem M3.ev_sub (A B : M3 Ex) : (A.sub B).ev l = (A.ev l).sub (B.ev l) := rfl
theorem M3.ev_tr (A : M3 Ex) : A.tr.ev l = (A.ev l).tr := rfl
end
end HigherRankBarrington
