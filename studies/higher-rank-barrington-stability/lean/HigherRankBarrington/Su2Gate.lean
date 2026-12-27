import HigherRankBarrington.Nilpotent3
/-
Theorem H2.1, algebra: the raw SU(2) gate built from quaternions, its closed forms, the determinant
law and the elimination that forces the degree-nine polynomial.

Half-angle data: `c, s` are the cosine and sine of half the rotation angle, `P, Q` those of half the
angle between the two axes `A = (P, Q, 0)`, `B = (P, -Q, 0)`, and `d = P^2 - Q^2` is their cosine.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section Raw
variable {K : Type u} [Ops K]
open Ops

/-- Cosine of the angle between the two axes. -/
def dAx (P Q : K) : K := P * P - Q * Q

/-- Rotation `Ad a` with axis `(P, Q, 0)`. -/
def rotA (c s P Q : K) : M3 K := rotXY c (s * P) (s * Q)

/-- Rotation `Ad b` with axis `(P, -Q, 0)`. -/
def rotB (c s P Q : K) : M3 K := rotXY c (s * P) (-(s * Q))

/-- Second coordinate of the axis of `g = [a, b]`. -/
def axY (c s P Q : K) : K := num 4 * (c * (s * s)) * (num 1 + dAx P Q) * Q

/-- Third coordinate of the axis of `g = [a, b]`. -/
def axZ (c s P Q : K) : K := num 4 * (P * Q) * s * (dAx P Q * (s * s) - c * c)

/-- Orthonormal frame `(e1, z x e1, z)` of the source axis `z`. -/
def frameG (c s P Q : K) : M3 K :=
  ⟨num 1, num 0, num 0, num 0, axZ c s P Q, axY c s P Q, num 0, -axY c s P Q, axZ c s P Q⟩

/-- Orthonormal frame `(e3, A x e3, A)` of the axis `A = (P, Q, 0)`. -/
def frameA (P Q : K) : M3 K := ⟨num 0, Q, P, num 0, -P, Q, num 1, num 0, num 0⟩

/-- First half of the gate, `Ad(b a b^-1) - Ad(b a)`, between the frames of `g` and `a`. -/
def gateU (c s P Q : K) : M3 K :=
  ((frameG c s P Q).tr.mul
    ((((rotB c s P Q).mul (rotA c s P Q)).mul (rotB c s P Q).tr).sub
      ((rotB c s P Q).mul (rotA c s P Q)))).mul (frameA P Q)

/-- Second half of the gate, `Ad(b a) - Ad b`, between the frames of `g` and `b`. -/
def gateV (c s P Q : K) : M3 K :=
  ((frameG c s P Q).tr.mul
    (((rotB c s P Q).mul (rotA c s P Q)).sub (rotB c s P Q))).mul (frameA P (-Q))

/-- The gate operator `S = U + V` in the frame of `g`, with gauge angles `t` (cosine `C`, sine `S`)
and `u` (cosine `K'`, sine `L`). -/
def gateS (c s P Q C S K' L : K) : M3 K :=
  ((gateU c s P Q).mul (rotZ C S)).add ((gateV c s P Q).mul (rotZ K' L))

/-- Scalar part of the quaternion product of `(w, x, y, z)` and `(w', x', y', z')`. -/
def qmul (a b : K × K × K × K) : K × K × K × K :=
  (a.1 * b.1 - a.2.1 * b.2.1 - a.2.2.1 * b.2.2.1 - a.2.2.2 * b.2.2.2,
   a.1 * b.2.1 + a.2.1 * b.1 + a.2.2.1 * b.2.2.2 - a.2.2.2 * b.2.2.1,
   a.1 * b.2.2.1 - a.2.1 * b.2.2.2 + a.2.2.1 * b.1 + a.2.2.2 * b.2.1,
   a.1 * b.2.2.2 + a.2.1 * b.2.2.1 - a.2.2.1 * b.2.1 + a.2.2.2 * b.1)

/-- The commutator `a b a^-1 b^-1` of the two unit quaternions. -/
def commQ (c s P Q : K) : K × K × K × K :=
  qmul (qmul (c, s * P, s * Q, num 0) (c, s * P, -(s * Q), num 0))
    (qmul (c, -(s * P), -(s * Q), num 0) (c, -(s * P), s * Q, num 0))

/-- Closed form of `gateU`, with `fi` the inverse of `1 + c`. -/
def closedU (c s P Q fi : K) : M3 K :=
  let D := dAx P Q
  ⟨s * Q * (num 2 * c * (num 2 * (c * c) + num 2 * c - num 3) + num 4 * c * (c - num 1) * (c +
      num 1) * D),
   Q * (num 2 * (c - num 1) * (num 2 * (c * c * c) + num 2 * (c * c) - num 2 * c - num 1) + num
      2 * (c - num 1) * (c + num 1) * (num 2 * (c * c) - num 2 * c - num 1) * D),
   P * (num 2 * c * (c - num 1) * (num 2 * c + num 1) - num 2 * (c - num 1) * (c + num 1) * (num
      2 * c - num 1) * D),
   Q * (num 2 * c * (c - num 1) * (num 2 * (c * c) + num 4 * c + num 1) + num 4 * (c * c) * (c -
      num 1) * (c + num 1) * D),
   s * Q * (-(num 2 * c * (num 2 * (c * c * c) + num 2 * (c * c) - num 2 * c - num 1) * fi) -
      num 2 * (c - num 1) * (num 2 * (c * c) - num 1) * D),
   s * P * (-(num 2 * (num 2 * (c * c * c) + c * c - c - num 1) * fi) + num 2 * (c - num 1) *
      (num 2 * c + num 1) * D),
   num 8 * (s * P * Q) * (c - num 1) * (c + num 1) * D,
   num 8 * (c * P * Q) * (c - num 1) * (c + num 1) * D,
   num 2 * c * fi⟩

/-- Closed form of `gateV`, with `fi` the inverse of `1 + c`. -/
def closedV (c s P Q fi : K) : M3 K :=
  let D := dAx P Q
  ⟨s * Q * (-(num 2 * c * (num 2 * (c * c) - num 3)) - num 4 * c * (c - num 1) * (c + num 1) *
      D),
   Q * (-(num 2 * (c - num 1) * (num 2 * (c * c * c) + num 2 * (c * c) - num 2 * c - num 1)) -
      num 2 * (c - num 1) * (c + num 1) * (num 2 * (c * c) - num 1) * D),
   P * (-(num 2 * c * (c - num 1)) + num 2 * (c - num 1) * (c + num 1) * D),
   Q * (-(num 2 * c * (c - num 1) * (num 2 * (c * c) + num 2 * c - num 1)) - num 4 * (c * c) *
      (c - num 1) * (c + num 1) * D),
   s * Q * (num 2 * c * (num 2 * (c * c * c) + num 2 * (c * c) - num 2 * c - num 1) * fi + num 2
      * (c - num 1) * (num 2 * (c * c) + num 2 * c + num 1) * D),
   s * P * (num 2 * (c * c - c - num 1) * fi - num 2 * (c - num 1) * D),
   -(num 8 * (s * P * Q) * (c - num 1) * (c + num 1) * D),
   -(num 8 * (c * P * Q) * (c - num 1) * (c + num 1) * D),
   num 2 * c * fi⟩

end Raw

/-- Relations of a closed SU(2) gate with half-angle scalar `c != -1`. -/
structure Su2Gate {K : Type u} [CRing K] (c s P Q fi : K) : Prop where
  circle : s * s + c * c = 1
  axes : P * P + Q * Q = 1
  closure : 8 * (1 - c) * ((1 + c) * (1 + c)) * (P * P * (Q * Q)) = 1
  inv : fi * (1 + c) = 1

theorem prod4 {K : Type u} {a b c d a' b' c' d' : K} (h1 : a = a') (h2 : b = b') (h3 : c = c')
    (h4 : d = d') : (a, b, c, d) = (a', b', c', d') := by
  cases h1; cases h2; cases h3; cases h4; rfl

section
variable {K : Type u} [CRing K] {c s P Q fi : K}

/-- Reified gate matrices evaluate to the gate matrices. -/
theorem gateU_ev (c s P Q fi : K) :
    (gateU (X 0) (X 1) (X 2) (X 3)).ev [c, s, P, Q, fi] = gateU c s P Q := by
  unfold gateU
  rw [M3.ev_mul, M3.ev_mul, M3.ev_sub, M3.ev_mul, M3.ev_mul, M3.ev_tr, M3.ev_tr]
  rfl

theorem gateV_ev (c s P Q fi : K) :
    (gateV (X 0) (X 1) (X 2) (X 3)).ev [c, s, P, Q, fi] = gateV c s P Q := by
  unfold gateV
  rw [M3.ev_mul, M3.ev_mul, M3.ev_sub, M3.ev_mul, M3.ev_tr]
  rfl

/-- The commutator of the two half-turn quaternions has scalar part `c` and axis `(0, axY, axZ)`. -/
theorem commutator_axis (h : Su2Gate c s P Q fi) :
    commQ c s P Q = (c, 0, s * axY c s P Q, s * axZ c s P Q) := by
  have h1 : (commQ c s P Q).1 = c := cert [c, s, P, Q, fi] (commQ (X 0) (X 1) (X 2) (X 3)).1 (X 0)
        [(pk 5 [0x300402, 0xc02202, 0x400202, 0x304002, 0x402002, 0x200420, 0xd02220, 0x204020,
            0x200400, 0xd02200, 0x204000], X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x200204, 0x202004, 0x300004, 0x500202, 0x502002, 0x200200, 0x202000, 0x200000],
            X 2 * X 2 + X 3 * X 3, 1),
          (pk 5 [0x200001, 0x300000], 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3
            * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩
  have h2 : (commQ c s P Q).2.1 = 0 := cert [c, s, P, Q, fi] (commQ (X 0) (X 1) (X 2) (X 3)).2.1 0
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩
  have h3 : (commQ c s P Q).2.2.1 = s * axY c s P Q := cert [c, s, P, Q, fi] (commQ (X 0) (X 1) (X 2) (X 3)).2.2.1 (X 1 * axY (X 0) (X 1) (X 2) (X 3))
        [(pk 5 [0x801211, 0x803011, 0x901011], X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x901013, 0x801011], X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩
  have h4 : (commQ c s P Q).2.2.2 = s * axZ c s P Q := cert [c, s, P, Q, fi] (commQ (X 0) (X 1) (X 2) (X 3)).2.2.2 (X 1 * axZ (X 0) (X 1) (X 2) (X 3))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩
  exact prod4 h1 h2 h3 h4

/-- The axis of the commutator is a unit vector, so `frameG` is orthonormal. -/
theorem axis_unit (h : Su2Gate c s P Q fi) :
    axY c s P Q * axY c s P Q + axZ c s P Q * axZ c s P Q = 1 := by
  unfold axY axZ dAx
  exact cert [c, s, P, Q, fi] ((fun y z : Ex => y * y + z * z) (4 * (X 0 * (X 1 * X 1)) * (1 + (X 2 * X 2 - X 3 * X 3)) * X 3)
      (4 * (X 2 * X 3) * X 1 * ((X 2 * X 2 - X 3 * X 3) * (X 1 * X 1) - X 0 * X 0))) 1
        [(pk 5 [0x2002604, 0x4104404, 0x2002404, 0x2006204, 0x2102204, 0x2106004, 0x4004004,
            0x2102004, 0x2102622, 0x4004422, 0x2102422, 0x2106222, 0x4002222, 0x2006022,
            0x4104022, 0x2002022, 0x4102602, 0x8004402, 0x2102402, 0x4106202, 0x4002202,
            0x2006002, 0x4104002, 0x2002002, 0x2002640, 0x4104440, 0x2006240, 0x2002620,
            0x4104420, 0x2006220, 0x2002600, 0x4104400, 0x2006200], X 1 * X 1 + X 0 * X 0, 1),
          (pk 5 [0x2102406, 0x6004206, 0x4102206, 0x2004006, 0x2102006, 0x6002404, 0x12104204,
            0xa002204, 0x4104004, 0x4002004, 0x1002003, 0x6102402, 0x12004202, 0x8102202,
            0x2004002, 0x3102002, 0x1102001, 0x2002400, 0x6104200, 0x2002200, 0x1002000], X 2 * X
            2 + X 3 * X 3, 1),
          (pk 5 [0x1004003, 0x1102003, 0x1104002, 0x1002002, 0x1104001, 0x1002001, 0x1004000,
            0x1102000, 0x200000], 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X
            3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩
end

end HigherRankBarrington
