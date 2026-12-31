import HigherRankBarrington.Su2RawU
import HigherRankBarrington.Su2RawV
/-
Closed form of the trace of the SU(2) gate.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K] {c s P Q fi : K}

/-- Gauge expansion of the trace. -/
theorem trace_gauge_split (U V : M3 K) (C S K' L : K) :
    ((U.mul (rotZ C S)).add (V.mul (rotZ K' L))).trace
      = C * (U.a11 + U.a22) + S * (U.a12 - U.a21) + K' * (V.a11 + V.a22) + L * (V.a12 - V.a21)
        + (U.a33 + V.a33) := by
  exact cert [U.a11, U.a12, U.a13, U.a21, U.a22, U.a23, U.a31, U.a32, U.a33, V.a11, V.a12, V.a13,
      V.a21, V.a22, V.a23, V.a31, V.a32, V.a33, C, S, K', L]
    ((((⟨X 0, X 1, X 2, X 3, X 4, X 5, X 6, X 7, X 8⟩ : M3 Ex).mul (rotZ (X 18) (X 19))).add
      ((⟨X 9, X 10, X 11, X 12, X 13, X 14, X 15, X 16, X 17⟩ : M3 Ex).mul (rotZ (X 20) (X 21)))).trace)
    (X 18 * (X 0 + X 4) + X 19 * (X 1 - X 3) + X 20 * (X 9 + X 13) + X 21 * (X 10 - X 12)
      + (X 8 + X 17))
    [] trivial

/-- Trace coefficient: cosine of the first gauge angle. -/
theorem trace_C (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a11 + (closedU c s P Q fi).a22 =
    s * Q * (2 * c * (2 * (c * c) + c - 2) * fi + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q)) :=
  cert [c, s, P, Q, fi] ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).a11 + (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).a22) (X 1 * X 3 * (2 * X 0 * (2 * (X 0 * X 0) + X 0 - 2) * X 4 + 2 * (X 0 - 1) * (2 * X 0 + 1) * (X 2 * X 2 - X 3 * X 3)))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x901013, 0x901012, 0xc01011], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Trace coefficient: sine of the first gauge angle. -/
theorem trace_S (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a12 - (closedU c s P Q fi).a21 =
    -(2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) * (2 * c + 1)) :=
  cert [c, s, P, Q, fi] ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).a12 - (closedU (X 0) (X 1) (X 2) (X 3) (X 4)).a21) (-(2 * X 3 * (X 0 - 1) * (1 + X 0) * (1 + (X 2 * X 2 - X 3 * X 3)) * (2 * X 0 + 1)))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Trace coefficient: cosine of the second gauge angle. -/
theorem trace_K (h : Su2Gate c s P Q fi) : (closedV c s P Q fi).a11 + (closedV c s P Q fi).a22 =
    s * Q * (2 * c * (c + 2) * fi + 2 * (c - 1) * (P * P - Q * Q)) :=
  cert [c, s, P, Q, fi] ((closedV (X 0) (X 1) (X 2) (X 3) (X 4)).a11 + (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).a22) (X 1 * X 3 * (2 * X 0 * (X 0 + 2) * X 4 + 2 * (X 0 - 1) * (X 2 * X 2 - X 3 * X 3)))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (pk 5 [0x801013, 0xd01011], X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Trace coefficient: sine of the second gauge angle. -/
theorem trace_L (h : Su2Gate c s P Q fi) : (closedV c s P Q fi).a12 - (closedV c s P Q fi).a21 =
    2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) :=
  cert [c, s, P, Q, fi] ((closedV (X 0) (X 1) (X 2) (X 3) (X 4)).a12 - (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).a21) (2 * X 3 * (X 0 - 1) * (1 + X 0) * (1 + (X 2 * X 2 - X 3 * X 3)))
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- Trace coefficient: constant term. -/
theorem trace_0 (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a33 + (closedV c s P Q fi).a33 =
    4 * c * fi :=
  cert [c, s, P, Q, fi] ((closedU (X 0) (X 1) (X 2) (X 3) (X 4)).a33 + (closedV (X 0) (X 1) (X 2) (X 3) (X 4)).a33) (4 * X 0 * X 4)
        [(0, X 1 * X 1 + X 0 * X 0, 1),
          (0, X 2 * X 2 + X 3 * X 3, 1),
          (0, 8 * (1 - X 0) * ((1 + X 0) * (1 + X 0)) * (X 2 * X 2 * (X 3 * X 3)), 1),
          (0, X 4 * (1 + X 0), 1)]
        ⟨h.circle, h.axes, h.closure, h.inv, trivial⟩

/-- **Trace law** of a closed SU(2) gate. -/
theorem su2_trace_law (h : Su2Gate c s P Q fi) (C S K' L : K) :
    (gateS c s P Q C S K' L).trace
      = C * (s * Q * (2 * c * (2 * (c * c) + c - 2) * fi + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q)))
        + S * (-(2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) * (2 * c + 1)))
        + K' * (s * Q * (2 * c * (c + 2) * fi + 2 * (c - 1) * (P * P - Q * Q)))
        + L * (2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q))) + 4 * c * fi := by
  show (((gateU c s P Q).mul (rotZ C S)).add ((gateV c s P Q).mul (rotZ K' L))).trace = _
  rw [gateU_closed h, gateV_closed h, trace_gauge_split, trace_C h, trace_S h, trace_K h, trace_L h,
    trace_0 h]
end

end HigherRankBarrington
