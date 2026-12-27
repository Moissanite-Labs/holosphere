import HigherRankBarrington.Extension
/-
Theorem H2.4, explicit gates. Every matrix below has entries in a quartic number ring, all denominators are
cleared by a common integer, and every claim is checked by kernel evaluation.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing

/-- Matrix on row-major coordinates of the scaled gate operator
`Ad(b a b^-1 P) - Ad(b a P) + Ad(b a Q) - Ad(b Q)`, from the matrices and their inverses. -/
def gateL {R : Type u} [CRing R] (a a' b b' P P' Q Q' : List (List R)) : List (List R) :=
  let ad (G H : List (List R)) := kronL G (transL 3 H)
  let ba := mmulL b a
  let ba' := mmulL a' b'
  maddL (msubL (ad (mmulL (mmulL ba b') P) (mmulL P' (mmulL b ba'))) (ad (mmulL ba P) (mmulL P' ba')))
    (msubL (ad (mmulL ba Q) (mmulL Q' ba')) (ad (mmulL b Q) (mmulL Q' b')))

/-- `Z[x]` with `x = sqrt(2 + sqrt 2)`, `x^4 = 4 x^2 - 2`. -/
abbrev Q8 : Type := QE 4 (-2)

/-- Half-turn about the first axis. -/
def htA : List (List Q8) := [[⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩]]
/-- Half-turn about the diagonal of the first two axes. -/
def htB : List (List Q8) := [[⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩]]
/-- First conjugator, times 4. -/
def htP : List (List Q8) := [[⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨4, 0, 0, 0⟩],
    [⟨0, -2, 0, 0⟩, ⟨0, 6, 0, -2⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, -6, 0, 2⟩, ⟨0, -2, 0, 0⟩, ⟨0, 0, 0, 0⟩]]
/-- Second conjugator, times 4. -/
def htQ : List (List Q8) := [[⟨0, -2, 0, 1⟩, ⟨0, 4, 0, -1⟩, ⟨-4, 0, 2, 0⟩],
    [⟨0, 2, 0, -1⟩, ⟨0, -4, 0, 1⟩, ⟨-4, 0, 2, 0⟩],
    [⟨0, -6, 0, 2⟩, ⟨0, -2, 0, 0⟩, ⟨0, 0, 0, 0⟩]]
/-- 16 times the gate operator. -/
def htS : List (List Q8) := gateL htA htA htB htB htP (transL 3 htP) htQ (transL 3 htQ)

/-- The two half-turns are involutions, the conjugators are orthogonal, and they close the gate: with
`g = a b a b` one has `P g P^-1 = a` and `Q g Q^-1 = b`. -/
theorem half_turn_closed :
    mmulL htA htA = diagL 3 1 ∧ mmulL htB htB = diagL 3 1 ∧
      mmulL htP (transL 3 htP) = diagL 3 16 ∧ mmulL htQ (transL 3 htQ) = diagL 3 16 ∧
      mmulL (mmulL htP (mmulL (mmulL htA htB) (mmulL htA htB))) (transL 3 htP) = msmulL 16 htA ∧
      mmulL (mmulL htQ (mmulL (mmulL htA htB) (mmulL htA htB))) (transL 3 htQ) = msmulL 16 htB := by
  decide +kernel

/-- **Index four for repeated spectrum.** The fourth power of this gate operator vanishes and the third does not. -/
theorem half_turn_index_four :
    mmulL (mmulL htS htS) (mmulL htS htS) = diagL 9 0 ∧ mmulL (mmulL htS htS) htS ≠ diagL 9 0 := by
  decide +kernel

/-- `Z[t]` with `t^4 = t^2 - 1`, a twelfth root of unity. It contains `i = t^3` and `sqrt 3 = 2 t - i`. -/
abbrev Q12 : Type := QE 1 (-1)

/-- Five times `diag(u, 1/u, 1)` with `u = (-3 + 4 i)/5`. -/
def swA : List (List Q12) := [[⟨-3, 0, 0, 4⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-3, 0, 0, -4⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩]]
/-- Five times its inverse. -/
def swA' : List (List Q12) := [[⟨-3, 0, 0, -4⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-3, 0, 0, 4⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩]]
/-- Sixteen times the half-turn `2 w w* - 1` with `|w|^2 = (25, 5, 2)/32`, after a diagonal change of basis. -/
def swW : List (List Q12) := [[⟨9, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩, ⟨2, 0, 0, 0⟩],
    [⟨25, 0, 0, 0⟩, ⟨-11, 0, 0, 0⟩, ⟨2, 0, 0, 0⟩],
    [⟨25, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩, ⟨-14, 0, 0, 0⟩]]

/-- **Closed rational swap gate.** `W` is an involution, `a` is unimodular, and with `b = W a W` the
commutator has the trace of `a`. The scale factors are powers of 5 and 16. -/
theorem rational_swap_closed :
    mmulL swW swW = diagL 3 256 ∧ mmulL swA swA' = diagL 3 25 ∧
      traceL (mmulL (mmulL swA (mmulL (mmulL swW swA) swW)) (mmulL swA' (mmulL (mmulL swW swA') swW)))
        = 5 * 5 * 5 * 65536 * traceL swA := by
  decide +kernel

/-- `a` is regular and `b` links the first eigenline of `a` to both others, so the pair is irreducible by
`commutant_scalar`. -/
theorem rational_swap_linked :
    ((swA.getD 0 []).getD 0 0 ≠ (swA.getD 1 []).getD 1 0 ∧ (swA.getD 0 []).getD 0 0 ≠ (swA.getD 2 []).getD 2 0 ∧
      (swA.getD 1 []).getD 1 0 ≠ (swA.getD 2 []).getD 2 0) ∧
    ((mmulL (mmulL swW swA) swW).getD 0 []).getD 1 0 ≠ 0 ∧ ((mmulL (mmulL swW swA) swW).getD 0 []).getD 2 0 ≠ 0 := by
  decide +kernel

/-- Core of the rational swap gate, scaled: `(1 - Ad W) T_a` times `25 * 256`. -/
def swCore : List (List Q12) :=
  mmulL (msubL (diagL 9 256) (kronL swW (transL 3 swW))) (msubL (diagL 9 25) (kronL swA' (transL 3 swA)))

/-- On this gate the factor `(1 - Ad W) T_a` agrees with `T_a - T_b Ad W`. -/
theorem rational_swap_core :
    msmulL 65536 swCore = msubL (msmulL (65536 * 256) (msubL (diagL 9 25) (kronL swA' (transL 3 swA))))
      (mmulL (msubL (diagL 9 (25 * 65536)) (kronL (mmulL (mmulL swW swA') swW) (transL 3 (mmulL (mmulL swW swA) swW))))
        (kronL swW (transL 3 swW))) := by
  decide +kernel

/-- **Rank four.** The gate operator of the closed rational swap gate has rank exactly four. -/
theorem rational_swap_rank : HasRank swCore 4 := by
  refine ⟨⟨(50 : Q12),
    [[⟨-7200, 0, 0, 5400⟩, ⟨-9000, 0, 0, -4500⟩, ⟨-1440, 0, 0, -1080⟩, ⟨-5000, 0, 0, 2500⟩],
    [⟨11360, 0, 0, -8520⟩, ⟨-1800, 0, 0, -900⟩, ⟨-800, 0, 0, -600⟩, ⟨-1000, 0, 0, 500⟩],
    [⟨-576, 0, 0, 432⟩, ⟨15280, 0, 0, 7640⟩, ⟨-320, 0, 0, -240⟩, ⟨2800, 0, 0, -1400⟩],
    [⟨-20000, 0, 0, 15000⟩, ⟨-25000, 0, 0, -12500⟩, ⟨11360, 0, 0, 8520⟩, ⟨11000, 0, 0, -5500⟩],
    [⟨8800, 0, 0, -6600⟩, ⟨-5000, 0, 0, -2500⟩, ⟨1760, 0, 0, 1320⟩, ⟨2200, 0, 0, -1100⟩],
    [⟨-1600, 0, 0, 1200⟩, ⟨14000, 0, 0, 7000⟩, ⟨704, 0, 0, 528⟩, ⟨4080, 0, 0, -2040⟩],
    [⟨-20000, 0, 0, 15000⟩, ⟨-25000, 0, 0, -12500⟩, ⟨-1440, 0, 0, -1080⟩, ⟨-5000, 0, 0, 2500⟩],
    [⟨8800, 0, 0, -6600⟩, ⟨-5000, 0, 0, -2500⟩, ⟨-800, 0, 0, -600⟩, ⟨-1000, 0, 0, 500⟩],
    [⟨-1600, 0, 0, 1200⟩, ⟨14000, 0, 0, 7000⟩, ⟨-320, 0, 0, -240⟩, ⟨2800, 0, 0, -1400⟩]],
    [[⟨0, 0, 0, 0⟩, ⟨50, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-11, 0,
      0, -2⟩, ⟨-3, 0, 0, -6⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨50, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-24, 0,
      0, 32⟩, ⟨-44, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨50, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-115, 0,
      0, 230⟩, ⟨-275, 0, 0, 50⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨50, 0, 0, 0⟩, ⟨180, 0,
      0, 0⟩, ⟨120, 0, 0, 160⟩, ⟨0, 0, 0, 0⟩]],
    by decide +kernel, by decide +kernel, by decide +kernel⟩,
    ⟨[0, 1, 2, 3], [1, 2, 3, 5], by decide +kernel, by decide +kernel, by decide +kernel⟩⟩

/-- `diag(i, -i, 1)`. -/
def rtA : List (List Q12) := [[⟨0, 0, 0, 1⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, -1⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩]]
/-- Its inverse. -/
def rtA' : List (List Q12) := [[⟨0, 0, 0, -1⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 1⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩]]
/-- 2 times the half-turn with `|w|^2 = (1/4, (2 - sqrt 3)/4, (1 + sqrt 3)/4)`, after a diagonal change of basis. -/
def rtW : List (List Q12) := [[⟨-1, 0, 0, 0⟩, ⟨2, -2, 0, 1⟩, ⟨1, 2, 0, -1⟩],
    [⟨1, 0, 0, 0⟩, ⟨0, -2, 0, 1⟩, ⟨1, 2, 0, -1⟩],
    [⟨1, 0, 0, 0⟩, ⟨2, -2, 0, 1⟩, ⟨-1, 2, 0, -1⟩]]
/-- `b = W a W`, times 4. -/
def rtB : List (List Q12) := mmulL (mmulL rtW rtA) rtW
/-- Inverse of `b`, times 4. -/
def rtB' : List (List Q12) := mmulL (mmulL rtW rtA') rtW
/-- First conjugator, times 2. -/
def rtP : List (List Q12) := [[⟨0, 1, 0, 0⟩, ⟨1, -2, 1, 0⟩, ⟨1, 1, -1, 0⟩],
    [⟨0, -1, 0, 1⟩, ⟨0, 0, -1, 0⟩, ⟨0, -1, -1, -1⟩],
    [⟨-2, 4, 0, -2⟩, ⟨2, -4, 4, -2⟩, ⟨0, 0, -4, 4⟩]]
/-- Its inverse, times 8. -/
def rtP' : List (List Q12) := [[⟨0, 8, 0, -8⟩, ⟨8, -16, 8, 0⟩, ⟨4, 0, 0, 0⟩],
    [⟨0, -8, 0, 8⟩, ⟨-8, 0, 8, 0⟩, ⟨0, 4, 4, 0⟩],
    [⟨8, 0, -8, 8⟩, ⟨-16, 8, 16, -16⟩, ⟨-4, 0, 4, -4⟩]]
/-- Second conjugator, times 4. -/
def rtQ : List (List Q12) := [[⟨6, -3, -1, 2⟩, ⟨-1, 7, -7, 1⟩, ⟨-5, -6, 6, -1⟩],
    [⟨6, 1, -1, 0⟩, ⟨1, 3, -3, 1⟩, ⟨-3, -2, 6, 1⟩],
    [⟨10, -9, -1, 6⟩, ⟨-3, 11, -13, 5⟩, ⟨-3, -4, 12, -9⟩]]
/-- Its inverse, times 4. -/
def rtQ' : List (List Q12) := [[⟨3, -6, 2, 2⟩, ⟨2, -4, 6, -3⟩, ⟨1, 6, -4, -3⟩],
    [⟨-2, 3, 3, -2⟩, ⟨3, -1, -1, -1⟩, ⟨-5, -4, 4, 7⟩],
    [⟨-7, 2, 7, -7⟩, ⟨-3, 3, 2, -4⟩, ⟨4, -1, -3, 5⟩]]

/-- The gate closes: `P g P^-1 = a` and `Q g Q^-1 = b` for `g = [a, b]`, with all scale factors explicit. -/
theorem rank_two_gate_closed :
    mmulL rtW rtW = diagL 3 4 ∧ mmulL rtA rtA' = diagL 3 1 ∧
      mmulL rtP rtP' = diagL 3 16 ∧ mmulL rtQ rtQ' = diagL 3 16 ∧
      mmulL (mmulL rtP (mmulL (mmulL rtA rtB) (mmulL rtA' rtB'))) rtP' = msmulL 256 rtA ∧
      mmulL (mmulL rtQ (mmulL (mmulL rtA rtB) (mmulL rtA' rtB'))) rtQ' = msmulL 64 rtB := by
  decide +kernel

/-- `a` is regular and `b` links the first eigenline of `a` to both others. -/
theorem rank_two_gate_linked :
    ((rtA.getD 0 []).getD 0 0 ≠ (rtA.getD 1 []).getD 1 0 ∧ (rtA.getD 0 []).getD 0 0 ≠ (rtA.getD 2 []).getD 2 0 ∧
      (rtA.getD 1 []).getD 1 0 ≠ (rtA.getD 2 []).getD 2 0) ∧
    (rtB.getD 0 []).getD 1 0 ≠ 0 ∧ (rtB.getD 0 []).getD 2 0 ≠ 0 := by
  decide +kernel

/-- The gate operator, scaled to a primitive integral matrix. -/
def rtS : List (List Q12) := [[⟨-136, 82, 126, -146⟩, ⟨64, -34, -46, 54⟩, ⟨30, 50, -138, 96⟩, ⟨232, -234, -58, 170⟩, ⟨-20,
      34, -14, -10⟩, ⟨-102, 22, 166, -156⟩, ⟨-136, 196, -48, -68⟩, ⟨12, -60, 40, 8⟩, ⟨156, -116,
      -112, 156⟩],
    [⟨348, -200, -336, 394⟩, ⟨118, -86, -114, 138⟩, ⟨262, -310, 16, 144⟩, ⟨-502, 704, -204, -176⟩,
      ⟨-36, 90, -90, 36⟩, ⟨338, -40, -602, 542⟩, ⟨290, -528, 292, 6⟩, ⟨70, -92, 68, -14⟩, ⟨-312,
      110, 426, -430⟩],
    [⟨-140, 122, 110, -116⟩, ⟨-22, 36, 12, -108⟩, ⟨-68, 84, -6, -32⟩, ⟨126, -218, 170, -30⟩, ⟨16,
      -56, 12, -14⟩, ⟨-156, 66, 196, -202⟩, ⟨-42, 116, -220, 54⟩, ⟨-58, 72, 52, 46⟩, ⟨124, -66,
      -122, 130⟩],
    [⟨-150, 114, 42, -78⟩, ⟨28, -16, 48, -42⟩, ⟨60, -66, -56, 90⟩, ⟨116, -226, 142, 4⟩, ⟨62, -24,
      -52, 48⟩, ⟨-140, 108, 94, -128⟩, ⟨18, 112, -168, 74⟩, ⟨-74, 40, 52, -54⟩, ⟨88, -90, 10, 30⟩],
    [⟨392, -592, 280, 44⟩, ⟨32, -104, 16, 12⟩, ⟨-408, 200, 456, -500⟩, ⟨488, 48, -1064, 892⟩, ⟨16,
      -24, -56, 68⟩, ⟨708, -836, 20, 404⟩, ⟨-640, 260, 820, -820⟩, ⟨-24, 44, 68, -84⟩, ⟨-408, 616,
      -224, -112⟩],
    [⟨-94, 186, -166, 82⟩, ⟨-72, 4, -20, 6⟩, ⟨156, -114, -132, 182⟩, ⟨-320, 118, 446, -416⟩, ⟨-10,
      12, 40, -44⟩, ⟨-224, 324, -86, -80⟩, ⟨326, -204, -292, 338⟩, ⟨106, 36, -128, -46⟩, ⟨104,
      -198, 126, -38⟩],
    [⟨-411, 386, 152, -317⟩, ⟨69, -122, 82, -11⟩, ⟨218, -103, -263, 289⟩, ⟨419, -670, 328, 55⟩,
      ⟨77, -20, -120, 113⟩, ⟨-464, 345, 335, -461⟩, ⟨-60, 336, -456, 214⟩, ⟨-130, 58, 142, -146⟩,
      ⟨334, -366, -32, 204⟩],
    [⟨1079, -1556, 530, 315⟩, ⟨155, -184, -8, 97⟩, ⟨-896, 393, 1105, -1153⟩, ⟨965, 432, -2686,
      2111⟩, ⟨35, 14, -94, 81⟩, ⟨1906, -2115, -149, 1189⟩, ⟨-1432, 432, 2124, -2050⟩, ⟨-30, -26,
      142, -118⟩, ⟨-1114, 1542, -436, -396⟩],
    [⟨-256, 510, -406, 102⟩, ⟨-96, 138, 30, -66⟩, ⟨378, -250, -318, 404⟩, ⟨-720, 186, 1122, -1062⟩,
      ⟨4, -10, 70, -58⟩, ⟨-606, 814, -186, -248⟩, ⟨776, -456, -772, 888⟩, ⟨12, 16, -108, 76⟩, ⟨252,
      -500, 336, -44⟩]]

/-- `rtS` is a multiple of the gate operator: both sides equal the operator times a positive integer. The four terms
carry different powers of the scale 4 of `b`, which are equalised here. -/
theorem rank_two_gate_operator :
    msmulL 256 rtS =
      maddL (msubL (kronL (mmulL (mmulL (mmulL rtB rtA) rtB') rtP) (transL 3 (mmulL rtP' (mmulL rtB (mmulL rtA' rtB')))))
          (msmulL 16 (kronL (mmulL (mmulL rtB rtA) rtP) (transL 3 (mmulL rtP' (mmulL rtA' rtB'))))))
        (msubL (msmulL 16 (kronL (mmulL (mmulL rtB rtA) rtQ) (transL 3 (mmulL rtQ' (mmulL rtA' rtB')))))
          (msmulL 16 (kronL (mmulL rtB rtQ) (transL 3 (mmulL rtQ' rtB'))))) := by
  decide +kernel

/-- The gate operator has rank four. -/
theorem rank_two_first_power : HasRank rtS 4 := by
  refine ⟨⟨(113429623429 : Q12),
    [[⟨-136, 82, 126, -146⟩, ⟨64, -34, -46, 54⟩, ⟨30, 50, -138, 96⟩, ⟨232, -234, -58, 170⟩],
    [⟨348, -200, -336, 394⟩, ⟨118, -86, -114, 138⟩, ⟨262, -310, 16, 144⟩, ⟨-502, 704, -204, -176⟩],
    [⟨-140, 122, 110, -116⟩, ⟨-22, 36, 12, -108⟩, ⟨-68, 84, -6, -32⟩, ⟨126, -218, 170, -30⟩],
    [⟨-150, 114, 42, -78⟩, ⟨28, -16, 48, -42⟩, ⟨60, -66, -56, 90⟩, ⟨116, -226, 142, 4⟩],
    [⟨392, -592, 280, 44⟩, ⟨32, -104, 16, 12⟩, ⟨-408, 200, 456, -500⟩, ⟨488, 48, -1064, 892⟩],
    [⟨-94, 186, -166, 82⟩, ⟨-72, 4, -20, 6⟩, ⟨156, -114, -132, 182⟩, ⟨-320, 118, 446, -416⟩],
    [⟨-411, 386, 152, -317⟩, ⟨69, -122, 82, -11⟩, ⟨218, -103, -263, 289⟩, ⟨419, -670, 328, 55⟩],
    [⟨1079, -1556, 530, 315⟩, ⟨155, -184, -8, 97⟩, ⟨-896, 393, 1105, -1153⟩, ⟨965, 432, -2686,
      2111⟩],
    [⟨-256, 510, -406, 102⟩, ⟨-96, 138, 30, -66⟩, ⟨378, -250, -318, 404⟩, ⟨-720, 186, 1122, -1062⟩]],
    [[⟨113429623429, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-166851332131,
      24748532347, -133037979557, 9962888755⟩, ⟨-265716435812, 233908528765, 9664500160,
      -148680871361⟩, ⟨237081708314, 131133712493, -34013701019, -96671702445⟩, ⟨-379152256577,
      -387270319723, 139814573551, 257152311798⟩, ⟨53421708702, -24748532347, 133037979557,
      -9962888755⟩],
    [⟨0, 0, 0, 0⟩, ⟨113429623429, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-125364405210,
      82855910260, 51926052822, -104367643339⟩, ⟨-87984954781, -23446386312, 184498566736,
      -150420587721⟩, ⟨61947771932, 84217733069, -139683988266, -7193232688⟩, ⟨-151583356799,
      -145094766858, 179491705585, 135210736938⟩, ⟨125364405210, -82855910260, -51926052822,
      104367643339⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨113429623429, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨172479495326,
      -37438026144, -120726437312, 110169373738⟩, ⟨127837937170, 27772665320, -262520493562,
      183625177553⟩, ⟨-16948218029, -28746831231, 92642078523, -36722427612⟩, ⟨8483777631,
      31927472405, -65167598355, -89029917940⟩, ⟨-172479495326, 37438026144, 120726437312,
      -110169373738⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨113429623429, 0, 0, 0⟩, ⟨-75011111922, 45709368375,
      148164109799, 40683029560⟩, ⟨-58313141109, 34358892544, 138139656247, -78582978975⟩,
      ⟨-189273488159, -293231408020, -271199286461, -65133420056⟩, ⟨150576618737, 354759972187,
      344079514386, 125542339865⟩, ⟨75011111922, -45709368375, -148164109799, -40683029560⟩]],
    by decide +kernel, by decide +kernel, by decide +kernel⟩,
    ⟨[0, 1, 2, 3], [0, 1, 2, 3], by decide +kernel, by decide +kernel, by decide +kernel⟩⟩

/-- **Rank two square.** The square of the gate operator has rank exactly two, so no universal bound `rank S^2 >= 3` holds. -/
theorem rank_two_square : HasRank (mmulL rtS rtS) 2 := by
  refine ⟨⟨(14637636843583802 : Q12),
    [[⟨22248, -40032, 25424, -1880⟩, ⟨-1400, 224, 2304, -2088⟩],
    [⟨48424, -65640, 16088, 19056⟩, ⟨27896, -23048, -14872, 23840⟩],
    [⟨-35600, 40712, -632, -21160⟩, ⟨-9376, 10328, 4696, -7096⟩],
    [⟨-30184, 25784, 14504, -26912⟩, ⟨-3496, -1416, 7992, -3744⟩],
    [⟨-66872, 51664, 41888, -62568⟩, ⟨16584, -20464, 7312, 5320⟩],
    [⟨29472, -21512, -26424, 33016⟩, ⟨-6496, 9256, -3560, -136⟩],
    [⟨-65768, 40720, 59960, -72088⟩, ⟨-4048, -1136, 12008, -9664⟩],
    [⟨-107304, 57200, 115128, -128424⟩, ⟨39968, -53184, 12504, 15632⟩],
    [⟨44624, -11632, -67312, 64448⟩, ⟨-15184, 20240, -9616, -3232⟩]],
    [[⟨14637636843583802, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-2132690825350493, 4845323291163412,
      8265667737888746, -6815914370206175⟩, ⟨5496248714515246, 12616302250183432,
      -14802100950558496, 113418710856942⟩, ⟨-5223971763387108, -4984631660460838,
      1517513894737814, 3497686140170252⟩, ⟨11281444457942133, -9245910883840104,
      -4877947198106200, 7052332134655841⟩, ⟨-15161942263251600, -18507551884627356,
      5111612245021662, -4162161316231362⟩, ⟨-6213618120908602, 2334860753121910,
      16678051190210196, 13490502459815178⟩, ⟨-9413665080196694, 4984631660460838,
      -1517513894737814, -3497686140170252⟩],
    [⟨0, 0, 0, 0⟩, ⟨14637636843583802, 0, 0, 0⟩, ⟨12368554259010043, -8428730551497248,
      -3315571079474010, 6935836443903007⟩, ⟨11013697739287804, -5969741820921050,
      -9878854856708082, 9151312278994196⟩, ⟨3631740027150066, 4371189105491240, -8513626259509600,
      3084491373364438⟩, ⟨1431603133605645, 339258079499376, -3330223149944848, 1095862059304351⟩,
      ⟨-6384527695153930, -48706767331950, 1944872751170060, -3265004929929730⟩,
      ⟨-11220507827479108, -4795021553083108, 17580765713191930, 2944445668746758⟩,
      ⟨-3631740027150066, -4371189105491240, 8513626259509600, -3084491373364438⟩]],
    by decide +kernel, by decide +kernel, by decide +kernel⟩,
    ⟨[0, 1], [0, 1], by decide +kernel, by decide +kernel, by decide +kernel⟩⟩

end HigherRankBarrington
