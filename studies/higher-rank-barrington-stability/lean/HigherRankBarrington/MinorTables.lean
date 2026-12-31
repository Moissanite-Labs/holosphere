import HigherRankBarrington.PointwiseSU3
import HigherRankBarrington.Complex
/-
Theorem H2.4, nonswap exclusions: block entries, entry tables, and determinant bookkeeping.
The eigenvalues of `a` enter projectively as `(x, y, z)`. All matrices are cleared of denominators.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [Ops K]
open Ops

/-- Entry selector. -/
def sel3 {A : Type u} (a b c : A) : Nat → A
  | 0 => a
  | 1 => b
  | _ => c

/-- The six ordered pairs of distinct indices, row by row. -/
def offPair : Nat → Nat × Nat
  | 0 => (0, 1)
  | 1 => (0, 2)
  | 2 => (1, 0)
  | 3 => (1, 2)
  | 4 => (2, 0)
  | _ => (2, 1)

/-- Output position: three diagonal entries, then the six off-diagonal ones. -/
def outPair : Nat → Nat × Nat
  | 0 => (0, 0)
  | 1 => (1, 1)
  | 2 => (2, 2)
  | n + 3 => offPair n

/-- Kronecker delta. -/
def delta (i j : Nat) : K := cond (Nat.beq i j) (num 1) (num 0)

/-- Entry of the scaled block matrix of `T_{t} - Ad_D T_l`. Here `l` are the eigenvalues of `a`, `t` those of
`D^2 a D^-2`, and `D, D'` are the matrices with common scale squared `n`. -/
def blockEntry (n : K) (D D' : Nat → Nat → K) (t l : Nat → K) (r c : Nat) : K :=
  let j := (outPair r).1
  let k := (outPair r).2
  let p := (offPair c).1
  let q := (offPair c).2
  n * (delta j p * delta k q) * ((t j - t k) * l p) - t j * D j p * D' q k * (l p - l q)

/-- Two by two through five by five determinants by expansion along the first column index list. -/
def det2 (M : Nat → Nat → K) (a b i j : Nat) : K := M a i * M b j - M a j * M b i
def det3' (M : Nat → Nat → K) (a b c i j k : Nat) : K :=
  M a i * det2 M b c j k - M a j * det2 M b c i k + M a k * det2 M b c i j
def det4 (M : Nat → Nat → K) (a b c d i j k l : Nat) : K :=
  M a i * det3' M b c d j k l - M a j * det3' M b c d i k l + M a k * det3' M b c d i j l
    - M a l * det3' M b c d i j k
def det5 (M : Nat → Nat → K) (a b c d e i j k l m : Nat) : K :=
  M a i * det4 M b c d e j k l m - M a j * det4 M b c d e i k l m + M a k * det4 M b c d e i j l m
    - M a l * det4 M b c d e i j k m + M a m * det4 M b c d e i j k l

/-- Entry of a three by three matrix by index. -/
def M3.at (A : M3 K) (r c : Nat) : K :=
  sel3 (sel3 A.a11 A.a12 A.a13) (sel3 A.a21 A.a22 A.a23) (sel3 A.a31 A.a32 A.a33) r c

/-- Twice the transposition matrix `D` with mixing parameter `h`. -/
def swapD (h i : K) : M3 K :=
  ⟨h + i, h - i, num 2, h - i, h + i, num 2, num 1 - h * h, num 1 - h * h, -(num 2 * h)⟩

/-- Twice its inverse `D^3`. -/
def swapD' (h i : K) : M3 K :=
  ⟨h - i, h + i, num 2, h + i, h - i, num 2, num 1 - h * h, num 1 - h * h, -(num 2 * h)⟩

/-- Block matrix for the transposition. -/
def swapM (h i x y z : K) : Nat → Nat → K :=
  blockEntry (num 4) (swapD h i).at (swapD' h i).at (sel3 y x z) (sel3 x y z)

/-- Three times the three-cycle matrix `D = C (2 1 1^t / 3 - 1)`. -/
def cycD : M3 K := ⟨num 2, num 2, -num 1, -num 1, num 2, num 2, num 2, -num 1, num 2⟩

/-- Block matrix for the three-cycle. -/
def cycM (x y z : K) : Nat → Nat → K :=
  blockEntry (num 9) (cycD : M3 K).at (cycD : M3 K).tr.at (sel3 y z x) (sel3 x y z)

/-- `81` times the trace of `[a, D a D^-1]` for `a = diag(x, y, z)` with inverse `diag(x', y', z')`. -/
def cycTrace (x y z x' y' z' : K) : K :=
  let o := num 0
  (((⟨x, o, o, o, y, o, o, o, z⟩ : M3 K).mul ((cycD.mul ⟨x, o, o, o, y, o, o, o, z⟩).mul cycD.tr)).mul
    ((⟨x', o, o, o, y', o, o, o, z'⟩ : M3 K).mul ((cycD.mul ⟨x', o, o, o, y', o, o, o, z'⟩).mul cycD.tr))).trace

/-- Entries used by one of the minors. -/
def minorTab1 : List (List Ex) :=
  [[(-X 3 * (X 0 + X 1) ^ 2 * (X 2 - X 3)), (X 3 * (X 0 - 1) * (X 0 + 1) * (X 0 + X 1) * (X 2
          - X 4)), (X 3 * (X 0 - X 1) ^ 2 * (X 2 - X 3)), 0, (2 * X 3 * (X 0 - X 1) * (X 2 - X 4)),
          (2 * X 3 * (X 0 + X 1) * (X 3 - X 4))],
        [(-X 2 * (X 0 - X 1) ^ 2 * (X 2 - X 3)), (X 2 * (X 0 - 1) * (X 0 + 1) * (X 0 - X 1) * (X 2
          - X 4)), (X 2 * (X 0 + X 1) ^ 2 * (X 2 - X 3)), 0, (2 * X 2 * (X 0 + X 1) * (X 2 - X 4)),
          (2 * X 2 * (X 0 - X 1) * (X 3 - X 4))],
        [],
        [],
        [(-2 * X 3 * (X 0 + X 1) * (X 2 - X 3)), (2 * (X 0 ^ 2 * X 2 * X 3 - X 0 ^ 2 * X 3 * X 4 +
          X 0 * X 1 * X 2 * X 3 - X 0 * X 1 * X 3 * X 4 + 2 * X 2 * X 3 - 2 * X 2 * X 4)), (2 * X 3
          * (X 0 - X 1) * (X 2 - X 3)), 0, (4 * X 3 * (X 2 - X 4)), (4 * X 3 * (X 3 - X 4))],
        [(-X 2 * (X 0 - X 1) * (X 0 + X 1) * (X 2 - X 3)), (X 2 * (X 0 - 1) * (X 0 + 1) * (X 0 - X
          1) * (X 2 - X 4)), ((X 2 - X 3) * (X 0 ^ 2 * X 2 - X 1 ^ 2 * X 2 + 4 * X 3)), 0, (2 * X 2
          * (X 0 - X 1) * (X 2 - X 4)), (2 * X 2 * (X 0 + X 1) * (X 3 - X 4))],
        [(-2 * X 2 * (X 0 - X 1) * (X 2 - X 3)), (2 * X 0 * X 2 * (X 0 - X 1) * (X 2 - X 4)), (2 *
          X 2 * (X 0 + X 1) * (X 2 - X 3)), 0, (4 * X 2 * (X 2 - X 4)), (4 * X 2 * (X 3 - X 4))]]

/-- Entries used by one of the minors. -/
def minorTab2 : List (List Ex) :=
  [[(-X 3 * (X 0 + X 1) ^ 2 * (X 2 - X 3)), (X 3 * (X 0 - 1) * (X 0 + 1) * (X 0 + X 1) * (X 2
          - X 4)), (X 3 * (X 0 - X 1) ^ 2 * (X 2 - X 3)), (X 3 * (X 0 - 1) * (X 0 + 1) * (X 0 - X
          1) * (X 3 - X 4)), (2 * X 3 * (X 0 - X 1) * (X 2 - X 4))],
        [(-X 2 * (X 0 - X 1) ^ 2 * (X 2 - X 3)), (X 2 * (X 0 - 1) * (X 0 + 1) * (X 0 - X 1) * (X 2
          - X 4)), (X 2 * (X 0 + X 1) ^ 2 * (X 2 - X 3)), (X 2 * (X 0 - 1) * (X 0 + 1) * (X 0 + X
          1) * (X 3 - X 4)), (2 * X 2 * (X 0 + X 1) * (X 2 - X 4))],
        [],
        [(-(X 2 - X 3) * (X 0 ^ 2 * X 3 - X 1 ^ 2 * X 3 + 4 * X 2)), (X 3 * (X 0 - 1) * (X 0 + 1) *
          (X 0 + X 1) * (X 2 - X 4)), (X 3 * (X 0 - X 1) * (X 0 + X 1) * (X 2 - X 3)), (X 3 * (X 0
          - 1) * (X 0 + 1) * (X 0 - X 1) * (X 3 - X 4)), (2 * X 3 * (X 0 + X 1) * (X 2 - X 4))],
        [],
        [],
        [],
        [(X 4 * (X 0 - 1) * (X 0 + 1) * (X 0 + X 1) * (X 2 - X 3)), (-X 4 * (X 0 - 1) ^ 2 * (X 0 +
          1) ^ 2 * (X 2 - X 4)), (-X 4 * (X 0 - 1) * (X 0 + 1) * (X 0 - X 1) * (X 2 - X 3)), (-X 4
          * (X 0 - 1) ^ 2 * (X 0 + 1) ^ 2 * (X 3 - X 4)), (-2 * X 4 * (X 0 ^ 2 * X 2 - X 0 ^ 2 * X
          4 - X 0 * X 1 * X 2 + X 0 * X 1 * X 4 + 2 * X 3 - 2 * X 4))],
        [(X 4 * (X 0 - 1) * (X 0 + 1) * (X 0 - X 1) * (X 2 - X 3)), (-X 4 * (X 0 - 1) ^ 2 * (X 0 +
          1) ^ 2 * (X 2 - X 4)), (-X 4 * (X 0 - 1) * (X 0 + 1) * (X 0 + X 1) * (X 2 - X 3)), (-X 4
          * (X 0 - 1) ^ 2 * (X 0 + 1) ^ 2 * (X 3 - X 4)), (-2 * X 0 * X 4 * (X 0 + X 1) * (X 2 - X
          4))]]

/-- Entries used by one of the minors. -/
def minorTab3 : List (List Ex) :=
  [[pk 2 [0x915, 0x1033, 0x951], pk 2 [0x416, 0x325, 0x305, 0x734, 0x314, 0x243, 0x423, 0x203,
          0x252, 0x432, 0x312, 0x341, 0x321, 0x350, 0x230], pk 2 [0x815, 0x2124, 0x3033, 0x2142,
          0x851], pk 2 [0x516, 0xe25, 0x305, 0x1334, 0xa14, 0xa43, 0x1523, 0x203, 0x352, 0x1432,
          0x712, 0xb41, 0x621, 0x250, 0x330], 0, pk 2 [0x914, 0xc23, 0x503, 0x432, 0x412, 0xd41,
          0x421, 0x450, 0x530]],
        [pk 2 [0x915, 0x1033, 0x951], pk 2 [0x416, 0x625, 0x305, 0x334, 0x714, 0x743, 0x523, 0x203,
          0x352, 0x432, 0x212, 0x641, 0x321, 0x250, 0x330], pk 2 [0x815, 0x2024, 0x3033, 0x2042,
          0x851], pk 2 [0x516, 0xb25, 0x305, 0x734, 0x314, 0x243, 0x423, 0x203, 0x252, 0x432,
          0x612, 0x341, 0x621, 0x350, 0x230], 0, pk 2 [0x914, 0x523, 0x503, 0xc32, 0x512, 0x441,
          0x421, 0x550, 0x430]],
        [],
        [pk 2 [0x915, 0x1024, 0x2113, 0x1142, 0x4122, 0x851, 0x2131], pk 2 [0x416, 0x325, 0x305,
          0x734, 0x314, 0x243, 0x423, 0x203, 0x252, 0x432, 0x312, 0x341, 0x321, 0x350, 0x230], pk 2
          [0x815, 0x1124, 0x1042, 0x951], pk 2 [0x516, 0xe25, 0x305, 0x1334, 0xa14, 0xa43, 0x1523,
          0x203, 0x352, 0x1432, 0x712, 0xb41, 0x621, 0x250, 0x330], 0, pk 2 [0x914, 0x1c23, 0x503,
          0x2532, 0xc12, 0x1441, 0xd21, 0x550, 0x430]],
        [pk 2 [0x1114, 0x1023, 0x1032, 0x1141], pk 2 [0x815, 0x524, 0x504, 0xd33, 0xd13, 0x442,
          0x1522, 0x902, 0x451, 0x531, 0x1111, 0x840, 0x920], pk 2 [0x1014, 0x3123, 0x3032,
          0x1141], pk 2 [0x915, 0x1c24, 0x504, 0x2533, 0xc13, 0x1442, 0xd22, 0x551, 0x431], 0, pk 2
          [0x1113, 0x2822, 0x902, 0x2131, 0x1011, 0x840, 0x920]],
        [pk 2 [0x915, 0x1124, 0x1042, 0x851], pk 2 [0x416, 0x625, 0x305, 0x334, 0x714, 0x743,
          0x523, 0x203, 0x352, 0x432, 0x212, 0x641, 0x321, 0x250, 0x330], pk 2 [0x815, 0x1024,
          0x2013, 0x1142, 0x4122, 0x951, 0x2031], pk 2 [0x516, 0xb25, 0x305, 0x734, 0x314, 0x243,
          0x423, 0x203, 0x252, 0x432, 0x612, 0x341, 0x621, 0x350, 0x230], 0, pk 2 [0x914, 0x1523,
          0x503, 0xd32, 0xd12, 0x441, 0xd21, 0x450, 0x530]]]

/-- Entries used by one of the minors. -/
def minorTab4 : List (List Ex) :=
  [[(-4 * X 1 * (X 0 - X 1)), (2 * X 1 * (X 0 - X 2)), (4 * X 1 * (X 0 - X 1)), (2 * X 1 * (X
          1 - X 2)), (-2 * X 1 * (X 0 - X 2))],
        [(2 * X 2 * (X 0 - X 1)), (2 * X 2 * (X 0 - X 2)), (-2 * X 2 * (X 0 - X 1)), (-4 * X 2 * (X
          1 - X 2)), (-2 * X 2 * (X 0 - X 2))],
        [],
        [],
        [],
        [],
        [(-X 2 * (X 0 - X 1)), (2 * X 2 * (X 0 - X 2)), (4 * X 2 * (X 0 - X 1)), (-9 * X 0 * X 1 +
          5 * X 1 * X 2 + 4 * X 2 ^ 2), (4 * X 2 * (X 0 - X 2))],
        [(-4 * X 0 * (X 0 - X 1)), (2 * X 0 * (X 0 - X 2)), (-2 * X 0 * (X 0 - X 1)), (-X 0 * (X 1
          - X 2)), (4 * X 0 ^ 2 + 5 * X 0 * X 2 - 9 * X 1 * X 2)],
        [(-4 * X 0 * (X 0 - X 1)), (-4 * X 0 * (X 0 - X 2)), (X 0 * (X 0 - X 1)), (2 * X 0 * (X 1 -
          X 2)), (-2 * X 0 * (X 0 - X 2))]]

/-- Entries used by one of the minors. -/
def minorTab5 : List (List Ex) :=
  [[(-4 * X 1 * (X 0 - X 1)), (2 * X 1 * (X 0 - X 2)), (4 * X 1 * (X 0 - X 1)), (2 * X 1 * (X
          1 - X 2)), (-2 * X 1 * (X 0 - X 2))],
        [(2 * X 2 * (X 0 - X 1)), (2 * X 2 * (X 0 - X 2)), (-2 * X 2 * (X 0 - X 1)), (-4 * X 2 * (X
          1 - X 2)), (-2 * X 2 * (X 0 - X 2))],
        [],
        [(5 * X 0 * X 1 - 9 * X 0 * X 2 + 4 * X 1 ^ 2), (-4 * X 1 * (X 0 - X 2)), (-2 * X 1 * (X 0
          - X 1)), (-4 * X 1 * (X 1 - X 2)), (X 1 * (X 0 - X 2))],
        [],
        [(2 * X 2 * (X 0 - X 1)), (-X 2 * (X 0 - X 2)), (4 * X 0 * X 2 - 9 * X 1 ^ 2 + 5 * X 1 * X
          2), (2 * X 2 * (X 1 - X 2)), (4 * X 2 * (X 0 - X 2))],
        [],
        [],
        [(-4 * X 0 * (X 0 - X 1)), (-4 * X 0 * (X 0 - X 2)), (X 0 * (X 0 - X 1)), (2 * X 0 * (X 1 -
          X 2)), (-2 * X 0 * (X 0 - X 2))]]

/-- Entries from a table of rows. -/
def tabl (T : List (List Ex)) (r c : Nat) : Ex := (T.getD r []).getD c (.num 0)

/-- Boolean comparison of twenty-five matrix entries with a table. -/
def tabCheck (M : Nat → Nat → Ex) (T : List (List Ex)) (rs cs : List Nat) : Bool :=
  rs.all fun r => cs.all fun c => chk (M r c) (tabl T r c)
end

section
variable {K : Type u} [CRing K]

theorem all_mem {A : Type} {p : A → Bool} : ∀ {l : List A}, l.all p = true → ∀ x, x ∈ l → p x = true
  | [], _, _, h => nomatch h
  | a :: l, h, x, hx => by
    have k := Bool.and_eq_true_iff.1 (show (p a && l.all p) = true from h)
    cases hx with
    | head => exact k.1
    | tail _ hx => exact all_mem k.2 x hx

/-- Minors depend only on the chosen entries. -/
theorem det5_congr {M N : Nat → Nat → K} (a b c d e i j k p q : Nat)
    (g : ∀ r, r ∈ [a, b, c, d, e] → ∀ s, s ∈ [i, j, k, p, q] → M r s = N r s) :
    det5 M a b c d e i j k p q = det5 N a b c d e i j k p q := by
  have mi : i ∈ [i, j, k, p, q] := .head _
  have mj : j ∈ [i, j, k, p, q] := .tail _ (.head _)
  have mk : k ∈ [i, j, k, p, q] := .tail _ (.tail _ (.head _))
  have mp : p ∈ [i, j, k, p, q] := .tail _ (.tail _ (.tail _ (.head _)))
  have mq : q ∈ [i, j, k, p, q] := .tail _ (.tail _ (.tail _ (.tail _ (.head _))))
  have ra := g a (.head _)
  have rb := g b (.tail _ (.head _))
  have rc := g c (.tail _ (.tail _ (.head _)))
  have rd := g d (.tail _ (.tail _ (.tail _ (.head _))))
  have re := g e (.tail _ (.tail _ (.tail _ (.tail _ (.head _)))))
  unfold det5 det4 det3' det2
  rw [ra _ mi, ra _ mj, ra _ mk, ra _ mp, ra _ mq, rb _ mi, rb _ mj, rb _ mk, rb _ mp, rb _ mq, rc _ mi, rc _ mj, rc _ mk, rc _ mp, rc _ mq, rd _ mi, rd _ mj, rd _ mk, rd _ mp, rd _ mq, re _ mi, re _ mj, re _ mk, re _ mp, re _ mq]

/-- A five by five minor may be computed from any table that agrees with the matrix on the chosen entries. -/
theorem det5_table (l : List K) (M : Nat → Nat → Ex) (T : List (List Ex)) (a b c d e i j k p q : Nat)
    (h : tabCheck M T [a, b, c, d, e] [i, j, k, p, q] = true) :
    det5 (fun r c => (M r c).ev l) a b c d e i j k p q = (det5 (tabl T) a b c d e i j k p q).ev l :=
  det5_congr (N := fun r c => (tabl T r c).ev l) a b c d e i j k p q
    fun r hr s hs => chk_sound l (all_mem (all_mem h r hr) s hs)

/-- `D^2` exchanges the first two coordinates and `D D'` is the identity, up to the scale four. -/
theorem swapD_square {h i : K} (hi : i * i = -1) :
    (swapD h i).mul (swapD h i) = ⟨0, 4, 0, 4, 0, 0, 0, 0, 4⟩ ∧
      (swapD h i).mul (swapD' h i) = ⟨4, 0, 0, 0, 4, 0, 0, 0, 4⟩ := by
  refine ⟨M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_, M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a11 0 [(pk 2 [0x400], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a12 4 [(pk 2 [0x500], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a13 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a21 4 [(pk 2 [0x500], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a22 0 [(pk 2 [0x400], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a23 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a31 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a32 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD (X 0) (X 1))).a33 4 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a11 4 [(pk 2 [0x500], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a12 0 [(pk 2 [0x400], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a13 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a21 0 [(pk 2 [0x400], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a22 4 [(pk 2 [0x500], X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a23 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a31 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a32 0 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩
  · exact cert [h, i] ((swapD (X 0) (X 1)).mul (swapD' (X 0) (X 1))).a33 4 [(0, X 1 * X 1, -1)] ⟨hi, trivial⟩

theorem sel3_scale (k a b c : K) (n : Nat) : sel3 (k * a) (k * b) (k * c) n = k * sel3 a b c n := by
  match n with
  | 0 => rfl
  | 1 => rfl
  | _ + 2 => rfl

/-- The block matrix is homogeneous of degree two in the eigenvalues. -/
theorem blockEntry_scale (n : K) (D D' : Nat → Nat → K) (x y z k : K) (r c : Nat) :
    blockEntry n D D' (sel3 (k * y) (k * x) (k * z)) (sel3 (k * x) (k * y) (k * z)) r c
      = k * k * blockEntry n D D' (sel3 y x z) (sel3 x y z) r c := by
  unfold blockEntry
  dsimp only
  rw [sel3_scale, sel3_scale, sel3_scale, sel3_scale]
  generalize sel3 y x z (outPair r).1 = t1
  generalize sel3 y x z (outPair r).2 = t2
  generalize sel3 x y z (offPair c).1 = l1
  generalize sel3 x y z (offPair c).2 = l2
  generalize (delta (outPair r).1 (offPair c).1 * delta (outPair r).2 (offPair c).2 : K) = dd
  generalize D (outPair r).1 (offPair c).1 = d1
  generalize D' (offPair c).2 (outPair r).2 = d2
  exact ring_eq [n, k, t1, t2, l1, l2, dd, d1, d2]

theorem det2_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b i j : Nat) :
    det2 N a b i j = npow k 4 * det2 M a b i j := by
  unfold det2
  rw [e, e, e, e]
  exact ring_eq (a := k * k * M a i * (k * k * M b j) - k * k * M a j * (k * k * M b i))
    (b := k ^ 4 * (M a i * M b j - M a j * M b i)) [k, M a i, M b j, M a j, M b i]

theorem det3_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b c i j l : Nat) :
    det3' N a b c i j l = npow k 6 * det3' M a b c i j l := by
  unfold det3'
  rw [e, e, e, det2_scale e, det2_scale e, det2_scale e]
  exact ring_eq (a := k * k * M a i * (k ^ 4 * det2 M b c j l) - k * k * M a j * (k ^ 4 * det2 M b c i l)
      + k * k * M a l * (k ^ 4 * det2 M b c i j))
    (b := k ^ 6 * (M a i * det2 M b c j l - M a j * det2 M b c i l + M a l * det2 M b c i j))
    [k, M a i, M a j, M a l, det2 M b c j l, det2 M b c i l, det2 M b c i j]

theorem det4_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b c d i j l m : Nat) :
    det4 N a b c d i j l m = npow k 8 * det4 M a b c d i j l m := by
  unfold det4
  rw [e, e, e, e, det3_scale e, det3_scale e, det3_scale e, det3_scale e]
  exact ring_eq (a := k * k * M a i * (k ^ 6 * det3' M b c d j l m) - k * k * M a j * (k ^ 6 * det3' M b c d i l m)
      + k * k * M a l * (k ^ 6 * det3' M b c d i j m) - k * k * M a m * (k ^ 6 * det3' M b c d i j l))
    (b := k ^ 8 * (M a i * det3' M b c d j l m - M a j * det3' M b c d i l m + M a l * det3' M b c d i j m
      - M a m * det3' M b c d i j l))
    [k, M a i, M a j, M a l, M a m, det3' M b c d j l m, det3' M b c d i l m, det3' M b c d i j m, det3' M b c d i j l]

/-- Scaling a five by five minor. -/
theorem det5_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c)
    (a b c d f i j l m n : Nat) : det5 N a b c d f i j l m n = npow k 10 * det5 M a b c d f i j l m n := by
  unfold det5
  rw [e, e, e, e, e, det4_scale e, det4_scale e, det4_scale e, det4_scale e, det4_scale e]
  exact ring_eq (a := k * k * M a i * (k ^ 8 * det4 M b c d f j l m n) - k * k * M a j * (k ^ 8 * det4 M b c d f i l m n)
      + k * k * M a l * (k ^ 8 * det4 M b c d f i j m n) - k * k * M a m * (k ^ 8 * det4 M b c d f i j l n)
      + k * k * M a n * (k ^ 8 * det4 M b c d f i j l m))
    (b := k ^ 10 * (M a i * det4 M b c d f j l m n - M a j * det4 M b c d f i l m n + M a l * det4 M b c d f i j m n
      - M a m * det4 M b c d f i j l n + M a n * det4 M b c d f i j l m))
    [k, M a i, M a j, M a l, M a m, M a n, det4 M b c d f j l m n, det4 M b c d f i l m n, det4 M b c d f i j m n,
      det4 M b c d f i j l n, det4 M b c d f i j l m]

/-- `D^2` is the square of the cycle, up to the scale nine, and `D` is orthogonal. -/
theorem cycD_square : (cycD : M3 K).mul cycD = ⟨0, 9, 0, 0, 0, 9, 9, 0, 0⟩ ∧
    (cycD : M3 K).mul cycD.tr = ⟨9, 0, 0, 0, 9, 0, 0, 0, 9⟩ := by
  refine ⟨M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_, M3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_⟩
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a11 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a12 9 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a13 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a21 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a22 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a23 9 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a31 9 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a32 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul cycD).a33 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a11 9 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a12 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a13 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a21 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a22 9 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a23 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a31 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a32 0 [] trivial
  · exact cert ([] : List K) ((cycD : M3 Ex).mul (cycD : M3 Ex).tr).a33 9 [] trivial
end
end HigherRankBarrington
