import Lean
import HigherRankBarrington
import VerifyAxioms

set_option autoImplicit false

/-!
Structural kernel audit. This file is a standalone `import Lean` metaprogram. Its `CoreM` harness
sits outside the choice-free proof library `HigherRankBarrington` and `VerifyAxioms`.

* `HigherRankBarrington.SpecAlg` restates the classes, structures and the inductive expression type.
* `HigherRankBarrington.SpecDefs` restates every definition and abbreviation.
* `HigherRankBarrington.SpecThms` restates every authored theorem.
* Each generated constant is compared with its library counterpart by exact structural equality of
  types, and of values for definitions. Constructor order, leaf names, field names, parameter counts
  and universe parameters are locked separately.
* `HigherRankBarrington.SpecInst` locks each data field of every scalar and algebra instance by `rfl`.
* The inventory lists every constant of every library module with its kind and exact axiom set, and is
  compared in both directions.
* `instanceTable` pins every registered instance of the library: module, name, priority and synthesis order.
* `printNames` pins the `#print axioms` commands of `VerifyAxioms.lean`, which is read as text, in order.
* Undeclared implicit binders are refused in this file by the option above, also under a plain `lake env lean`.
-/

universe u

namespace HigherRankBarrington.SpecAlg
class CSemi (K : Type u) extends Add K, Mul K where
  nat : Nat → K
  add_assoc : ∀ a b c : K, a + b + c = a + (b + c)
  add_comm : ∀ a b : K, a + b = b + a
  mul_assoc : ∀ a b c : K, a * b * c = a * (b * c)
  mul_comm : ∀ a b : K, a * b = b * a
  mul_add : ∀ a b c : K, a * (b + c) = a * b + a * c
  zero_add : ∀ a : K, nat 0 + a = a
  zero_mul : ∀ a : K, nat 0 * a = nat 0
  one_mul : ∀ a : K, nat 1 * a = a
  nat_succ : ∀ n : Nat, nat (n + 1) = nat n + nat 1

class CRing (K : Type u) extends CSemi K, Neg K, Sub K where
  add_neg : ∀ a : K, a + -a = nat 0
  sub_eq : ∀ a b : K, a - b = a + -b

instance (priority := low) instOfNatCSemi {K : Type u} [CSemi K] (n : Nat) : OfNat K n :=
  ⟨CSemi.nat n⟩

def npow {K : Type u} [CSemi K] (a : K) : Nat → K
  | 0 => CSemi.nat 1
  | n + 1 => npow a n * a

instance (priority := low) instPowCSemi {K : Type u} [CSemi K] : HPow K Nat K := ⟨npow⟩

section Semi
variable {K : Type u} [CSemi K]
end Semi
section Sound
variable {K : Type u} [CSemi K] (l : List K)
end Sound
section Cancel
variable {K : Type u} [CSemi K] (l : List K)
end Cancel
inductive Ex where
  | num (n : Nat)
  | var (i : Nat)
  | add (a b : Ex)
  | mul (a b : Ex)
  | neg (a : Ex)
  | sub (a b : Ex)
  | pow (a : Ex) (n : Nat)

section Ring
variable {K : Type u} [CRing K]
end Ring
end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
class ORing (K : Type u) extends CRing K, LE K, LT K where
  lt_irrefl : ∀ a : K, ¬ a < a
  lt_trans : ∀ {a b c : K}, a < b → b < c → a < c
  lt_tri : ∀ a b : K, a < b ∨ a = b ∨ b < a
  le_iff : ∀ {a b : K}, a ≤ b ↔ (a < b ∨ a = b)
  add_lt_add_left : ∀ {a b : K} (c : K), a < b → c + a < c + b
  mul_pos : ∀ {a b : K}, nat 0 < a → nat 0 < b → nat 0 < a * b
  zero_lt_one : (nat 0 : K) < nat 1

class OField (K : Type u) extends ORing K, Inv K where
  mul_inv : ∀ a : K, a ≠ nat 0 → a * a⁻¹ = nat 1

end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
class Ops (K : Type u) extends Add K, Mul K, Sub K, Neg K where
  num : Nat → K

instance (priority := low) opsOfCRing {K : Type u} [CRing K] : Ops K := ⟨CSemi.nat⟩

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
end M3
end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
structure Cx (K : Type u) where
  re : K
  im : K

end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
structure QE (p q : Int) where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int

namespace QE
variable {p q : Int}
end QE
end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
section Raw
variable {K : Type u} [Ops K]
end Raw
structure Su2Gate {K : Type u} [CRing K] (c s P Q fi : K) : Prop where
  circle : s * s + c * c = 1
  axes : P * P + Q * Q = 1
  closure : 8 * (1 - c) * ((1 + c) * (1 + c)) * (P * P * (Q * Q)) = 1
  inv : fi * (1 + c) = 1

end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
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
end NRing
end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecAlg
structure M2 (K : Type u) where
  a11 : K
  a12 : K
  a21 : K
  a22 : K

end HigherRankBarrington.SpecAlg

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
section Semi
variable {K : Type u} [CSemi K]
open CSemi
def lk : List K → Nat → K
  | [], _ => nat 0
  | x :: _, 0 => x
  | _ :: l, i + 1 => lk l i

def evM (l : List K) : List Nat → K
  | [] => nat 1
  | i :: m => lk l i * evM l m

def evP (l : List K) : List (Nat × List Nat) → K
  | [] => nat 0
  | (c, m) :: p => nat c * evM l m + evP l p

end Semi
def mergeAux (x : Nat) (xs : List Nat) (r : List Nat → List Nat) : List Nat → List Nat
  | [] => x :: xs
  | y :: ys => cond (Nat.ble x y) (x :: r (y :: ys)) (y :: mergeAux x xs r ys)

def merge : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, ys => mergeAux x xs (merge xs) ys

def cmpM : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .gt
  | _ :: _, [] => .lt
  | x :: xs, y :: ys => cond (Nat.beq x y) (cmpM xs ys) (cond (Nat.ble x y) .lt .gt)

def addAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat)) :
    List (Nat × List Nat) → List (Nat × List Nat)
  | [] => (c, m) :: p
  | (c', m') :: q => match cmpM m m' with
    | .lt => (c, m) :: r ((c', m') :: q)
    | .eq => (c + c', m) :: r q
    | .gt => (c', m') :: addAux c m p r q

def addP : List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | [], q => q
  | (c, m) :: p, q => addAux c m p (addP p) q

def scaleP (c : Nat) (m : List Nat) : List (Nat × List Nat) → List (Nat × List Nat)
  | [] => []
  | (c', m') :: q => (c * c', merge m m') :: scaleP c m q

def mulS : List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | [], _ => []
  | (c, m) :: p, q => addP (scaleP c m q) (mulS p q)

def altP : Bool → List (Nat × List Nat) → List (Nat × List Nat)
  | _, [] => []
  | true, t :: p => t :: altP false p
  | false, _ :: p => altP true p

def mulGo : Nat → List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | 0, p, q => mulS p q
  | n + 1, p, q => match p with
    | [] => []
    | [(c, m)] => scaleP c m q
    | t :: t' :: p => addP (mulGo n (altP true (t :: t' :: p)) q) (mulGo n (altP false (t :: t' :: p)) q)

def mulP (p q : List (Nat × List Nat)) : List (Nat × List Nat) := mulGo 12 p q

def eqM : List Nat → List Nat → Bool
  | [], [] => true
  | x :: xs, y :: ys => cond (Nat.beq x y) (eqM xs ys) false
  | [], _ :: _ => false
  | _ :: _, [] => false

def eqP : List (Nat × List Nat) → List (Nat × List Nat) → Bool
  | [], [] => true
  | (c, m) :: p, (c', m') :: q => cond (Nat.beq c c') (cond (eqM m m') (eqP p q) false) false
  | [], _ :: _ => false
  | _ :: _, [] => false

section Sound
variable {K : Type u} [CSemi K] (l : List K)
open CSemi
def powP (p : List (Nat × List Nat)) : Nat → List (Nat × List Nat)
  | 0 => [(1, [])]
  | n + 1 => mulP (powP p n) p

end Sound
def consP (c : Nat) (m : List Nat) (p : List (Nat × List Nat)) : List (Nat × List Nat) :=
  match c with
  | 0 => p
  | c + 1 => (c + 1, m) :: p

def cancAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat) × List (Nat × List Nat)) :
    List (Nat × List Nat) → List (Nat × List Nat) × List (Nat × List Nat)
  | [] => ((c, m) :: p, [])
  | (c', m') :: q => match cmpM m m' with
    | .lt => match r ((c', m') :: q) with
      | (a, b) => ((c, m) :: a, b)
    | .eq => match r q with
      | (a, b) => (consP (c - c') m a, consP (c' - c) m b)
    | .gt => match cancAux c m p r q with
      | (a, b) => (a, (c', m') :: b)

def canc : List (Nat × List Nat) → List (Nat × List Nat) →
    List (Nat × List Nat) × List (Nat × List Nat)
  | [], q => ([], q)
  | (c, m) :: p, q => cancAux c m p (canc p) q

section Cancel
variable {K : Type u} [CSemi K] (l : List K)
open CSemi
end Cancel
def numP : Nat → List (Nat × List Nat)
  | 0 => []
  | n + 1 => [(n + 1, [])]

def Ex.nf : Ex → List (Nat × List Nat) × List (Nat × List Nat)
  | .num n => (numP n, [])
  | .var i => ([(1, [i])], [])
  | .add a b => match (Ex.nf a), (Ex.nf b) with
    | (p, n), (p', n') => canc (addP p p') (addP n n')
  | .mul a b => match (Ex.nf a), (Ex.nf b) with
    | (p, n), (p', n') => canc (addP (mulP p p') (mulP n n')) (addP (mulP p n') (mulP n p'))
  | .neg a => match (Ex.nf a) with
    | (p, n) => (n, p)
  | .sub a b => match (Ex.nf a), (Ex.nf b) with
    | (p, n), (p', n') => canc (addP p n') (addP n p')
  | .pow a k => go (Ex.nf a) k
where
  /-- Power loop on signed pairs. -/
  go (a : List (Nat × List Nat) × List (Nat × List Nat)) :
      Nat → List (Nat × List Nat) × List (Nat × List Nat)
    | 0 => ([(1, [])], [])
    | k + 1 => match go a k, a with
      | (p, n), (p', n') => canc (addP (mulP p p') (mulP n n')) (addP (mulP p n') (mulP n p'))

def chk (a b : Ex) : Bool := match a.nf, b.nf with
  | (p, n), (p', n') => eqP (addP p n') (addP p' n)

section Ring
variable {K : Type u} [CRing K]
open CSemi CRing
def Ex.ev (l : List K) : Ex → K
  | .num n => nat n
  | .var i => lk l i
  | .add a b => Ex.ev l a + Ex.ev l b
  | .mul a b => Ex.ev l a * Ex.ev l b
  | .neg a => -Ex.ev l a
  | .sub a b => Ex.ev l a - Ex.ev l b
  | .pow a n => npow (Ex.ev l a) n

def Rp (l : List K) (x : K) (s : List (Nat × List Nat) × List (Nat × List Nat)) : Prop :=
  x + evP l s.2 = evP l s.1

class Lk (l : List K) (i : outParam Nat) (x : K) : Prop where
  eq : lk l i = x

class Rf (l : List K) (e : outParam Ex) (x : K) : Prop where
  eq : e.ev l = x

abbrev X (i : Nat) : Ex := .var i

def monEx : Nat → Nat → Nat → Ex
  | 0, _, _ => .num 1
  | k + 1, i, t => cond (Nat.beq (t % 16) 0) (monEx k (i + 1) (t / 16))
      (.mul (.pow (.var i) (t % 16)) (monEx k (i + 1) (t / 16)))

def termEx (m t : Nat) : Ex :=
  let h := t / 16 ^ m
  cond (Nat.beq (h % 2) 0) (.mul (.num (h / 2)) (monEx m 0 t)) (.neg (.mul (.num (h / 2)) (monEx m 0 t)))

def alt : Bool → List Nat → List Nat
  | _, [] => []
  | true, t :: ts => t :: alt false ts
  | false, _ :: ts => alt true ts

def pkGo (m : Nat) : Nat → List Nat → Ex
  | 0, ts => ts.foldr (fun t e => .add (termEx m t) e) (.num 0)
  | _ + 1, [] => .num 0
  | n + 1, t :: ts => .add (pkGo m n (alt true (t :: ts))) (pkGo m n (alt false (t :: ts)))

def pk (m : Nat) (ts : List Nat) : Ex := pkGo m 8 ts

def RelsHold (l : List K) : List (Ex × Ex × Ex) → Prop
  | [] => True
  | r :: rs => r.2.1.ev l = r.2.2.ev l ∧ RelsHold l rs

def relL : List (Ex × Ex × Ex) → Ex
  | [] => .num 0
  | r :: rs => .add (.mul r.1 r.2.1) (relL rs)

def relR : List (Ex × Ex × Ex) → Ex
  | [] => .num 0
  | r :: rs => .add (.mul r.1 r.2.2) (relR rs)

end Ring
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing ORing
def mkQ (n : Int) (d : Nat) (h : 0 < d) : Rat where
  num := n / (Nat.gcd n.natAbs d : Int)
  den := d / Nat.gcd n.natAbs d
  den_nz := Nat.ne_of_gt (Nat.div_pos (Nat.le_of_dvd h (Nat.gcd_dvd_right _ _))
    (Nat.gcd_pos_of_pos_right _ h))
  reduced := by
    have e : (n / (Nat.gcd n.natAbs d : Int)).natAbs = n.natAbs / Nat.gcd n.natAbs d := by
      have hg : 0 < Nat.gcd n.natAbs d := Nat.gcd_pos_of_pos_right _ h
      have h1 : (Nat.gcd n.natAbs d : Int) * (n / (Nat.gcd n.natAbs d : Int)) = n :=
        Int.mul_ediv_cancel' (Int.ofNat_dvd_left.2 (Nat.gcd_dvd_left _ _))
      have h1 := congrArg Int.natAbs h1
      rw [Int.natAbs_mul] at h1
      have h1 : Nat.gcd n.natAbs d * (n / (Nat.gcd n.natAbs d : Int)).natAbs = n.natAbs := h1
      exact (Nat.div_eq_of_eq_mul_right hg h1.symm).symm
    show Nat.gcd _ _ = 1
    rw [e]; exact Nat.gcd_div_gcd_div_gcd_of_pos_right h

def Rep (a : Rat) (n : Int) (d : Nat) : Prop := a.num * (d : Int) = n * (a.den : Int) ∧ 0 < d

def ratAdd (a b : Rat) : Rat :=
  mkQ (a.num * (b.den : Int) + b.num * (a.den : Int)) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))

def ratMul (a b : Rat) : Rat :=
  mkQ (a.num * b.num) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))

def ratInv (a : Rat) : Rat :=
  match a.num with
  | .ofNat 0 => mkQ 0 1 Nat.one_pos
  | .ofNat (k + 1) => mkQ (a.den : Int) (k + 1) (Nat.succ_pos k)
  | .negSucc k => mkQ (-(a.den : Int)) (k + 1) (Nat.succ_pos k)

def ratNat (n : Nat) : Rat := mkQ n 1 Nat.one_pos

end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
def ic : Int → K
  | .ofNat n => nat n
  | .negSucc n => -nat (n + 1)

def peval : List Int → K → K
  | [], _ => 0
  | c :: cs, x => ic c + x * peval cs x

def icEx : Int → Ex
  | .ofNat n => .num n
  | .negSucc n => .neg (.num (n + 1))

def pevEx : List Int → Ex → Ex
  | [], _ => .num 0
  | c :: cs, x => .add (icEx c) (.mul x (pevEx cs x))

def padd : List Int → List Int → List Int
  | [], q => q
  | a :: p, [] => a :: p
  | a :: p, b :: q => (a + b) :: padd p q

def psmul (k : Int) : List Int → List Int
  | [] => []
  | a :: p => k * a :: psmul k p

def pmul : List Int → List Int → List Int
  | [], _ => []
  | a :: p, q => padd (psmul a q) (0 :: pmul p q)

def hev : List Int → K → K → K
  | [], _, _ => 0
  | c :: cs, y, z => ic c * npow z cs.length + y * hev cs y z

def mulLin (p q : Int) (cs : List Int) : List Int :=
  padd (psmul q (cs ++ [0])) (psmul p (0 :: cs))

def dpow (d : Int) : Nat → List Int
  | 0 => [1]
  | n + 1 => mulLin d d (dpow d n)

def bform (a b d : Int) : List Int → List Int
  | [] => []
  | c :: cs => padd (psmul c (dpow d cs.length)) (mulLin b a (bform a b d cs))

variable (y z : K)
end
def allPos : List Int → Bool
  | [] => true
  | .ofNat (_ + 1) :: cs => allPos cs
  | _ => false

def posOn (p : List Int) (a b d : Int) : Bool :=
  !p.isEmpty && decide (0 < d) && decide (a < b) && allPos (bform a b d p)

section
variable {K : Type u} [ORing K]
def posChain (p : List Int) (d a : Int) : List Int → Bool
  | [] => true
  | b :: bs => posOn p a b d && posChain p d b bs

def lastOf (a : Int) : List Int → Int
  | [] => a
  | b :: bs => lastOf b bs

def pdd : List Int → K → K → K
  | [], _, _ => 0
  | _ :: cs, x, y => peval cs y + x * pdd cs x y

def loMul (a b l : Int) : Int := cond (decide (0 ≤ l)) (l * a) (l * b)

def hiMul (a b h : Int) : Int := cond (decide (0 ≤ h)) (h * b) (h * a)

def pevalBox (a b d : Int) : List Int → Int × Int × Int
  | [] => (1, 0, 0)
  | c :: cs =>
    let r := pevalBox a b d cs
    (r.1 * d, c * (r.1 * d) + loMul a b r.2.1, c * (r.1 * d) + hiMul a b r.2.2)

def pddBox (a b d : Int) : List Int → Int × Int
  | [] => (1, 0)
  | _ :: cs =>
    let r := pevalBox a b d cs
    let q := pddBox a b d cs
    (r.1 * q.1 * d, r.2.1 * q.1 * d + r.1 * loMul a b q.2)

def incOn (p : List Int) (a b d : Int) : Bool :=
  decide (0 < d) && decide (0 ≤ a) && decide (0 < (pddBox a b d p).2)

def pflip : List Int → List Int
  | [] => []
  | c :: cs => c :: psmul (-1) (pflip cs)

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
namespace M3
open HigherRankBarrington.M3
variable {K : Type u} [Ops K]
open Ops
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

def add (A B : M3 K) : M3 K :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a13 + B.a13, A.a21 + B.a21, A.a22 + B.a22, A.a23 + B.a23,
    A.a31 + B.a31, A.a32 + B.a32, A.a33 + B.a33⟩

def sub (A B : M3 K) : M3 K :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a13 - B.a13, A.a21 - B.a21, A.a22 - B.a22, A.a23 - B.a23,
    A.a31 - B.a31, A.a32 - B.a32, A.a33 - B.a33⟩

def tr (A : M3 K) : M3 K := ⟨A.a11, A.a21, A.a31, A.a12, A.a22, A.a32, A.a13, A.a23, A.a33⟩

def trace (A : M3 K) : K := A.a11 + A.a22 + A.a33

def second (A : M3 K) : K :=
  (A.a11 * A.a22 - A.a12 * A.a21) + (A.a11 * A.a33 - A.a13 * A.a31)
    + (A.a22 * A.a33 - A.a23 * A.a32)

def det (A : M3 K) : K :=
  A.a11 * (A.a22 * A.a33 - A.a23 * A.a32) - A.a12 * (A.a21 * A.a33 - A.a23 * A.a31)
    + A.a13 * (A.a21 * A.a32 - A.a22 * A.a31)

def normSq (A : M3 K) : K :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a13 * A.a13 + (A.a21 * A.a21 + A.a22 * A.a22 + A.a23 * A.a23)
    + (A.a31 * A.a31 + A.a32 * A.a32 + A.a33 * A.a33)

def cols (a b c : K × K × K) : M3 K :=
  ⟨a.1, b.1, c.1, a.2.1, b.2.1, c.2.1, a.2.2, b.2.2, c.2.2⟩

end M3
section
variable {K : Type u} [Ops K]
open Ops
def cross (u v : K × K × K) : K × K × K :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1, u.2.2 * v.1 - u.1 * v.2.2, u.1 * v.2.1 - u.2.1 * v.1)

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

def rotZ (C S : K) : M3 K := ⟨C, -S, num 0, S, C, num 0, num 0, num 0, num 1⟩

end
def M3.c1 {K : Type u} (A : M3 K) : K × K × K := (A.a11, A.a21, A.a31)

def M3.c2 {K : Type u} (A : M3 K) : K × K × K := (A.a12, A.a22, A.a32)

def M3.c3 {K : Type u} (A : M3 K) : K × K × K := (A.a13, A.a23, A.a33)

section
variable {K : Type u} [CRing K] (l : List K)
def M3.ev (A : M3 Ex) : M3 K :=
  ⟨A.a11.ev l, A.a12.ev l, A.a13.ev l, A.a21.ev l, A.a22.ev l, A.a23.ev l, A.a31.ev l, A.a32.ev l,
    A.a33.ev l⟩

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
def M3.zero {K : Type u} [Ops K] : M3 K := ⟨Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 0,
  Ops.num 0, Ops.num 0, Ops.num 0⟩

def M3.smul {K : Type u} [Ops K] (k : K) (A : M3 K) : M3 K :=
  ⟨k * A.a11, k * A.a12, k * A.a13, k * A.a21, k * A.a22, k * A.a23, k * A.a31, k * A.a32, k * A.a33⟩

end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
def Cx.normSq (z : Cx K) : K := z.re * z.re + z.im * z.im

def Cx.conj (z : Cx K) : Cx K := ⟨z.re, -z.im⟩

def Cx.ofK (x : K) : Cx K := ⟨x, 0⟩

def mulRoot (z : K) : K → List K → List K
  | prev, [] => [prev]
  | prev, a :: p => (prev - z * a) :: mulRoot z a p

def fromRoots : List K → List K
  | [] => [1]
  | z :: zs => mulRoot z 0 (fromRoots zs)

def padZeros : Nat → List K → List K
  | 0, p => p
  | n + 1, p => 0 :: padZeros n p

def prodNeg : List K → K
  | [] => 1
  | z :: zs => -z * prodNeg zs

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing
namespace QE
open HigherRankBarrington.QE
variable {p q : Int}
def mul (a b : QE p q) : QE p q :=
  let d4 := a.c1 * b.c3 + a.c2 * b.c2 + a.c3 * b.c1
  let d5 := a.c2 * b.c3 + a.c3 * b.c2
  let d6 := a.c3 * b.c3
  ⟨a.c0 * b.c0 + q * (d4 + p * d6), a.c0 * b.c1 + a.c1 * b.c0 + q * d5,
    a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 + (p * (d4 + p * d6) + q * d6),
    a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0 + p * d5⟩

def beq (a b : QE p q) : Bool :=
  decide (a.c0 = b.c0) && decide (a.c1 = b.c1) && decide (a.c2 = b.c2) && decide (a.c3 = b.c3)

end QE
section
variable {R : Type u} [CRing R]
def rowComb : List R → List (List R) → List R
  | r :: rs, b :: bs => match rs with
    | [] => b.map (r * ·)
    | _ :: _ => List.zipWith (· + ·) (b.map (r * ·)) (rowComb rs bs)
  | _, _ => []

def mmulL (A B : List (List R)) : List (List R) := A.map (rowComb · B)

def maddL (A B : List (List R)) : List (List R) := List.zipWith (List.zipWith (· + ·)) A B

def msubL (A B : List (List R)) : List (List R) := List.zipWith (List.zipWith (· - ·)) A B

def msmulL (k : R) (A : List (List R)) : List (List R) := A.map (·.map (k * ·))

def kronL (G H : List (List R)) : List (List R) :=
  G.flatMap fun g => H.map fun h => g.flatMap fun x => h.map (x * ·)

def diagL (n : Nat) (k : R) : List (List R) :=
  (List.range n).map fun i => (List.range n).map fun j => cond (Nat.beq i j) k 0

def transL (n : Nat) (A : List (List R)) : List (List R) :=
  (List.range n).map fun j => A.map fun r => r.getD j 0

def traceL (A : List (List R)) : R :=
  (List.range A.length).foldr (fun i t => (A.getD i []).getD i 0 + t) 0

def subL (A : List (List R)) (rs cs : List Nat) : List (List R) :=
  rs.map fun r => cs.map fun c => (A.getD r []).getD c 0

def detL : Nat → List (List R) → R
  | 0, _ => 1
  | n + 1, A => match A with
    | [] => 1
    | r :: rs => (List.range (n + 1)).foldr (fun j t =>
        r.getD j 0 * detL n (rs.map (·.eraseIdx j)) - t) 0

def HasRank (A : List (List R)) (r : Nat) : Prop :=
  (∃ (N : R) (B C : List (List R)), N ≠ 0 ∧ C.length = r ∧ msmulL N A = mmulL B C) ∧
    ∃ rs cs : List Nat, rs.length = r ∧ cs.length = r ∧ detL r (subL A rs cs) ≠ 0

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing
def gateL {R : Type u} [CRing R] (a a' b b' P P' Q Q' : List (List R)) : List (List R) :=
  let ad (G H : List (List R)) := kronL G (transL 3 H)
  let ba := mmulL b a
  let ba' := mmulL a' b'
  maddL (msubL (ad (mmulL (mmulL ba b') P) (mmulL P' (mmulL b ba'))) (ad (mmulL ba P) (mmulL P' ba')))
    (msubL (ad (mmulL ba Q) (mmulL Q' ba')) (ad (mmulL b Q) (mmulL Q' b')))

abbrev Q8 : Type := QE 4 (-2)

def htA : List (List Q8) := [[⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩]]

def htB : List (List Q8) := [[⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨1, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨-1, 0, 0, 0⟩]]

def htP : List (List Q8) := [[⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨4, 0, 0, 0⟩],
    [⟨0, -2, 0, 0⟩, ⟨0, 6, 0, -2⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, -6, 0, 2⟩, ⟨0, -2, 0, 0⟩, ⟨0, 0, 0, 0⟩]]

def htQ : List (List Q8) := [[⟨0, -2, 0, 1⟩, ⟨0, 4, 0, -1⟩, ⟨-4, 0, 2, 0⟩],
    [⟨0, 2, 0, -1⟩, ⟨0, -4, 0, 1⟩, ⟨-4, 0, 2, 0⟩],
    [⟨0, -6, 0, 2⟩, ⟨0, -2, 0, 0⟩, ⟨0, 0, 0, 0⟩]]

def htS : List (List Q8) := gateL htA htA htB htB htP (transL 3 htP) htQ (transL 3 htQ)

abbrev Q12 : Type := QE 1 (-1)

def swA : List (List Q12) := [[⟨-3, 0, 0, 4⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-3, 0, 0, -4⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩]]

def swA' : List (List Q12) := [[⟨-3, 0, 0, -4⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨-3, 0, 0, 4⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩]]

def swW : List (List Q12) := [[⟨9, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩, ⟨2, 0, 0, 0⟩],
    [⟨25, 0, 0, 0⟩, ⟨-11, 0, 0, 0⟩, ⟨2, 0, 0, 0⟩],
    [⟨25, 0, 0, 0⟩, ⟨5, 0, 0, 0⟩, ⟨-14, 0, 0, 0⟩]]

def swCore : List (List Q12) :=
  mmulL (msubL (diagL 9 256) (kronL swW (transL 3 swW))) (msubL (diagL 9 25) (kronL swA' (transL 3 swA)))

def rtA : List (List Q12) := [[⟨0, 0, 0, 1⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, -1⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩]]

def rtA' : List (List Q12) := [[⟨0, 0, 0, -1⟩, ⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 1⟩, ⟨0, 0, 0, 0⟩],
    [⟨0, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩, ⟨1, 0, 0, 0⟩]]

def rtW : List (List Q12) := [[⟨-1, 0, 0, 0⟩, ⟨2, -2, 0, 1⟩, ⟨1, 2, 0, -1⟩],
    [⟨1, 0, 0, 0⟩, ⟨0, -2, 0, 1⟩, ⟨1, 2, 0, -1⟩],
    [⟨1, 0, 0, 0⟩, ⟨2, -2, 0, 1⟩, ⟨-1, 2, 0, -1⟩]]

def rtB : List (List Q12) := mmulL (mmulL rtW rtA) rtW

def rtB' : List (List Q12) := mmulL (mmulL rtW rtA') rtW

def rtP : List (List Q12) := [[⟨0, 1, 0, 0⟩, ⟨1, -2, 1, 0⟩, ⟨1, 1, -1, 0⟩],
    [⟨0, -1, 0, 1⟩, ⟨0, 0, -1, 0⟩, ⟨0, -1, -1, -1⟩],
    [⟨-2, 4, 0, -2⟩, ⟨2, -4, 4, -2⟩, ⟨0, 0, -4, 4⟩]]

def rtP' : List (List Q12) := [[⟨0, 8, 0, -8⟩, ⟨8, -16, 8, 0⟩, ⟨4, 0, 0, 0⟩],
    [⟨0, -8, 0, 8⟩, ⟨-8, 0, 8, 0⟩, ⟨0, 4, 4, 0⟩],
    [⟨8, 0, -8, 8⟩, ⟨-16, 8, 16, -16⟩, ⟨-4, 0, 4, -4⟩]]

def rtQ : List (List Q12) := [[⟨6, -3, -1, 2⟩, ⟨-1, 7, -7, 1⟩, ⟨-5, -6, 6, -1⟩],
    [⟨6, 1, -1, 0⟩, ⟨1, 3, -3, 1⟩, ⟨-3, -2, 6, 1⟩],
    [⟨10, -9, -1, 6⟩, ⟨-3, 11, -13, 5⟩, ⟨-3, -4, 12, -9⟩]]

def rtQ' : List (List Q12) := [[⟨3, -6, 2, 2⟩, ⟨2, -4, 6, -3⟩, ⟨1, 6, -4, -3⟩],
    [⟨-2, 3, 3, -2⟩, ⟨3, -1, -1, -1⟩, ⟨-5, -4, 4, 7⟩],
    [⟨-7, 2, 7, -7⟩, ⟨-3, 3, 2, -4⟩, ⟨4, -1, -3, 5⟩]]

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

end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section Raw
variable {K : Type u} [Ops K]
open Ops
def dAx (P Q : K) : K := P * P - Q * Q

def rotA (c s P Q : K) : M3 K := rotXY c (s * P) (s * Q)

def rotB (c s P Q : K) : M3 K := rotXY c (s * P) (-(s * Q))

def axY (c s P Q : K) : K := num 4 * (c * (s * s)) * (num 1 + dAx P Q) * Q

def axZ (c s P Q : K) : K := num 4 * (P * Q) * s * (dAx P Q * (s * s) - c * c)

def frameG (c s P Q : K) : M3 K :=
  ⟨num 1, num 0, num 0, num 0, axZ c s P Q, axY c s P Q, num 0, -axY c s P Q, axZ c s P Q⟩

def frameA (P Q : K) : M3 K := ⟨num 0, Q, P, num 0, -P, Q, num 1, num 0, num 0⟩

def gateU (c s P Q : K) : M3 K :=
  ((frameG c s P Q).tr.mul
    ((((rotB c s P Q).mul (rotA c s P Q)).mul (rotB c s P Q).tr).sub
      ((rotB c s P Q).mul (rotA c s P Q)))).mul (frameA P Q)

def gateV (c s P Q : K) : M3 K :=
  ((frameG c s P Q).tr.mul
    (((rotB c s P Q).mul (rotA c s P Q)).sub (rotB c s P Q))).mul (frameA P (-Q))

def gateS (c s P Q C S K' L : K) : M3 K :=
  ((gateU c s P Q).mul (rotZ C S)).add ((gateV c s P Q).mul (rotZ K' L))

def qmul (a b : K × K × K × K) : K × K × K × K :=
  (a.1 * b.1 - a.2.1 * b.2.1 - a.2.2.1 * b.2.2.1 - a.2.2.2 * b.2.2.2,
   a.1 * b.2.1 + a.2.1 * b.1 + a.2.2.1 * b.2.2.2 - a.2.2.2 * b.2.2.1,
   a.1 * b.2.2.1 - a.2.1 * b.2.2.2 + a.2.2.1 * b.1 + a.2.2.2 * b.2.1,
   a.1 * b.2.2.2 + a.2.1 * b.2.2.1 - a.2.2.1 * b.2.1 + a.2.2.2 * b.1)

def commQ (c s P Q : K) : K × K × K × K :=
  qmul (qmul (c, s * P, s * Q, num 0) (c, s * P, -(s * Q), num 0))
    (qmul (c, -(s * P), -(s * Q), num 0) (c, -(s * P), s * Q, num 0))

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
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
def det3 {K : Type u} [Ops K] (x y w : K × K × K) : K := (M3.cols x y w).det

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
def minC {K : Type u} [Ops K] (x y w : K × K × K) : K :=
  (x.1 * w.2.2 - w.1 * x.2.2) + (y.2.1 * w.2.2 - w.2.1 * y.2.2)

def minS {K : Type u} [Ops K] (x y w : K × K × K) : K :=
  (y.1 * w.2.2 - w.1 * y.2.2) - (x.2.1 * w.2.2 - w.2.1 * x.2.2)

def min2 {K : Type u} [Ops K] (x y : K × K × K) : K := x.1 * y.2.1 - y.1 * x.2.1

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
def n9 : List Int := [-1, -3, 28, 44, -200, 20, 260, -124, -96, 64]

def brA : List Int := [1, 2, -3, -4, 2, 2]

def brB : List Int := [1, 2, -9, 0, 6, -2]

def windowP : List Int := [1, 2, -2, -2]

def traceF {K : Type u} [Ops K] (c s Q fi d C S C' S' : K) : K :=
  C * (s * Q * (Ops.num 2 * c * (Ops.num 2 * (c * c) + c - Ops.num 2) * fi
      + Ops.num 2 * (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d))
    + S * (-(Ops.num 2 * Q * (c - Ops.num 1) * (Ops.num 1 + c) * (Ops.num 1 + d) * (Ops.num 2 * c + Ops.num 1)))
    + C' * (s * Q * (Ops.num 2 * c * (c + Ops.num 2) * fi + Ops.num 2 * (c - Ops.num 1) * d))
    + S' * (Ops.num 2 * Q * (c - Ops.num 1) * (Ops.num 1 + c) * (Ops.num 1 + d)) + Ops.num 4 * c * fi

def secondF {K : Type u} [Ops K] (c s Q fi d C S C' S' : K) : K :=
  (S * C' - C * S') * (s * (Ops.num 2 * (c * c) * (Ops.num 2 * c + Ops.num 3) * (fi * fi)
      + Ops.num 2 * (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d * fi))
    + (C * (Ops.num 8 * Q * s * ((Ops.num 2 * (c * c * c) + c * c - c - Ops.num 1) * fi
          + (c - Ops.num 1) * (Ops.num 2 * c + Ops.num 1) * d))
      + S * (-(Ops.num 8 * Q * c * (c - Ops.num 1) * (Ops.num 1 + d) * (Ops.num 2 * c + Ops.num 1)))
      + C' * (-(Ops.num 8 * Q * s * ((c * c - c - Ops.num 1) * fi + (c - Ops.num 1) * d)))
      + S' * (Ops.num 8 * Q * c * (c - Ops.num 1) * (Ops.num 1 + d)))

def gaugeB {K : Type u} [Ops K] (c d : K) : K :=
  (Ops.num 1 + d) * (Ops.num 2 * (c * c * c) - Ops.num 2 * c - Ops.num 1) + c * c * (d + Ops.num 2)

end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
def InBracket (a b : Int) (c : K) : Prop := ic a < ic 1000 * c ∧ ic 1000 * c < ic b

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
def curve12 : List Int := [4, -7, -72, 224, 1920, -160, -14336, -18176, 20736, 66304, 61440, 25600, 4096]

def curve13 : List Int :=
  [4, 9, 8, 98, 672, -512, -8864, -13856, 11712, 57984, 73984, 47104, 15360, 2048]

def quintic : List Int := [-8, 97, -400, 744, -648, 216]

def quartic : List Int := [1293586841, -7835725264, 17141405032, -16327627656, 5760371736]

def gapNum : List Int := [4, -11, -20, 28, 48, 16]

def gapDen : List Int := [0, -48, -32, 144, 192, 64]

def bezoutA : List Int :=
  [-357216811368447582421, 1758122497991847144680, -2735981354705153871104, 1399392235549944867336]

def bezoutB : List Int :=
  [-2209155504616, 24277206671933, -82881878007848, 111278427567936, -52473822303816]

section
variable {K : Type u} [ORing K]
def InWindow (d : K) : Prop := ic (-150) < ic 100 * d ∧ ic 100 * d < ic 50

end
section
variable {K : Type u} [CRing K]
def swapClosure {K : Type u} [Ops K] (s w T : K) : K :=
  Ops.num 2 * (Ops.num 8 * s * (Ops.num 1 - s) * ((Ops.num 1 - Ops.num 2 * s) * (Ops.num 1 - Ops.num 2 * s)) * ((T + Ops.num 1) * (T + Ops.num 1))
      + Ops.num 64 * T * (T + Ops.num 1) * (s * s) * w - Ops.num 32 * T * (Ops.num 2 * T + Ops.num 4) * s * w
      + Ops.num 16 * T * (Ops.num 2 * T + Ops.num 4) * w - Ops.num 32 * (T * T) * (w * w))
    - (T + Ops.num 1) * (T + Ops.num 1) * (T + Ops.num 1)

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
attribute [-instance] HigherRankBarrington.opsOfCRing
namespace NRing
open HigherRankBarrington.NRing
variable {R : Type u} [NRing R]
def conj (g x g' : R) : R := g * x * g'

def gateOp (A B B' P Q : R) : R := (B * A * B' * P - B * A * P) + (B * A * Q - B * Q)

end NRing
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
def hMat {K : Type u} [Ops K] : M3 K :=
  ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, -Ops.num 2⟩

def tiltM {K : Type u} [Ops K] (v w : K) : M3 K :=
  ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, v, -w, Ops.num 0, w, v⟩

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
def M3.one {K : Type u} [Ops K] : M3 K := ⟨Ops.num 1, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1, Ops.num 0,
  Ops.num 0, Ops.num 0, Ops.num 1⟩

def M3.neg {K : Type u} [Ops K] (A : M3 K) : M3 K :=
  ⟨-A.a11, -A.a12, -A.a13, -A.a21, -A.a22, -A.a23, -A.a31, -A.a32, -A.a33⟩

variable {c s P Q : K}
def adjointU (a b p z : M3 K) : M3 K :=
  (p.tr.mul ((((b.mul a.tr).mul b.tr).mul z).mul ((b.mul a).mul b.tr) |>.sub
    (((a.tr.mul b.tr).mul z).mul (b.mul a)))).mul p

def adjointV (a b q z : M3 K) : M3 K :=
  (q.tr.mul ((((a.tr.mul b.tr).mul z).mul (b.mul a)).sub ((b.tr.mul z).mul b))).mul q

def transported (a b : M3 K) : M3 K := (((b.mul a).mul hMat).mul a.tr).mul b.tr

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [Ops K]
open Ops
def sel3 {A : Type u} (a b c : A) : Nat → A
  | 0 => a
  | 1 => b
  | _ => c

def offPair : Nat → Nat × Nat
  | 0 => (0, 1)
  | 1 => (0, 2)
  | 2 => (1, 0)
  | 3 => (1, 2)
  | 4 => (2, 0)
  | _ => (2, 1)

def outPair : Nat → Nat × Nat
  | 0 => (0, 0)
  | 1 => (1, 1)
  | 2 => (2, 2)
  | n + 3 => offPair n

def delta (i j : Nat) : K := cond (Nat.beq i j) (num 1) (num 0)

def blockEntry (n : K) (D D' : Nat → Nat → K) (t l : Nat → K) (r c : Nat) : K :=
  let j := (outPair r).1
  let k := (outPair r).2
  let p := (offPair c).1
  let q := (offPair c).2
  n * (delta j p * delta k q) * ((t j - t k) * l p) - t j * D j p * D' q k * (l p - l q)

def det2 (M : Nat → Nat → K) (a b i j : Nat) : K := M a i * M b j - M a j * M b i

def det3' (M : Nat → Nat → K) (a b c i j k : Nat) : K :=
  M a i * det2 M b c j k - M a j * det2 M b c i k + M a k * det2 M b c i j

def det4 (M : Nat → Nat → K) (a b c d i j k l : Nat) : K :=
  M a i * det3' M b c d j k l - M a j * det3' M b c d i k l + M a k * det3' M b c d i j l
    - M a l * det3' M b c d i j k

def det5 (M : Nat → Nat → K) (a b c d e i j k l m : Nat) : K :=
  M a i * det4 M b c d e j k l m - M a j * det4 M b c d e i k l m + M a k * det4 M b c d e i j l m
    - M a l * det4 M b c d e i j k m + M a m * det4 M b c d e i j k l

def M3.at (A : M3 K) (r c : Nat) : K :=
  sel3 (sel3 A.a11 A.a12 A.a13) (sel3 A.a21 A.a22 A.a23) (sel3 A.a31 A.a32 A.a33) r c

def swapD (h i : K) : M3 K :=
  ⟨h + i, h - i, num 2, h - i, h + i, num 2, num 1 - h * h, num 1 - h * h, -(num 2 * h)⟩

def swapD' (h i : K) : M3 K :=
  ⟨h - i, h + i, num 2, h + i, h - i, num 2, num 1 - h * h, num 1 - h * h, -(num 2 * h)⟩

def swapM (h i x y z : K) : Nat → Nat → K :=
  blockEntry (num 4) (swapD h i).at (swapD' h i).at (sel3 y x z) (sel3 x y z)

def cycD : M3 K := ⟨num 2, num 2, -num 1, -num 1, num 2, num 2, num 2, -num 1, num 2⟩

def cycM (x y z : K) : Nat → Nat → K :=
  blockEntry (num 9) (cycD : M3 K).at (cycD : M3 K).tr.at (sel3 y z x) (sel3 x y z)

def cycTrace (x y z x' y' z' : K) : K :=
  let o := num 0
  (((⟨x, o, o, o, y, o, o, o, z⟩ : M3 K).mul ((cycD.mul ⟨x, o, o, o, y, o, o, o, z⟩).mul cycD.tr)).mul
    ((⟨x', o, o, o, y', o, o, o, z'⟩ : M3 K).mul ((cycD.mul ⟨x', o, o, o, y', o, o, o, z'⟩).mul cycD.tr))).trace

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

def tabl (T : List (List Ex)) (r c : Nat) : Ex := (T.getD r []).getD c (.num 0)

def tabCheck (M : Nat → Nat → Ex) (T : List (List Ex)) (rs cs : List Nat) : Bool :=
  rs.all fun r => cs.all fun c => chk (M r c) (tabl T r c)

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
def SchurStable (t D : Cx K) : Prop :=
  D.normSq < 1 ∧ (t - t.conj * D).normSq < (1 - D.normSq) * (1 - D.normSq)

def spin2Contracting : List Int := [0, 0, 0, 3, -1, 1]

def spin1Nilpotent : List Int := [0, -4, 0, 1]

end
end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecDefs
open CSemi CRing ORing
def M2.mul {K : Type u} [CRing K] (A B : M2 K) : M2 K :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,
    A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22⟩

def M2.add {K : Type u} [CRing K] (A B : M2 K) : M2 K :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def M2.scalar {K : Type u} [CRing K] (k : K) : M2 K := ⟨k, 0, 0, k⟩

def planeH {K : Type u} [CRing K] : M2 K := ⟨-1, 1, 1, 1⟩

def planeJ {K : Type u} [CRing K] : M2 K := ⟨0, -2, 2, 0⟩

section
variable {K : Type u} [CRing K]
def planeComb (x y : K) : M2 (Cx K) :=
  ⟨⟨-x, 0⟩, ⟨x, -(2 * y)⟩, ⟨x, 2 * y⟩, ⟨x, 0⟩⟩

end
def offDiag {K : Type u} [CRing K] (v1 v2 : Cx K) : M3 (Cx K) := ⟨0, 0, v1, 0, 0, v2, v1.conj, v2.conj, 0⟩

def sixtyQ : List Int := [4, 2, -3, 2, 4]

section
variable {K : Type u} [CRing K]
def sixty {K : Type u} [Ops K] : M3 K :=
  ⟨Ops.num 2, Ops.num 2, -Ops.num 1, -Ops.num 1, Ops.num 2, Ops.num 2, Ops.num 2, -Ops.num 1, Ops.num 2⟩

def diagUV {K : Type u} [Ops K] (u v : K) : M3 K :=
  ⟨u, Ops.num 0, Ops.num 0, Ops.num 0, v, Ops.num 0, Ops.num 0, Ops.num 0, Ops.num 1⟩

def sixtyTrace {K : Type u} [Ops K] (u v : K) : K :=
  (((diagUV u v).mul ((sixty.tr.mul (diagUV u v)).mul sixty)).mul
    ((diagUV v u).mul ((sixty.tr.mul (diagUV v u)).mul sixty))).trace

def repeatedTrace {K : Type u} [Ops K] (l m r : K) : K :=
  m * m + Ops.num 2 * l + (l - Ops.num 1) * (l - Ops.num 1) * (r * r)

end
def repeatedQ : List Int := [3, 4, -4, -4, 2]

end HigherRankBarrington.SpecDefs

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
section Semi
variable {K : Type u} [CSemi K]
open CSemi
theorem add_zero' (a : K) : a + nat 0 = a :=
  _root_.HigherRankBarrington.add_zero' a

theorem mul_zero' (a : K) : a * nat 0 = nat 0 :=
  _root_.HigherRankBarrington.mul_zero' a

theorem mul_one' (a : K) : a * nat 1 = a :=
  _root_.HigherRankBarrington.mul_one' a

theorem add_mul' (a b c : K) : (a + b) * c = a * c + b * c :=
  _root_.HigherRankBarrington.add_mul' a b c

theorem add_left_comm' (a b c : K) : a + (b + c) = b + (a + c) :=
  _root_.HigherRankBarrington.add_left_comm' a b c

theorem mul_left_comm' (a b c : K) : a * (b * c) = b * (a * c) :=
  _root_.HigherRankBarrington.mul_left_comm' a b c

theorem add_add_comm' (a b c d : K) : (a + b) + (c + d) = (a + c) + (b + d) :=
  _root_.HigherRankBarrington.add_add_comm' a b c d

theorem mul_mul_comm' (a b c d : K) : (a * b) * (c * d) = (a * c) * (b * d) :=
  _root_.HigherRankBarrington.mul_mul_comm' a b c d

theorem nat_add (m n : Nat) : (nat (m + n) : K) = nat m + nat n :=
  _root_.HigherRankBarrington.nat_add m n

theorem nat_mul (m n : Nat) : (nat (m * n) : K) = nat m * nat n :=
  _root_.HigherRankBarrington.nat_mul m n

end Semi
theorem beq_sound : ∀ {x y : Nat}, Nat.beq x y = true → x = y :=
  _root_.HigherRankBarrington.beq_sound

theorem cmpM_eq : ∀ {m n : List Nat}, cmpM m n = .eq → m = n :=
  _root_.HigherRankBarrington.cmpM_eq

theorem eqM_sound : ∀ {m n : List Nat}, eqM m n = true → m = n :=
  _root_.HigherRankBarrington.eqM_sound

theorem eqP_sound : ∀ {p q : List (Nat × List Nat)}, eqP p q = true → p = q :=
  _root_.HigherRankBarrington.eqP_sound

section Sound
variable {K : Type u} [CSemi K] (l : List K)
open CSemi
theorem evM_mergeAux (x : Nat) (xs : List Nat) (r : List Nat → List Nat)
    (hr : ∀ ys, evM l (r ys) = evM l xs * evM l ys) :
    ∀ ys, evM l (mergeAux x xs r ys) = lk l x * evM l xs * evM l ys :=
  _root_.HigherRankBarrington.evM_mergeAux l x xs r hr

theorem evM_merge : ∀ xs ys, evM l (merge xs ys) = evM l xs * evM l ys :=
  _root_.HigherRankBarrington.evM_merge l

theorem evP_addAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat))
    (hr : ∀ q, evP l (r q) = evP l p + evP l q) :
    ∀ q, evP l (addAux c m p r q) = nat c * evM l m + evP l p + evP l q :=
  _root_.HigherRankBarrington.evP_addAux l c m p r hr

theorem evP_addP : ∀ p q, evP l (addP p q) = evP l p + evP l q :=
  _root_.HigherRankBarrington.evP_addP l

theorem evP_scaleP (c : Nat) (m : List Nat) :
    ∀ q, evP l (scaleP c m q) = nat c * evM l m * evP l q :=
  _root_.HigherRankBarrington.evP_scaleP l c m

theorem evP_mulS : ∀ p q, evP l (mulS p q) = evP l p * evP l q :=
  _root_.HigherRankBarrington.evP_mulS l

theorem evP_altP : ∀ p, evP l (altP true p) + evP l (altP false p) = evP l p :=
  _root_.HigherRankBarrington.evP_altP l

theorem evP_mulGo : ∀ n p q, evP l (mulGo n p q) = evP l p * evP l q :=
  _root_.HigherRankBarrington.evP_mulGo l

theorem evP_mulP (p q : List (Nat × List Nat)) : evP l (mulP p q) = evP l p * evP l q :=
  _root_.HigherRankBarrington.evP_mulP l p q

theorem evP_one : evP l [(1, [])] = nat 1 :=
  _root_.HigherRankBarrington.evP_one l

theorem evP_powP (p : List (Nat × List Nat)) : ∀ n, evP l (powP p n) = npow (evP l p) n :=
  _root_.HigherRankBarrington.evP_powP l p

end Sound
section Cancel
variable {K : Type u} [CSemi K] (l : List K)
open CSemi
theorem evP_consP (c : Nat) (m : List Nat) (p : List (Nat × List Nat)) :
    evP l (consP c m p) = nat c * evM l m + evP l p :=
  _root_.HigherRankBarrington.evP_consP l c m p

theorem sub_balance : ∀ c d : Nat, c + (d - c) = c - d + d :=
  _root_.HigherRankBarrington.sub_balance

theorem evP_cancAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat) × List (Nat × List Nat))
    (hr : ∀ q, evP l p + evP l (r q).2 = evP l (r q).1 + evP l q) :
    ∀ q, nat c * evM l m + evP l p + evP l (cancAux c m p r q).2
      = evP l (cancAux c m p r q).1 + evP l q :=
  _root_.HigherRankBarrington.evP_cancAux l c m p r hr

theorem evP_canc : ∀ p q, evP l p + evP l (canc p q).2 = evP l (canc p q).1 + evP l q :=
  _root_.HigherRankBarrington.evP_canc l

end Cancel
section Ring
variable {K : Type u} [CRing K]
open CSemi CRing
theorem add_right_cancel' {a b c : K} (h : a + c = b + c) : a = b :=
  _root_.HigherRankBarrington.add_right_cancel' h

theorem Rp.canc {l : List K} {x : K} {p n} (h : Rp l x (p, n)) : Rp l x (canc p n) :=
  _root_.HigherRankBarrington.Rp.canc h

theorem Rp.add {l : List K} {x y : K} {p n p' n'} (h : Rp l x (p, n)) (h' : Rp l y (p', n')) :
    Rp l (x + y) (addP p p', addP n n') :=
  _root_.HigherRankBarrington.Rp.add h h'

theorem neg_mul' (a b : K) : -a * b = -(a * b) :=
  _root_.HigherRankBarrington.neg_mul' a b

theorem Rp.neg {l : List K} {x : K} {p n} (h : Rp l x (p, n)) : Rp l (-x) (n, p) :=
  _root_.HigherRankBarrington.Rp.neg h

theorem Rp.mul {l : List K} {x y : K} {p n p' n'} (h : Rp l x (p, n)) (h' : Rp l y (p', n')) :
    Rp l (x * y) (addP (mulP p p') (mulP n n'), addP (mulP p n') (mulP n p')) :=
  _root_.HigherRankBarrington.Rp.mul h h'

theorem Rp.one (l : List K) : Rp l (nat 1) ([(1, [])], []) :=
  _root_.HigherRankBarrington.Rp.one l

theorem Rp.powGo {l : List K} {x : K} {s} (h : Rp l x s) : ∀ k, Rp l (npow x k) (Ex.nf.go s k) :=
  _root_.HigherRankBarrington.Rp.powGo h

theorem nf_sound (l : List K) : ∀ e : Ex, Rp l (e.ev l) e.nf :=
  _root_.HigherRankBarrington.nf_sound l

theorem chk_sound (l : List K) {a b : Ex} (h : chk a b = true) : a.ev l = b.ev l :=
  _root_.HigherRankBarrington.chk_sound l h

theorem ring_eq (l : List K) {a b : K} {x y : Ex} [ha : Rf l x a] [hb : Rf l y b]
    (h : chk x y = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.ring_eq l h

theorem lc1 (l : List K) (c : K) {p q : K} (e : p = q) {a b : K} {x y : Ex}
    [ha : Rf l x (a + c * q)] [hb : Rf l y (b + c * p)]
    (h : chk x y = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lc1 l c e h

theorem stepc (c : K) {p q : K} (e : p = q) {a b : K} (h : a + c * q = b + c * p) : a = b :=
  _root_.HigherRankBarrington.stepc c e h

theorem lc2 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    {a b : K} {x y : Ex} [ha : Rf l x (a + (c * q + c' * q'))] [hb : Rf l y (b + (c * p + c' * p'))]
    (h : chk x y = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lc2 l c e c' e' h

theorem lc3 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    (d : K) {r s : K} (f : r = s) {a b : K} {x y : Ex}
    [ha : Rf l x (a + (c * q + c' * q' + d * s))] [hb : Rf l y (b + (c * p + c' * p' + d * r))]
    (h : chk x y = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lc3 l c e c' e' d f h

theorem lc4 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    (d : K) {r s : K} (f : r = s) (d' : K) {r' s' : K} (f' : r' = s') {a b : K} {x y : Ex}
    [ha : Rf l x (a + (c * q + c' * q' + d * s + d' * s'))]
    [hb : Rf l y (b + (c * p + c' * p' + d * r + d' * r'))]
    (h : chk x y = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lc4 l c e c' e' d f d' f' h

theorem lcx1 (l : List K) (c : Ex) {p q a b : K} {x y P Q : Ex} (e : p = q)
    [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    (h : chk (.add x (.mul c Q)) (.add y (.mul c P)) = true := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lcx1 l c e h

theorem lcx2 (l : List K) (c c' : Ex) {p q p' q' a b : K} {x y P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (h : chk (.add x (.add (.mul c Q) (.mul c' Q'))) (.add y (.add (.mul c P) (.mul c' P'))) = true
      := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lcx2 l c c' e e' h

theorem lcx3 (l : List K) (c c' c'' : Ex) {p q p' q' p'' q'' a b : K}
    {x y P Q P' Q' P'' Q'' : Ex} (e : p = q) (e' : p' = q') (e'' : p'' = q'')
    [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    [hp' : Rf l P' p'] [hq' : Rf l Q' q'] [hp'' : Rf l P'' p''] [hq'' : Rf l Q'' q'']
    (h : chk (.add x (.add (.add (.mul c Q) (.mul c' Q')) (.mul c'' Q'')))
      (.add y (.add (.add (.mul c P) (.mul c' P')) (.mul c'' P''))) = true
      := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lcx3 l c c' c'' e e' e'' h

theorem lcx4 (l : List K) (c1 c2 c3 c4 : Ex) {p1 q1 p2 q2 p3 q3 p4 q4 a b : K}
    {x y P1 Q1 P2 Q2 P3 Q3 P4 Q4 : Ex} (e1 : p1 = q1) (e2 : p2 = q2) (e3 : p3 = q3) (e4 : p4 = q4)
    [ha : Rf l x a] [hb : Rf l y b] [hp1 : Rf l P1 p1] [hq1 : Rf l Q1 q1]
    [hp2 : Rf l P2 p2] [hq2 : Rf l Q2 q2] [hp3 : Rf l P3 p3] [hq3 : Rf l Q3 q3]
    [hp4 : Rf l P4 p4] [hq4 : Rf l Q4 q4]
    (h : chk (.add x (.add (.add (.mul c1 Q1) (.mul c2 Q2)) (.add (.mul c3 Q3) (.mul c4 Q4))))
      (.add y (.add (.add (.mul c1 P1) (.mul c2 P2)) (.add (.mul c3 P3) (.mul c4 P4)))) = true
      := by decide +kernel) : a = b :=
  _root_.HigherRankBarrington.lcx4 l c1 c2 c3 c4 e1 e2 e3 e4 h

theorem rel_eq (l : List K) : ∀ rs, RelsHold l rs → (relL rs).ev l = (relR rs).ev l :=
  _root_.HigherRankBarrington.rel_eq l

theorem cert (l : List K) (x y : Ex) (rs : List (Ex × Ex × Ex)) (hr : RelsHold l rs)
    (h : chk (.add x (relR rs)) (.add y (relL rs)) = true := by decide +kernel) :
    x.ev l = y.ev l :=
  _root_.HigherRankBarrington.cert l x y rs hr h

end Ring
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing
section
variable {K : Type u} [ORing K]
open ORing
theorem le_refl (a : K) : a ≤ a :=
  _root_.HigherRankBarrington.le_refl a

theorem le_of_eq {a b : K} (h : a = b) : a ≤ b :=
  _root_.HigherRankBarrington.le_of_eq h

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b :=
  _root_.HigherRankBarrington.le_of_lt h

theorem lt_of_le_of_lt {a b c : K} (h : a ≤ b) (h' : b < c) : a < c :=
  _root_.HigherRankBarrington.lt_of_le_of_lt h h'

theorem lt_of_lt_of_le {a b c : K} (h : a < b) (h' : b ≤ c) : a < c :=
  _root_.HigherRankBarrington.lt_of_lt_of_le h h'

theorem le_trans {a b c : K} (h : a ≤ b) (h' : b ≤ c) : a ≤ c :=
  _root_.HigherRankBarrington.le_trans h h'

theorem not_le_of_lt {a b : K} (h : a < b) : ¬ b ≤ a :=
  _root_.HigherRankBarrington.not_le_of_lt h

theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b :=
  _root_.HigherRankBarrington.ne_of_lt h

theorem ne_of_gt {a b : K} (h : a < b) : b ≠ a :=
  _root_.HigherRankBarrington.ne_of_gt h

theorem lt_or_le (a b : K) : a < b ∨ b ≤ a :=
  _root_.HigherRankBarrington.lt_or_le a b

theorem le_antisymm {a b : K} (h : a ≤ b) (h' : b ≤ a) : a = b :=
  _root_.HigherRankBarrington.le_antisymm h h'

theorem lt_shift (l : List K) {p q a b : K} (h : p < q) {x y : Ex}
    [ha : Rf l x (a + q)] [hb : Rf l y (b + p)] (e : chk x y = true := by decide +kernel) :
    a < b :=
  _root_.HigherRankBarrington.lt_shift l h e

theorem le_shift (l : List K) {p q a b : K} (h : p ≤ q) {x y : Ex}
    [ha : Rf l x (a + q)] [hb : Rf l y (b + p)] (e : chk x y = true := by decide +kernel) :
    a ≤ b :=
  _root_.HigherRankBarrington.le_shift l h e

theorem le_shift1 (l : List K) {s : K} (h : 0 ≤ s) (c : K) {p q : K} (e : p = q) {a b : K}
    {x y : Ex} [ha : Rf l x (a + s + c * p)] [hb : Rf l y (b + c * q)]
    (k : chk x y = true := by decide +kernel) : a ≤ b :=
  _root_.HigherRankBarrington.le_shift1 l h c e k

theorem lt_shift1 (l : List K) {s : K} (h : 0 < s) (c : K) {p q : K} (e : p = q) {a b : K}
    {x y : Ex} [ha : Rf l x (a + s + c * p)] [hb : Rf l y (b + c * q)]
    (k : chk x y = true := by decide +kernel) : a < b :=
  _root_.HigherRankBarrington.lt_shift1 l h c e k

theorem sub_nonneg {a b : K} (h : a ≤ b) : 0 ≤ b - a :=
  _root_.HigherRankBarrington.sub_nonneg h

theorem sub_pos {a b : K} (h : a < b) : 0 < b - a :=
  _root_.HigherRankBarrington.sub_pos h

theorem le_of_sub {a b : K} (h : 0 ≤ b - a) : a ≤ b :=
  _root_.HigherRankBarrington.le_of_sub h

theorem lt_of_sub {a b : K} (h : 0 < b - a) : a < b :=
  _root_.HigherRankBarrington.lt_of_sub h

theorem add_nonneg {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a + b :=
  _root_.HigherRankBarrington.add_nonneg h h'

theorem add_pos {a b : K} (h : 0 < a) (h' : 0 ≤ b) : 0 < a + b :=
  _root_.HigherRankBarrington.add_pos h h'

theorem add_pos' {a b : K} (h : 0 ≤ a) (h' : 0 < b) : 0 < a + b :=
  _root_.HigherRankBarrington.add_pos' h h'

theorem add_le_add {a b c d : K} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d :=
  _root_.HigherRankBarrington.add_le_add h h'

theorem mul_nonneg {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a * b :=
  _root_.HigherRankBarrington.mul_nonneg h h'

theorem mul_ne_zero {a b : K} (h : a ≠ 0) (h' : b ≠ 0) : a * b ≠ 0 :=
  _root_.HigherRankBarrington.mul_ne_zero h h'

theorem eq_zero_of_mul {a b : K} (ha : a ≠ 0) (h : a * b = 0) : b = 0 :=
  _root_.HigherRankBarrington.eq_zero_of_mul ha h

theorem mul_cancel {a b c : K} (ha : a ≠ 0) (h : a * b = a * c) : b = c :=
  _root_.HigherRankBarrington.mul_cancel ha h

theorem sq_nonneg (a : K) : 0 ≤ a * a :=
  _root_.HigherRankBarrington.sq_nonneg a

theorem nonneg_of_mul {c a : K} (hc : 0 < c) (h : 0 ≤ c * a) : 0 ≤ a :=
  _root_.HigherRankBarrington.nonneg_of_mul hc h

theorem pos_of_mul {c a : K} (hc : 0 < c) (h : 0 < c * a) : 0 < a :=
  _root_.HigherRankBarrington.pos_of_mul hc h

theorem le_of_mul_le {c a b : K} (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b :=
  _root_.HigherRankBarrington.le_of_mul_le hc h

theorem lt_of_mul_lt {c a b : K} (hc : 0 < c) (h : c * a < c * b) : a < b :=
  _root_.HigherRankBarrington.lt_of_mul_lt hc h

theorem mul_le_mul_left {a b c : K} (hc : 0 ≤ c) (h : a ≤ b) : c * a ≤ c * b :=
  _root_.HigherRankBarrington.mul_le_mul_left hc h

theorem zero_le_one : (0 : K) ≤ 1 :=
  _root_.HigherRankBarrington.zero_le_one

theorem nat_nonneg : ∀ n : Nat, (nat 0 : K) ≤ nat n :=
  _root_.HigherRankBarrington.nat_nonneg

theorem nat_pos (n : Nat) : (nat 0 : K) < nat (n + 1) :=
  _root_.HigherRankBarrington.nat_pos n

theorem lit_pos (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (0 : K) < (no_index (OfNat.ofNat n) : K) :=
  _root_.HigherRankBarrington.lit_pos n h

theorem lit_ne (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (no_index (OfNat.ofNat n) : K) ≠ 0 :=
  _root_.HigherRankBarrington.lit_ne n h

theorem pow_ne {a : K} (h : a ≠ 0) : ∀ n : Nat, a ^ n ≠ 0 :=
  _root_.HigherRankBarrington.pow_ne h

theorem two_pos : (0 : K) < 2 :=
  _root_.HigherRankBarrington.two_pos

theorem lt_of_sq_lt {a b : K} (hb : 0 ≤ b) (h : a * a < b * b) : a < b :=
  _root_.HigherRankBarrington.lt_of_sq_lt hb h

theorem eq_of_sq_eq {a b : K} (ha : 0 < a) (hb : 0 < b) (h : a * a = b * b) : a = b :=
  _root_.HigherRankBarrington.eq_of_sq_eq ha hb h

theorem eq_zero_of_sq {a : K} (h : a * a = 0) : a = 0 :=
  _root_.HigherRankBarrington.eq_zero_of_sq h

theorem le_lcx1 (l : List K) (c : Ex) {p q s a b : K} {x y S P Q : Ex} (e : p = q) (h : 0 ≤ s)
    [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p] [hq : Rf l Q q]
    (k : chk (.add (.sub y x) (.mul c Q)) (.add S (.mul c P)) = true := by decide +kernel) :
    a ≤ b :=
  _root_.HigherRankBarrington.le_lcx1 l c e h k

theorem lt_lcx1 (l : List K) (c : Ex) {p q s a b : K} {x y S P Q : Ex} (e : p = q) (h : 0 < s)
    [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p] [hq : Rf l Q q]
    (k : chk (.add (.sub y x) (.mul c Q)) (.add S (.mul c P)) = true := by decide +kernel) :
    a < b :=
  _root_.HigherRankBarrington.lt_lcx1 l c e h k

theorem le_lcx2 (l : List K) (c c' : Ex) {p q p' q' s a b : K} {x y S P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') (h : 0 ≤ s) [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p]
    [hq : Rf l Q q] [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (k : chk (.add (.sub y x) (.add (.mul c Q) (.mul c' Q'))) (.add S (.add (.mul c P) (.mul c' P')))
      = true := by decide +kernel) : a ≤ b :=
  _root_.HigherRankBarrington.le_lcx2 l c c' e e' h k

theorem lt_lcx2 (l : List K) (c c' : Ex) {p q p' q' s a b : K} {x y S P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') (h : 0 < s) [ha : Rf l x a] [hb : Rf l y b] [hs : Rf l S s] [hp : Rf l P p]
    [hq : Rf l Q q] [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (k : chk (.add (.sub y x) (.add (.mul c Q) (.mul c' Q'))) (.add S (.add (.mul c P) (.mul c' P')))
      = true := by decide +kernel) : a < b :=
  _root_.HigherRankBarrington.lt_lcx2 l c c' e e' h k

theorem nat_le {m n : Nat} (h : m ≤ n) : (nat m : K) ≤ nat n :=
  _root_.HigherRankBarrington.nat_le h

theorem nat_lt {m n : Nat} (h : m < n) : (nat m : K) < nat n :=
  _root_.HigherRankBarrington.nat_lt h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing ORing
theorem mkQ_rep (n : Int) (d : Nat) (h : 0 < d) : Rep (mkQ n d h) n d :=
  _root_.HigherRankBarrington.mkQ_rep n d h

theorem den_pos (a : Rat) : (0 : Int) < (a.den : Int) :=
  _root_.HigherRankBarrington.den_pos a

theorem rat_den_dvd {a b : Rat} (h : a.num * (b.den : Int) = b.num * (a.den : Int)) :
    a.den ∣ b.den :=
  _root_.HigherRankBarrington.rat_den_dvd h

theorem rat_eq_of_cross {a b : Rat} (h : a.num * (b.den : Int) = b.num * (a.den : Int)) :
    a = b :=
  _root_.HigherRankBarrington.rat_eq_of_cross h

theorem int_cancel {a b c : Int} (hc : 0 < c) (h : c * a = c * b) : a = b :=
  _root_.HigherRankBarrington.int_cancel hc h

theorem Rep.pos {a : Rat} {n : Int} {d : Nat} (h : Rep a n d) : (0 : Int) < (d : Int) :=
  _root_.HigherRankBarrington.Rep.pos h

theorem Rep.uniq {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e)
    (h : n * (e : Int) = m * (d : Int)) : a = b :=
  _root_.HigherRankBarrington.Rep.uniq ha hb h

theorem Rep.self (a : Rat) : Rep a a.num a.den :=
  _root_.HigherRankBarrington.Rep.self a

theorem rat_lt_iff (a b : Rat) : a < b ↔ a.num * (b.den : Int) < b.num * (a.den : Int) :=
  _root_.HigherRankBarrington.rat_lt_iff a b

theorem Rep.lt_iff {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    a < b ↔ n * (e : Int) < m * (d : Int) :=
  _root_.HigherRankBarrington.Rep.lt_iff ha hb

theorem Rep.add {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    Rep (ratAdd a b) (n * (e : Int) + m * (d : Int)) (d * e) :=
  _root_.HigherRankBarrington.Rep.add ha hb

theorem Rep.mul {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    Rep (ratMul a b) (n * m) (d * e) :=
  _root_.HigherRankBarrington.Rep.mul ha hb

theorem Rep.neg {a : Rat} {n : Int} {d : Nat} (ha : Rep a n d) : Rep (Rat.neg a) (-n) d :=
  _root_.HigherRankBarrington.Rep.neg ha

theorem ratNat_rep (n : Nat) : Rep (ratNat n) n 1 :=
  _root_.HigherRankBarrington.ratNat_rep n

theorem ratInv_mul (a : Rat) (h : a ≠ ratNat 0) : ratMul a (ratInv a) = ratNat 1 :=
  _root_.HigherRankBarrington.ratInv_mul a h

theorem rat_lt_tri (a b : Rat) : a < b ∨ a = b ∨ b < a :=
  _root_.HigherRankBarrington.rat_lt_tri a b

theorem rat_irrefl (a : Rat) : ¬ a < a :=
  _root_.HigherRankBarrington.rat_irrefl a

theorem rat_le_iff (a b : Rat) : a ≤ b ↔ (a < b ∨ a = b) :=
  _root_.HigherRankBarrington.rat_le_iff a b

theorem rat_lt_trans {a b c : Rat} (h : a < b) (h' : b < c) : a < c :=
  _root_.HigherRankBarrington.rat_lt_trans h h'

end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem ic_subNatNat (m n : Nat) : ic (K := K) (Int.subNatNat m n) = nat m - nat n :=
  _root_.HigherRankBarrington.ic_subNatNat m n

theorem ic_neg : ∀ a : Int, ic (K := K) (-a) = -ic a :=
  _root_.HigherRankBarrington.ic_neg

theorem ic_add : ∀ a b : Int, ic (K := K) (a + b) = ic a + ic b :=
  _root_.HigherRankBarrington.ic_add

theorem ic_mul : ∀ a b : Int, ic (K := K) (a * b) = ic a * ic b :=
  _root_.HigherRankBarrington.ic_mul

theorem pevEx_ev (l : List K) (x : Ex) : ∀ p : List Int, (pevEx p x).ev l = peval p (x.ev l) :=
  _root_.HigherRankBarrington.pevEx_ev l x

theorem peval_padd (x : K) : ∀ p q, peval (padd p q) x = peval p x + peval q x :=
  _root_.HigherRankBarrington.peval_padd x

theorem peval_psmul (k : Int) (x : K) : ∀ p, peval (psmul k p) x = ic k * peval p x :=
  _root_.HigherRankBarrington.peval_psmul k x

theorem peval_pmul (x : K) : ∀ p q, peval (pmul p q) x = peval p x * peval q x :=
  _root_.HigherRankBarrington.peval_pmul x

theorem length_psmul (k : Int) : ∀ p, (psmul k p).length = p.length :=
  _root_.HigherRankBarrington.length_psmul k

theorem length_padd : ∀ p q, p.length = q.length → (padd p q).length = p.length :=
  _root_.HigherRankBarrington.length_padd

theorem length_snoc : ∀ cs : List Int, (cs ++ [0]).length = cs.length + 1 :=
  _root_.HigherRankBarrington.length_snoc

theorem length_mulLin (p q : Int) (cs : List Int) : (mulLin p q cs).length = cs.length + 1 :=
  _root_.HigherRankBarrington.length_mulLin p q cs

theorem length_dpow (d : Int) : ∀ n, (dpow d n).length = n + 1 :=
  _root_.HigherRankBarrington.length_dpow d

theorem length_bform (a b d : Int) : ∀ p, (bform a b d p).length = p.length :=
  _root_.HigherRankBarrington.length_bform a b d

variable (y z : K)
theorem hev_psmul (k : Int) : ∀ p, hev (psmul k p) y z = ic k * hev p y z :=
  _root_.HigherRankBarrington.hev_psmul y z k

theorem hev_padd : ∀ p q, p.length = q.length → hev (padd p q) y z = hev p y z + hev q y z :=
  _root_.HigherRankBarrington.hev_padd y z

theorem hev_snoc : ∀ cs, hev (cs ++ [0]) y z = z * hev cs y z :=
  _root_.HigherRankBarrington.hev_snoc y z

theorem hev_mulLin (p q : Int) (cs : List Int) :
    hev (mulLin p q cs) y z = (ic p * y + ic q * z) * hev cs y z :=
  _root_.HigherRankBarrington.hev_mulLin y z p q cs

theorem hev_dpow (d : Int) : ∀ n, hev (dpow d n) y z = npow (ic d * (y + z)) n :=
  _root_.HigherRankBarrington.hev_dpow y z d

theorem hev_bform (a b d : Int) (x : K) (h : ic b * y + ic a * z = ic d * (y + z) * x) :
    ∀ p, ic d * (y + z) * hev (bform a b d p) y z = npow (ic d * (y + z)) p.length * peval p x :=
  _root_.HigherRankBarrington.hev_bform y z a b d x h

end
section
variable {K : Type u} [ORing K]
theorem npow_nonneg {z : K} (h : 0 ≤ z) : ∀ n, 0 ≤ npow z n :=
  _root_.HigherRankBarrington.npow_nonneg h

theorem npow_pos {z : K} (h : 0 < z) : ∀ n, 0 < npow z n :=
  _root_.HigherRankBarrington.npow_pos h

theorem allPos_cons {c : Int} {cs : List Int} (h : allPos (c :: cs) = true) :
    (0 : K) < ic c ∧ allPos cs = true :=
  _root_.HigherRankBarrington.allPos_cons h

theorem hev_nonneg {y z : K} (hy : 0 ≤ y) (hz : 0 ≤ z) :
    ∀ cs, allPos cs = true → 0 ≤ hev cs y z :=
  _root_.HigherRankBarrington.hev_nonneg hy hz

theorem hev_pos {y z : K} (hy : 0 ≤ y) (hz : 0 ≤ z) (h0 : 0 < y ∨ 0 < z) :
    ∀ cs, cs ≠ [] → allPos cs = true → 0 < hev cs y z :=
  _root_.HigherRankBarrington.hev_pos hy hz h0

theorem ic_pos {a : Int} (h : 0 < a) : (0 : K) < ic a :=
  _root_.HigherRankBarrington.ic_pos h

theorem ic_lt {a b : Int} (h : a < b) : (ic a : K) < ic b :=
  _root_.HigherRankBarrington.ic_lt h

theorem posOn_sound {p : List Int} {a b d : Int} (h : posOn p a b d = true) {x : K}
    (h1 : ic a ≤ ic d * x) (h2 : ic d * x ≤ ic b) : 0 < peval p x :=
  _root_.HigherRankBarrington.posOn_sound h h1 h2

theorem posChain_sound {p : List Int} {d : Int} {x : K} : ∀ (bs : List Int) (a : Int), bs ≠ [] →
    posChain p d a bs = true → ic a ≤ ic d * x → ic d * x ≤ ic (lastOf a bs) → 0 < peval p x :=
  _root_.HigherRankBarrington.posChain_sound

theorem peval_neg_of {p : List Int} {x : K} (h : 0 < peval (psmul (-1) p) x) : peval p x < 0 :=
  _root_.HigherRankBarrington.peval_neg_of h

theorem peval_sub (x y : K) : ∀ p, peval p y - peval p x = (y - x) * pdd p x y :=
  _root_.HigherRankBarrington.peval_sub x y

theorem ic_le {a b : Int} (h : a ≤ b) : (ic a : K) ≤ ic b :=
  _root_.HigherRankBarrington.ic_le h

theorem loMul_le {a b l : Int} {t v : K} (hl : ic l ≤ v) (hat : ic a ≤ t) (htb : t ≤ ic b)
    (h0 : 0 ≤ t) : ic (loMul a b l) ≤ t * v :=
  _root_.HigherRankBarrington.loMul_le hl hat htb h0

theorem hiMul_ge {a b h : Int} {t v : K} (hh : v ≤ ic h) (hat : ic a ≤ t) (htb : t ≤ ic b)
    (h0 : 0 ≤ t) : t * v ≤ ic (hiMul a b h) :=
  _root_.HigherRankBarrington.hiMul_ge hh hat htb h0

theorem pevalBox_sound {a b d : Int} {x : K} (hd : 0 < d) (h0 : 0 ≤ ic d * x)
    (h1 : ic a ≤ ic d * x) (h2 : ic d * x ≤ ic b) : ∀ p : List Int,
    0 < (pevalBox a b d p).1 ∧
    ic (pevalBox a b d p).2.1 ≤ ic (pevalBox a b d p).1 * peval p x ∧
    ic (pevalBox a b d p).1 * peval p x ≤ ic (pevalBox a b d p).2.2 :=
  _root_.HigherRankBarrington.pevalBox_sound hd h0 h1 h2

theorem pddBox_sound {a b d : Int} {x y : K} (hd : 0 < d) (hx0 : 0 ≤ ic d * x)
    (hx1 : ic a ≤ ic d * x) (hx2 : ic d * x ≤ ic b) (hy0 : 0 ≤ ic d * y)
    (hy1 : ic a ≤ ic d * y) (hy2 : ic d * y ≤ ic b) : ∀ p : List Int,
    0 < (pddBox a b d p).1 ∧ ic (pddBox a b d p).2 ≤ ic (pddBox a b d p).1 * pdd p x y :=
  _root_.HigherRankBarrington.pddBox_sound hd hx0 hx1 hx2 hy0 hy1 hy2

theorem incOn_sound {p : List Int} {a b d : Int} (h : incOn p a b d = true) {x y : K}
    (hx : ic a ≤ ic d * x) (hxy : x < y) (hy : ic d * y ≤ ic b) : peval p x < peval p y :=
  _root_.HigherRankBarrington.incOn_sound h hx hxy hy

theorem peval_pflip (x : K) : ∀ p, peval (pflip p) x = peval p (-x) :=
  _root_.HigherRankBarrington.peval_pflip x

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
namespace M3
open HigherRankBarrington.M3
variable {K : Type u} [Ops K]
open Ops
end M3
section
variable {K : Type u} [CRing K] (l : List K)
theorem M3.ev_mul (A B : M3 Ex) : (A.mul B).ev l = (A.ev l).mul (B.ev l) :=
  _root_.HigherRankBarrington.M3.ev_mul l A B

theorem M3.ev_add (A B : M3 Ex) : (A.add B).ev l = (A.ev l).add (B.ev l) :=
  _root_.HigherRankBarrington.M3.ev_add l A B

theorem M3.ev_sub (A B : M3 Ex) : (A.sub B).ev l = (A.ev l).sub (B.ev l) :=
  _root_.HigherRankBarrington.M3.ev_sub l A B

theorem M3.ev_tr (A : M3 Ex) : A.tr.ev l = (A.ev l).tr :=
  _root_.HigherRankBarrington.M3.ev_tr l A

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
theorem M3.ext' {K : Type u} {A B : M3 K} (h1 : A.a11 = B.a11) (h2 : A.a12 = B.a12) (h3 : A.a13 = B.a13)
    (h4 : A.a21 = B.a21) (h5 : A.a22 = B.a22) (h6 : A.a23 = B.a23) (h7 : A.a31 = B.a31)
    (h8 : A.a32 = B.a32) (h9 : A.a33 = B.a33) : A = B :=
  _root_.HigherRankBarrington.M3.ext' h1 h2 h3 h4 h5 h6 h7 h8 h9

section
variable {K : Type u} [CRing K]
theorem M3.det_mul (A B : M3 K) : (A.mul B).det = A.det * B.det :=
  _root_.HigherRankBarrington.M3.det_mul A B

theorem M3.cayley_hamilton (A : M3 K) :
    (A.mul A).mul A = (((A.mul A).smul A.trace).sub (A.smul A.second)).add
      ⟨A.det, 0, 0, 0, A.det, 0, 0, 0, A.det⟩ :=
  _root_.HigherRankBarrington.M3.cayley_hamilton A

theorem M3.trace_cube (A : M3 K) : ((A.mul A).mul A).trace
    = A.trace * A.trace * A.trace - 3 * (A.trace * A.second) + 3 * A.det :=
  _root_.HigherRankBarrington.M3.trace_cube A

end
section
variable {K : Type u} [ORing K]
theorem eq_zero_or (a : K) : a = 0 ∨ a ≠ 0 :=
  _root_.HigherRankBarrington.eq_zero_or a

theorem mul_eq_zero {a b : K} (h : a * b = 0) : a = 0 ∨ b = 0 :=
  _root_.HigherRankBarrington.mul_eq_zero h

theorem M3.cube_zero_iff (A : M3 K) :
    (A.mul A).mul A = M3.zero ↔ A.trace = 0 ∧ A.second = 0 ∧ A.det = 0 :=
  _root_.HigherRankBarrington.M3.cube_zero_iff A

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
theorem Cx.ext' {K : Type u} {a b : Cx K} (h : a.re = b.re) (h' : a.im = b.im) : a = b :=
  _root_.HigherRankBarrington.Cx.ext' h h'

section
variable {K : Type u} [CRing K]
theorem Cx.normSq_mul (a b : Cx K) : (a * b).normSq = a.normSq * b.normSq :=
  _root_.HigherRankBarrington.Cx.normSq_mul a b

theorem Cx.normSq_neg (a : Cx K) : (-a).normSq = a.normSq :=
  _root_.HigherRankBarrington.Cx.normSq_neg a

theorem Cx.ic_eq : ∀ k : Int, (ic k : Cx K) = ⟨ic k, 0⟩ :=
  _root_.HigherRankBarrington.Cx.ic_eq

theorem mulRoot_zero : ∀ (p : List K) (a : K), mulRoot 0 a p = a :: p :=
  _root_.HigherRankBarrington.mulRoot_zero

theorem mulRoot_pad (z : K) : ∀ (n : Nat) (p : List K), mulRoot z 0 (padZeros n p) = padZeros n (mulRoot z 0 p) :=
  _root_.HigherRankBarrington.mulRoot_pad z

theorem head_fromRoots : ∀ zs : List K, ∃ t, fromRoots zs = prodNeg zs :: t :=
  _root_.HigherRankBarrington.head_fromRoots

end
section
variable {K : Type u} [ORing K]
theorem Cx.normSq_nonneg (z : Cx K) : 0 ≤ z.normSq :=
  _root_.HigherRankBarrington.Cx.normSq_nonneg z

theorem Cx.eq_zero_or (z : Cx K) : z = 0 ∨ 0 < z.normSq :=
  _root_.HigherRankBarrington.Cx.eq_zero_or z

theorem split_zero_roots : ∀ zs : List (Cx K), ∃ (ws : List (Cx K)) (n : Nat),
    (∀ w, w ∈ ws → 0 < w.normSq) ∧ (∀ w, w ∈ ws → w ∈ zs) ∧ (∀ z, z ∈ zs → z = 0 ∨ z ∈ ws) ∧
      fromRoots zs = padZeros n (fromRoots ws) :=
  _root_.HigherRankBarrington.split_zero_roots

theorem prodNeg_small : ∀ ws : List (Cx K), (∀ w, w ∈ ws → 0 < w.normSq) → (∀ w, w ∈ ws → w.normSq < 1) →
    0 < (prodNeg ws).normSq ∧ (ws = [] ∨ (prodNeg ws).normSq < 1) :=
  _root_.HigherRankBarrington.prodNeg_small

theorem int_sq_ge_one {k : Int} (h : (0 : K) < ic k * ic k) : (1 : K) ≤ ic k * ic k :=
  _root_.HigherRankBarrington.int_sq_ge_one h

theorem mem_map_ic : ∀ {p : List Int} {a : Cx K}, a ∈ p.map ic → ∃ k : Int, a = ic k :=
  _root_.HigherRankBarrington.mem_map_ic

theorem mem_padC {p : List (Cx K)} {a : Cx K} (h : a ∈ p) : ∀ n, a ∈ padZeros n p :=
  _root_.HigherRankBarrington.mem_padC h

theorem kronecker_obstruction (zs : List (Cx K)) (p : List Int) (h : fromRoots zs = p.map ic)
    (hlt : ∀ z, z ∈ zs → z.normSq < 1) : ∀ z, z ∈ zs → z = 0 :=
  _root_.HigherRankBarrington.kronecker_obstruction zs p h hlt

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing
theorem QE.ext' {p q : Int} {a b : QE p q} (h0 : a.c0 = b.c0) (h1 : a.c1 = b.c1) (h2 : a.c2 = b.c2)
    (h3 : a.c3 = b.c3) : a = b :=
  _root_.HigherRankBarrington.QE.ext' h0 h1 h2 h3

namespace QE
open HigherRankBarrington.QE
variable {p q : Int}
theorem beq_iff (a b : QE p q) : beq a b = true ↔ a = b :=
  _root_.HigherRankBarrington.QE.beq_iff a b

end QE
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
open CSemi CRing
theorem half_turn_closed :
    mmulL htA htA = diagL 3 1 ∧ mmulL htB htB = diagL 3 1 ∧
      mmulL htP (transL 3 htP) = diagL 3 16 ∧ mmulL htQ (transL 3 htQ) = diagL 3 16 ∧
      mmulL (mmulL htP (mmulL (mmulL htA htB) (mmulL htA htB))) (transL 3 htP) = msmulL 16 htA ∧
      mmulL (mmulL htQ (mmulL (mmulL htA htB) (mmulL htA htB))) (transL 3 htQ) = msmulL 16 htB :=
  _root_.HigherRankBarrington.half_turn_closed

theorem half_turn_index_four :
    mmulL (mmulL htS htS) (mmulL htS htS) = diagL 9 0 ∧ mmulL (mmulL htS htS) htS ≠ diagL 9 0 :=
  _root_.HigherRankBarrington.half_turn_index_four

theorem rational_swap_closed :
    mmulL swW swW = diagL 3 256 ∧ mmulL swA swA' = diagL 3 25 ∧
      traceL (mmulL (mmulL swA (mmulL (mmulL swW swA) swW)) (mmulL swA' (mmulL (mmulL swW swA') swW)))
        = 5 * 5 * 5 * 65536 * traceL swA :=
  _root_.HigherRankBarrington.rational_swap_closed

theorem rational_swap_linked :
    ((swA.getD 0 []).getD 0 0 ≠ (swA.getD 1 []).getD 1 0 ∧ (swA.getD 0 []).getD 0 0 ≠ (swA.getD 2 []).getD 2 0 ∧
      (swA.getD 1 []).getD 1 0 ≠ (swA.getD 2 []).getD 2 0) ∧
    ((mmulL (mmulL swW swA) swW).getD 0 []).getD 1 0 ≠ 0 ∧ ((mmulL (mmulL swW swA) swW).getD 0 []).getD 2 0 ≠ 0 :=
  _root_.HigherRankBarrington.rational_swap_linked

theorem rational_swap_core :
    msmulL 65536 swCore = msubL (msmulL (65536 * 256) (msubL (diagL 9 25) (kronL swA' (transL 3 swA))))
      (mmulL (msubL (diagL 9 (25 * 65536)) (kronL (mmulL (mmulL swW swA') swW) (transL 3 (mmulL (mmulL swW swA) swW))))
        (kronL swW (transL 3 swW))) :=
  _root_.HigherRankBarrington.rational_swap_core

theorem rational_swap_rank : HasRank swCore 4 :=
  _root_.HigherRankBarrington.rational_swap_rank

theorem rank_two_gate_closed :
    mmulL rtW rtW = diagL 3 4 ∧ mmulL rtA rtA' = diagL 3 1 ∧
      mmulL rtP rtP' = diagL 3 16 ∧ mmulL rtQ rtQ' = diagL 3 16 ∧
      mmulL (mmulL rtP (mmulL (mmulL rtA rtB) (mmulL rtA' rtB'))) rtP' = msmulL 256 rtA ∧
      mmulL (mmulL rtQ (mmulL (mmulL rtA rtB) (mmulL rtA' rtB'))) rtQ' = msmulL 64 rtB :=
  _root_.HigherRankBarrington.rank_two_gate_closed

theorem rank_two_gate_linked :
    ((rtA.getD 0 []).getD 0 0 ≠ (rtA.getD 1 []).getD 1 0 ∧ (rtA.getD 0 []).getD 0 0 ≠ (rtA.getD 2 []).getD 2 0 ∧
      (rtA.getD 1 []).getD 1 0 ≠ (rtA.getD 2 []).getD 2 0) ∧
    (rtB.getD 0 []).getD 1 0 ≠ 0 ∧ (rtB.getD 0 []).getD 2 0 ≠ 0 :=
  _root_.HigherRankBarrington.rank_two_gate_linked

theorem rank_two_gate_operator :
    msmulL 256 rtS =
      maddL (msubL (kronL (mmulL (mmulL (mmulL rtB rtA) rtB') rtP) (transL 3 (mmulL rtP' (mmulL rtB (mmulL rtA' rtB')))))
          (msmulL 16 (kronL (mmulL (mmulL rtB rtA) rtP) (transL 3 (mmulL rtP' (mmulL rtA' rtB'))))))
        (msubL (msmulL 16 (kronL (mmulL (mmulL rtB rtA) rtQ) (transL 3 (mmulL rtQ' (mmulL rtA' rtB')))))
          (msmulL 16 (kronL (mmulL rtB rtQ) (transL 3 (mmulL rtQ' rtB'))))) :=
  _root_.HigherRankBarrington.rank_two_gate_operator

theorem rank_two_first_power : HasRank rtS 4 :=
  _root_.HigherRankBarrington.rank_two_first_power

theorem rank_two_square : HasRank (mmulL rtS rtS) 2 :=
  _root_.HigherRankBarrington.rank_two_square

end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section Raw
variable {K : Type u} [Ops K]
open Ops
end Raw
theorem prod4 {K : Type u} {a b c d a' b' c' d' : K} (h1 : a = a') (h2 : b = b') (h3 : c = c')
    (h4 : d = d') : (a, b, c, d) = (a', b', c', d') :=
  _root_.HigherRankBarrington.prod4 h1 h2 h3 h4

section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem gateU_ev (c s P Q fi : K) :
    (gateU (X 0) (X 1) (X 2) (X 3)).ev [c, s, P, Q, fi] = gateU c s P Q :=
  _root_.HigherRankBarrington.gateU_ev c s P Q fi

theorem gateV_ev (c s P Q fi : K) :
    (gateV (X 0) (X 1) (X 2) (X 3)).ev [c, s, P, Q, fi] = gateV c s P Q :=
  _root_.HigherRankBarrington.gateV_ev c s P Q fi

theorem commutator_axis (h : Su2Gate c s P Q fi) :
    commQ c s P Q = (c, 0, s * axY c s P Q, s * axZ c s P Q) :=
  _root_.HigherRankBarrington.commutator_axis h

theorem axis_unit (h : Su2Gate c s P Q fi) :
    axY c s P Q * axY c s P Q + axZ c s P Q * axZ c s P Q = 1 :=
  _root_.HigherRankBarrington.axis_unit h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem gateU_a11 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a11 = (closedU c s P Q fi).a11 :=
  _root_.HigherRankBarrington.gateU_a11 h

theorem gateU_a12 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a12 = (closedU c s P Q fi).a12 :=
  _root_.HigherRankBarrington.gateU_a12 h

theorem gateU_a13 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a13 = (closedU c s P Q fi).a13 :=
  _root_.HigherRankBarrington.gateU_a13 h

theorem gateU_a21 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a21 = (closedU c s P Q fi).a21 :=
  _root_.HigherRankBarrington.gateU_a21 h

theorem gateU_a22 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a22 = (closedU c s P Q fi).a22 :=
  _root_.HigherRankBarrington.gateU_a22 h

theorem gateU_a23 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a23 = (closedU c s P Q fi).a23 :=
  _root_.HigherRankBarrington.gateU_a23 h

theorem gateU_a31 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a31 = (closedU c s P Q fi).a31 :=
  _root_.HigherRankBarrington.gateU_a31 h

theorem gateU_a32 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a32 = (closedU c s P Q fi).a32 :=
  _root_.HigherRankBarrington.gateU_a32 h

theorem gateU_a33 (h : Su2Gate c s P Q fi) : (gateU c s P Q).a33 = (closedU c s P Q fi).a33 :=
  _root_.HigherRankBarrington.gateU_a33 h

theorem gateU_closed (h : Su2Gate c s P Q fi) : gateU c s P Q = closedU c s P Q fi :=
  _root_.HigherRankBarrington.gateU_closed h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem gateV_a11 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a11 = (closedV c s P Q fi).a11 :=
  _root_.HigherRankBarrington.gateV_a11 h

theorem gateV_a12 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a12 = (closedV c s P Q fi).a12 :=
  _root_.HigherRankBarrington.gateV_a12 h

theorem gateV_a13 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a13 = (closedV c s P Q fi).a13 :=
  _root_.HigherRankBarrington.gateV_a13 h

theorem gateV_a21 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a21 = (closedV c s P Q fi).a21 :=
  _root_.HigherRankBarrington.gateV_a21 h

theorem gateV_a22 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a22 = (closedV c s P Q fi).a22 :=
  _root_.HigherRankBarrington.gateV_a22 h

theorem gateV_a23 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a23 = (closedV c s P Q fi).a23 :=
  _root_.HigherRankBarrington.gateV_a23 h

theorem gateV_a31 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a31 = (closedV c s P Q fi).a31 :=
  _root_.HigherRankBarrington.gateV_a31 h

theorem gateV_a32 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a32 = (closedV c s P Q fi).a32 :=
  _root_.HigherRankBarrington.gateV_a32 h

theorem gateV_a33 (h : Su2Gate c s P Q fi) : (gateV c s P Q).a33 = (closedV c s P Q fi).a33 :=
  _root_.HigherRankBarrington.gateV_a33 h

theorem gateV_closed (h : Su2Gate c s P Q fi) : gateV c s P Q = closedV c s P Q fi :=
  _root_.HigherRankBarrington.gateV_closed h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem det_gauge_split (U V : M3 K) (C S K' L : K) :
    ((U.mul (rotZ C S)).add (V.mul (rotZ K' L))).det
      = (C * C + S * S) * det3 U.c1 U.c2 (U.add V).c3 + (K' * K' + L * L) * det3 V.c1 V.c2 (U.add V).c3
        + (C * K' + S * L) * (det3 U.c1 V.c2 (U.add V).c3 + det3 V.c1 U.c2 (U.add V).c3)
        + (S * K' - C * L) * (det3 U.c1 V.c1 (U.add V).c3 + det3 U.c2 V.c2 (U.add V).c3) :=
  _root_.HigherRankBarrington.det_gauge_split U V C S K' L

theorem det_same (h : Su2Gate c s P Q fi) :
    (det3 (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 + det3 (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3) = 0 :=
  _root_.HigherRankBarrington.det_same h

theorem det_cosine (h : Su2Gate c s P Q fi) :
    (det3 (closedU c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 + det3 (closedV c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3) = 0 :=
  _root_.HigherRankBarrington.det_cosine h

theorem det_sine (h : Su2Gate c s P Q fi) :
    (det3 (closedU c s P Q fi).c1 (closedV c s P Q fi).c1 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 + det3 (closedU c s P Q fi).c2 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3) = 8 * (c * s) * fi :=
  _root_.HigherRankBarrington.det_sine h

theorem su2_det_law (h : Su2Gate c s P Q fi) {C S K' L : K} (h1 : C * C + S * S = 1)
    (h2 : K' * K' + L * L = 1) :
    (gateS c s P Q C S K' L).det = 8 * (c * s) * fi * (S * K' - C * L) :=
  _root_.HigherRankBarrington.su2_det_law h h1 h2

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem trace_gauge_split (U V : M3 K) (C S K' L : K) :
    ((U.mul (rotZ C S)).add (V.mul (rotZ K' L))).trace
      = C * (U.a11 + U.a22) + S * (U.a12 - U.a21) + K' * (V.a11 + V.a22) + L * (V.a12 - V.a21)
        + (U.a33 + V.a33) :=
  _root_.HigherRankBarrington.trace_gauge_split U V C S K' L

theorem trace_C (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a11 + (closedU c s P Q fi).a22 =
    s * Q * (2 * c * (2 * (c * c) + c - 2) * fi + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q)) :=
  _root_.HigherRankBarrington.trace_C h

theorem trace_S (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a12 - (closedU c s P Q fi).a21 =
    -(2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) * (2 * c + 1)) :=
  _root_.HigherRankBarrington.trace_S h

theorem trace_K (h : Su2Gate c s P Q fi) : (closedV c s P Q fi).a11 + (closedV c s P Q fi).a22 =
    s * Q * (2 * c * (c + 2) * fi + 2 * (c - 1) * (P * P - Q * Q)) :=
  _root_.HigherRankBarrington.trace_K h

theorem trace_L (h : Su2Gate c s P Q fi) : (closedV c s P Q fi).a12 - (closedV c s P Q fi).a21 =
    2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) :=
  _root_.HigherRankBarrington.trace_L h

theorem trace_0 (h : Su2Gate c s P Q fi) : (closedU c s P Q fi).a33 + (closedV c s P Q fi).a33 =
    4 * c * fi :=
  _root_.HigherRankBarrington.trace_0 h

theorem su2_trace_law (h : Su2Gate c s P Q fi) (C S K' L : K) :
    (gateS c s P Q C S K' L).trace
      = C * (s * Q * (2 * c * (2 * (c * c) + c - 2) * fi + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q)))
        + S * (-(2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q)) * (2 * c + 1)))
        + K' * (s * Q * (2 * c * (c + 2) * fi + 2 * (c - 1) * (P * P - Q * Q)))
        + L * (2 * Q * (c - 1) * (1 + c) * (1 + (P * P - Q * Q))) + 4 * c * fi :=
  _root_.HigherRankBarrington.su2_trace_law h C S K' L

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K] {c s P Q fi : K}
theorem second_gauge_split (U V : M3 K) (C S K' L : K) :
    ((U.mul (rotZ C S)).add (V.mul (rotZ K' L))).second
      = (C * C + S * S) * min2 U.c1 U.c2 + (K' * K' + L * L) * min2 V.c1 V.c2
        + (C * K' + S * L) * (min2 U.c1 V.c2 + min2 V.c1 U.c2)
        + (S * K' - C * L) * (min2 U.c1 V.c1 + min2 U.c2 V.c2)
        + (C * minC U.c1 U.c2 (U.add V).c3 + S * minS U.c1 U.c2 (U.add V).c3
          + K' * minC V.c1 V.c2 (U.add V).c3 + L * minS V.c1 V.c2 (U.add V).c3) :=
  _root_.HigherRankBarrington.second_gauge_split U V C S K' L

theorem second_C (h : Su2Gate c s P Q fi) : minC (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    8 * Q * s * ((2 * (c * c * c) + c * c - c - 1) * fi + (c - 1) * (2 * c + 1) * (P * P - Q * Q)) :=
  _root_.HigherRankBarrington.second_C h

theorem second_S (h : Su2Gate c s P Q fi) : minS (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    -(8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) * (2 * c + 1)) :=
  _root_.HigherRankBarrington.second_S h

theorem second_K (h : Su2Gate c s P Q fi) : minC (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    -(8 * Q * s * ((c * c - c - 1) * fi + (c - 1) * (P * P - Q * Q))) :=
  _root_.HigherRankBarrington.second_K h

theorem second_L (h : Su2Gate c s P Q fi) : minS (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 ((closedU c s P Q fi).add (closedV c s P Q fi)).c3 =
    8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) :=
  _root_.HigherRankBarrington.second_L h

theorem second_sine (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedV c s P Q fi).c1 + min2 (closedU c s P Q fi).c2 (closedV c s P Q fi).c2 =
    s * (2 * (c * c) * (2 * c + 3) * (fi * fi) + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q) * fi) :=
  _root_.HigherRankBarrington.second_sine h

theorem second_same (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedU c s P Q fi).c2 + min2 (closedV c s P Q fi).c1 (closedV c s P Q fi).c2 =
    0 :=
  _root_.HigherRankBarrington.second_same h

theorem second_cosine (h : Su2Gate c s P Q fi) : min2 (closedU c s P Q fi).c1 (closedV c s P Q fi).c2 + min2 (closedV c s P Q fi).c1 (closedU c s P Q fi).c2 =
    0 :=
  _root_.HigherRankBarrington.second_cosine h

theorem su2_second_law (h : Su2Gate c s P Q fi) {C S K' L : K} (h1 : C * C + S * S = 1)
    (h2 : K' * K' + L * L = 1) :
    (gateS c s P Q C S K' L).second
      = (S * K' - C * L) * (s * (2 * (c * c) * (2 * c + 3) * (fi * fi) + 2 * (c - 1) * (2 * c + 1) * (P * P - Q * Q) * fi))
        + (C * (8 * Q * s * ((2 * (c * c * c) + c * c - c - 1) * fi + (c - 1) * (2 * c + 1) * (P * P - Q * Q)))
          + S * (-(8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)) * (2 * c + 1)))
          + K' * (-(8 * Q * s * ((c * c - c - 1) * fi + (c - 1) * (P * P - Q * Q))))
          + L * (8 * Q * c * (c - 1) * (1 + (P * P - Q * Q)))) :=
  _root_.HigherRankBarrington.su2_second_law h h1 h2

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K] {c s P Q fi : K}
theorem su2_trace_form (h : Su2Gate c s P Q fi) (C S C' S' : K) :
    (gateS c s P Q C S C' S').trace = traceF c s Q fi (dAx P Q) C S C' S' :=
  _root_.HigherRankBarrington.su2_trace_form h C S C' S'

theorem su2_second_form (h : Su2Gate c s P Q fi) {C S C' S' : K} (h1 : C * C + S * S = 1)
    (h2 : C' * C' + S' * S' = 1) :
    (gateS c s P Q C S C' S').second = secondF c s Q fi (dAx P Q) C S C' S' :=
  _root_.HigherRankBarrington.su2_second_form h h1 h2

theorem one_ne_zero : (1 : K) ≠ 0 :=
  _root_.HigherRankBarrington.one_ne_zero

theorem gate_nonzero (h : Su2Gate c s P Q fi) :
    P ≠ 0 ∧ Q ≠ 0 ∧ s ≠ 0 ∧ c - 1 ≠ 0 ∧ 1 + c ≠ 0 ∧ fi ≠ 0 :=
  _root_.HigherRankBarrington.gate_nonzero h

theorem unit_parallel {C S C' S' : K} (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1)
    (hd : S * C' - C * S' = 0) : (C' = C ∧ S' = S) ∨ (C' = -C ∧ S' = -S) :=
  _root_.HigherRankBarrington.unit_parallel h1 h2 hd

theorem closure_d (h : Su2Gate c s P Q fi) :
    2 * (c - 1) * ((1 + c) * (1 + c)) * (dAx P Q * dAx P Q - 1) = 1 :=
  _root_.HigherRankBarrington.closure_d h

theorem su2_nilpotent_iff (h : Su2Gate c s P Q fi) (hc : c ≠ 0) {C S C' S' : K}
    (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1) :
    ((gateS c s P Q C S C' S').mul (gateS c s P Q C S C' S')).mul (gateS c s P Q C S C' S') = M3.zero ↔
      (C' = -C ∧ S' = -S) ∧ (C = Q * s * gaugeB c (dAx P Q) ∧ c * S = s * C) ∧
        peval brA c * dAx P Q + peval brB c = 0 :=
  _root_.HigherRankBarrington.su2_nilpotent_iff h hc h1 h2

theorem su2_nilpotent_exists (h : Su2Gate c s P Q fi) (hc : c ≠ 0)
    (hr : peval brA c * dAx P Q + peval brB c = 0) :
    ∃ C S : K, C * C + S * S = 1 ∧
      ((gateS c s P Q C S (-C) (-S)).mul (gateS c s P Q C S (-C) (-S))).mul
        (gateS c s P Q C S (-C) (-S)) = M3.zero :=
  _root_.HigherRankBarrington.su2_nilpotent_exists h hc hr

theorem branch_forces_n9 (h : Su2Gate c s P Q fi)
    (hr : peval brA c * dAx P Q + peval brB c = 0) : peval n9 c = 0 :=
  _root_.HigherRankBarrington.branch_forces_n9 h hr

theorem c0_forms (h : Su2Gate (0 : K) s P Q fi) (C S C' S' : K) :
    (traceF 0 s Q fi (dAx P Q) C S C' S' = 0 ↔
      s * dAx P Q * (C + C') = (1 + dAx P Q) * (S - S')) ∧
    (secondF 0 s Q fi (dAx P Q) C S C' S' = 0 ↔
      4 * Q * (1 + dAx P Q) * (C' - C) = dAx P Q * (S * C' - C * S')) :=
  _root_.HigherRankBarrington.c0_forms h C S C' S'

theorem su2_nilpotent_c0 (h : Su2Gate (0 : K) s P Q fi) {C S C' S' : K}
    (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1) :
    ((gateS 0 s P Q C S C' S').mul (gateS 0 s P Q C S C' S')).mul (gateS 0 s P Q C S C' S') = M3.zero ↔
      (C = 0 ∧ C' = 0 ∧ S' = S) ∨
      (C' = dAx P Q * C + s * dAx P Q * S ∧ S' = dAx P Q * S - s * dAx P Q * C ∧
        8 * Q * (1 + dAx P Q) * (s * dAx P Q * S - (1 - dAx P Q) * C) = s) :=
  _root_.HigherRankBarrington.su2_nilpotent_c0 h h1 h2

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
theorem gate_window {c s P Q fi : K} (h : Su2Gate c s P Q fi) :
    0 ≤ peval windowP c ∧ (-41 : K) ≤ 100 * c ∧ 100 * c ≤ 86 :=
  _root_.HigherRankBarrington.gate_window h

theorem outside_nonzero {p q : List Int} (hq : q = p ∨ q = psmul (-1) p) {a b : Int}
    (hk : posOn q a b 1000 = true) {c : K} (h1 : ic a ≤ ic 1000 * c) (h2 : ic 1000 * c ≤ ic b) :
    peval p c ≠ 0 :=
  _root_.HigherRankBarrington.outside_nonzero hq hk h1 h2

theorem n9_roots_bracketed {c : K} (h1 : (-41 : K) ≤ 100 * c) (h2 : 100 * c ≤ 86)
    (h : peval n9 c = 0) :
    InBracket (-271) (-270) c ∨ InBracket (-184) (-183) c ∨ InBracket 252 253 c ∨ InBracket 608 609 c :=
  _root_.HigherRankBarrington.n9_roots_bracketed h1 h2 h

theorem unique_of_inc {p : List Int} {a b : Int} (hi : incOn p a b 1000 = true) {x y : K}
    (hx : InBracket a b x) (hy : InBracket a b y) (h : peval p x = peval p y) : x = y :=
  _root_.HigherRankBarrington.unique_of_inc hi hx hy h

theorem neg_bracket {a b : Int} {x : K} (h : InBracket (-b) (-a) x) : InBracket a b (-x) :=
  _root_.HigherRankBarrington.neg_bracket h

theorem n9_root_unique {x y : K} (hx : peval n9 x = 0) (hy : peval n9 y = 0)
    (h : (InBracket (-271) (-270) x ∧ InBracket (-271) (-270) y) ∨
      (InBracket (-184) (-183) x ∧ InBracket (-184) (-183) y) ∨
      (InBracket 252 253 x ∧ InBracket 252 253 y) ∨ (InBracket 608 609 x ∧ InBracket 608 609 y)) :
    x = y :=
  _root_.HigherRankBarrington.n9_root_unique hx hy h

theorem pos_on_bracket {p : List Int} {a b : Int} (hk : posOn p a b 1000 = true) {c : K}
    (h : InBracket a b c) : 0 < peval p c :=
  _root_.HigherRankBarrington.pos_on_bracket hk h

theorem neg_of_mul {a d : K} (ha : 0 < a) (h : 0 < -(a * d)) : d < 0 :=
  _root_.HigherRankBarrington.neg_of_mul ha h

theorem branch_signs {c d : K} (hr : peval brA c * d + peval brB c = 0) :
    (InBracket (-271) (-270) c → 0 < d) ∧ (InBracket (-184) (-183) c → d < 0) ∧
      (InBracket 252 253 c → d < 0) ∧ (InBracket 608 609 c → 0 < d) :=
  _root_.HigherRankBarrington.branch_signs hr

end
theorem n9_sign_changes :
    (peval n9 (mkQ (-271) 1000 (by decide +kernel)) < 0 ∧ 0 < peval n9 (mkQ (-270) 1000 (by decide +kernel))) ∧
    (0 < peval n9 (mkQ (-184) 1000 (by decide +kernel)) ∧ peval n9 (mkQ (-183) 1000 (by decide +kernel)) < 0) ∧
    (peval n9 (mkQ 252 1000 (by decide +kernel)) < 0 ∧ 0 < peval n9 (mkQ 253 1000 (by decide +kernel))) ∧
    (0 < peval n9 (mkQ 608 1000 (by decide +kernel)) ∧ peval n9 (mkQ 609 1000 (by decide +kernel)) < 0) :=
  _root_.HigherRankBarrington.n9_sign_changes

theorem su2_nilpotent_locus {K : Type u} [ORing K] {c s P Q fi C S C' S' : K} (h : Su2Gate c s P Q fi)
    (hc : c ≠ 0) (h1 : C * C + S * S = 1) (h2 : C' * C' + S' * S' = 1)
    (hn : ((gateS c s P Q C S C' S').mul (gateS c s P Q C S C' S')).mul (gateS c s P Q C S C' S') = M3.zero) :
    peval n9 c = 0 ∧ ((InBracket (-271) (-270) c ∧ 0 < dAx P Q) ∨ (InBracket (-184) (-183) c ∧ dAx P Q < 0) ∨
      (InBracket 252 253 c ∧ dAx P Q < 0) ∨ (InBracket 608 609 c ∧ 0 < dAx P Q)) :=
  _root_.HigherRankBarrington.su2_nilpotent_locus h hc h1 h2 hn

end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
theorem curve13_nonzero {d : K} (h : InWindow d) : peval curve13 d ≠ 0 :=
  _root_.HigherRankBarrington.curve13_nonzero h

theorem curve12_bracket {d : K} (h : InWindow d) (e : peval curve12 d = 0) :
    ic (-114) < ic 100 * d ∧ ic 100 * d < ic (-113) :=
  _root_.HigherRankBarrington.curve12_bracket h e

theorem gap_signs {d : K} (h : ic (-114) < ic 100 * d ∧ ic 100 * d < ic (-113)) :
    peval gapNum d < 0 ∧ 0 < peval gapDen d :=
  _root_.HigherRankBarrington.gap_signs h

end
theorem curve12_sign_change : peval curve12 (mkQ (-114) 100 (by decide +kernel)) < 0 ∧
    0 < peval curve12 (mkQ (-113) 100 (by decide +kernel)) :=
  _root_.HigherRankBarrington.curve12_sign_change

section
variable {K : Type u} [CRing K]
theorem swap_curve_closure {b d C : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hC : C = 1 - 2 * (d * d) * (2 * d + 3)) :
    1 + C = 2 * ((d + 1) * (d + 1)) * (1 - 2 * d) ∧
      4 * ((1 - C) * (1 - C)) * (b * b * b) + 6 * (1 - C) * (b * b) = 1 :=
  _root_.HigherRankBarrington.swap_curve_closure hb hC

theorem swap_curve_gap {b d x y : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hs : 2 * (x + y) = 1 - b)
    (hq : x * y * (16 * ((d + 1) * (d + 1)) * (1 - 2 * d)) = b * b) :
    (x - y) * (x - y) * peval gapDen d = peval gapNum d :=
  _root_.HigherRankBarrington.swap_curve_gap hb hs hq

theorem swap_curve_third {b d z : K} (hb : b * (2 * d * (2 * d + 3)) = 1) (hz : 2 * z = 1 + b) :
    2 * z = (4 * (d * d) + 6 * d + 1) * b :=
  _root_.HigherRankBarrington.swap_curve_third hb hz

theorem quintic_closure {s r : K} (hr : r * (3 * s - 1) = 1) :
    swapClosure s (s * s) ((1 - s) * r) = -(8 * (s * s) * (r * r * r)) * peval quintic s :=
  _root_.HigherRankBarrington.quintic_closure hr

theorem quintic_bezout : padd (pmul bezoutA quintic) (pmul bezoutB quartic) = [453608301312, 0, 0, 0, 0, 0, 0, 0, 0] :=
  _root_.HigherRankBarrington.quintic_bezout

end
section
variable {K : Type u} [ORing K]
theorem swap_curve_excluded {b d x y : K} (h : InWindow d) (hb : b * (2 * d * (2 * d + 3)) = 1)
    (hs : 2 * (x + y) = 1 - b) (hq : x * y * (16 * ((d + 1) * (d + 1)) * (1 - 2 * d)) = b * b) :
    peval curve12 d ≠ 0 ∧ peval curve13 d ≠ 0 :=
  _root_.HigherRankBarrington.swap_curve_excluded h hb hs hq

theorem quintic_coprime {s : K} (h : peval quintic s = 0) : peval quartic s ≠ 0 :=
  _root_.HigherRankBarrington.quintic_coprime h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
attribute [-instance] HigherRankBarrington.opsOfCRing
namespace NRing
open HigherRankBarrington.NRing
variable {R : Type u} [NRing R]
theorem add_zero (a : R) : a + zero = a :=
  _root_.HigherRankBarrington.NRing.add_zero a

theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b :=
  _root_.HigherRankBarrington.NRing.add_right_cancel h

theorem neg_add (a : R) : -a + a = zero :=
  _root_.HigherRankBarrington.NRing.neg_add a

theorem zero_mul (a : R) : zero * a = zero :=
  _root_.HigherRankBarrington.NRing.zero_mul a

theorem mul_zero (a : R) : a * zero = zero :=
  _root_.HigherRankBarrington.NRing.mul_zero a

theorem neg_mul (a b : R) : -a * b = -(a * b) :=
  _root_.HigherRankBarrington.NRing.neg_mul a b

theorem mul_neg (a b : R) : a * -b = -(a * b) :=
  _root_.HigherRankBarrington.NRing.mul_neg a b

theorem neg_neg (a : R) : - -a = a :=
  _root_.HigherRankBarrington.NRing.neg_neg a

theorem add_add_comm (a b c d : R) : (a + b) + (c + d) = (a + c) + (b + d) :=
  _root_.HigherRankBarrington.NRing.add_add_comm a b c d

theorem neg_add_rev (a b : R) : -(a + b) = -a + -b :=
  _root_.HigherRankBarrington.NRing.neg_add_rev a b

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c :=
  _root_.HigherRankBarrington.NRing.mul_sub a b c

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c :=
  _root_.HigherRankBarrington.NRing.sub_mul a b c

theorem gate_factorisation (A A' B B' P Q : R) (hA : A * A' = one) :
    gateOp A B B' P Q = B * A * ((one - A') * Q - (one - B') * P) :=
  _root_.HigherRankBarrington.NRing.gate_factorisation A A' B B' P Q hA

theorem transport_first (a a' b b' p p' h : R) (ha' : a' * a = one) (hb' : b' * b = one) :
    p' * ((b * a' * b') * (b * a * h * a' * b') * (b * a * b')
        - (a' * b') * (b * a * h * a' * b') * (b * a)) * p
      = p' * (b * h * b' - h) * p :=
  _root_.HigherRankBarrington.NRing.transport_first a a' b b' p p' h ha' hb'

theorem transport_second (a a' b b' q q' h : R) (ha' : a' * a = one) (hb' : b' * b = one) :
    q' * ((a' * b') * (b * a * h * a' * b') * (b * a) - b' * (b * a * h * a' * b') * b) * q
      = q' * (h - a * h * a') * q :=
  _root_.HigherRankBarrington.NRing.transport_second a a' b b' q q' h ha' hb'

end NRing
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
theorem short_arc_bound {x : K} (h0 : 0 ≤ x) (h1 : 2 * (x * x) ≤ 1) (h : 1 ≤ 4 * x * (1 - x * x)) :
    (1038449 : K) * 1038449 < 1000000 * 1000000 * (16 * (x * x) * (1 - x * x)) :=
  _root_.HigherRankBarrington.short_arc_bound h0 h1 h

theorem wide_arc_bound : (1038449 : K) * 1038449 < 1000000 * 1000000 * 3 :=
  _root_.HigherRankBarrington.wide_arc_bound

theorem closure_margin (x : K) :
    2 * (1 - (1 - 2 * (x * x))) * ((1 + (1 - 2 * (x * x))) * (1 + (1 - 2 * (x * x))))
      = 4 * x * (1 - x * x) * (4 * x * (1 - x * x)) :=
  _root_.HigherRankBarrington.closure_margin x

theorem endpoint_value {x : K} (h : 4 * x * (1 - x * x) = 1) :
    16 * (x * x) * (1 - x * x) * (1 - x * x) = 1 :=
  _root_.HigherRankBarrington.endpoint_value h

end
section
variable {K : Type u} [CRing K]
theorem hMat_normSq : (hMat : M3 K).normSq = 6 :=
  _root_.HigherRankBarrington.hMat_normSq

theorem displacement_law {v w : K} (h : v * v + w * w = 1) :
    ((((tiltM v w).mul hMat).mul (tiltM v w).tr).sub hMat).normSq = 18 * (w * w) :=
  _root_.HigherRankBarrington.displacement_law h

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem M3.mul_assoc' (A B C : M3 K) : (A.mul B).mul C = A.mul (B.mul C) :=
  _root_.HigherRankBarrington.M3.mul_assoc' A B C

theorem M3.mul_add' (A B C : M3 K) : A.mul (B.add C) = (A.mul B).add (A.mul C) :=
  _root_.HigherRankBarrington.M3.mul_add' A B C

theorem M3.add_mul'' (A B C : M3 K) : (A.add B).mul C = (A.mul C).add (B.mul C) :=
  _root_.HigherRankBarrington.M3.add_mul'' A B C

theorem M3.one_mul' (A : M3 K) : M3.one.mul A = A :=
  _root_.HigherRankBarrington.M3.one_mul' A

theorem M3.mul_one'' (A : M3 K) : A.mul M3.one = A :=
  _root_.HigherRankBarrington.M3.mul_one'' A

theorem row_isometry {p11 p12 p13 p21 p22 p23 p31 p32 p33 : K}
    (h : (⟨p11, p12, p13, p21, p22, p23, p31, p32, p33⟩ : M3 K).mul
      (⟨p11, p12, p13, p21, p22, p23, p31, p32, p33⟩ : M3 K).tr = M3.one) (x y z : K) :
    (x * p11 + y * p21 + z * p31) * (x * p11 + y * p21 + z * p31)
      + (x * p12 + y * p22 + z * p32) * (x * p12 + y * p22 + z * p32)
      + (x * p13 + y * p23 + z * p33) * (x * p13 + y * p23 + z * p33) = x * x + y * y + z * z :=
  _root_.HigherRankBarrington.row_isometry h x y z

theorem M3.normSq_mul_right (M p : M3 K) (h : p.mul p.tr = M3.one) : (M.mul p).normSq = M.normSq :=
  _root_.HigherRankBarrington.M3.normSq_mul_right M p h

theorem M3.normSq_tr (M : M3 K) : M.tr.normSq = M.normSq :=
  _root_.HigherRankBarrington.M3.normSq_tr M

theorem M3.tr_mul (A B : M3 K) : (A.mul B).tr = B.tr.mul A.tr :=
  _root_.HigherRankBarrington.M3.tr_mul A B

theorem M3.normSq_conj (M p : M3 K) (h : p.mul p.tr = M3.one) :
    ((p.tr.mul M).mul p).normSq = M.normSq :=
  _root_.HigherRankBarrington.M3.normSq_conj M p h

theorem M3.normSq_sub_comm (A B : M3 K) : (A.sub B).normSq = (B.sub A).normSq :=
  _root_.HigherRankBarrington.M3.normSq_sub_comm A B

variable {c s P Q : K}
theorem displace_A (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    ((((rotA c s P Q).mul hMat).mul (rotA c s P Q).tr).sub hMat).normSq = 72 * (c * c) * (s * s) :=
  _root_.HigherRankBarrington.displace_A h1 h2

theorem rotA_orth (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    (rotA c s P Q).tr.mul (rotA c s P Q) = M3.one :=
  _root_.HigherRankBarrington.rotA_orth h1 h2

theorem displace_B (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    ((((rotB c s P Q).mul hMat).mul (rotB c s P Q).tr).sub hMat).normSq = 72 * (c * c) * (s * s) :=
  _root_.HigherRankBarrington.displace_B h1 h2

theorem rotB_orth (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) :
    (rotB c s P Q).tr.mul (rotB c s P Q) = M3.one :=
  _root_.HigherRankBarrington.rotB_orth h1 h2

theorem transported_norms (h1 : s * s + c * c = 1) (h2 : P * P + Q * Q = 1) (p q : M3 K)
    (hp : p.mul p.tr = M3.one) (hq : q.mul q.tr = M3.one) :
    (adjointU (rotA c s P Q) (rotB c s P Q) p (transported (rotA c s P Q) (rotB c s P Q))).normSq
        = 72 * (c * c) * (s * s) ∧
      (adjointV (rotA c s P Q) (rotB c s P Q) q (transported (rotA c s P Q) (rotB c s P Q))).normSq
        = 72 * (c * c) * (s * s) :=
  _root_.HigherRankBarrington.transported_norms h1 h2 p q hp hq

end
section
variable {K : Type u} [ORing K] {s P Q : K}
theorem su3_pointwise_failure {e : K} (he : 8 * e = 1) (h1 : s * s + e * e = 1) (h2 : P * P + Q * Q = 1)
    (p q : M3 K) (hp : p.mul p.tr = M3.one) (hq : q.mul q.tr = M3.one) :
    1024 * (adjointU (rotA e s P Q) (rotB e s P Q) p (transported (rotA e s P Q) (rotB e s P Q))).normSq
        = 189 * (hMat : M3 K).normSq ∧
      1024 * (adjointV (rotA e s P Q) (rotB e s P Q) q (transported (rotA e s P Q) (rotB e s P Q))).normSq
        = 189 * (hMat : M3 K).normSq ∧
      512 * ((adjointU (rotA e s P Q) (rotB e s P Q) p (transported (rotA e s P Q) (rotB e s P Q))).normSq
        + (adjointV (rotA e s P Q) (rotB e s P Q) q (transported (rotA e s P Q) (rotB e s P Q))).normSq)
        = 189 * (hMat : M3 K).normSq ∧
      (189 : K) < 512 :=
  _root_.HigherRankBarrington.su3_pointwise_failure he h1 h2 p q hp hq

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem all_mem {A : Type} {p : A → Bool} : ∀ {l : List A}, l.all p = true → ∀ x, x ∈ l → p x = true :=
  _root_.HigherRankBarrington.all_mem

theorem det5_congr {M N : Nat → Nat → K} (a b c d e i j k p q : Nat)
    (g : ∀ r, r ∈ [a, b, c, d, e] → ∀ s, s ∈ [i, j, k, p, q] → M r s = N r s) :
    det5 M a b c d e i j k p q = det5 N a b c d e i j k p q :=
  _root_.HigherRankBarrington.det5_congr a b c d e i j k p q g

theorem det5_table (l : List K) (M : Nat → Nat → Ex) (T : List (List Ex)) (a b c d e i j k p q : Nat)
    (h : tabCheck M T [a, b, c, d, e] [i, j, k, p, q] = true) :
    det5 (fun r c => (M r c).ev l) a b c d e i j k p q = (det5 (tabl T) a b c d e i j k p q).ev l :=
  _root_.HigherRankBarrington.det5_table l M T a b c d e i j k p q h

theorem swapD_square {h i : K} (hi : i * i = -1) :
    (swapD h i).mul (swapD h i) = ⟨0, 4, 0, 4, 0, 0, 0, 0, 4⟩ ∧
      (swapD h i).mul (swapD' h i) = ⟨4, 0, 0, 0, 4, 0, 0, 0, 4⟩ :=
  _root_.HigherRankBarrington.swapD_square hi

theorem sel3_scale (k a b c : K) (n : Nat) : sel3 (k * a) (k * b) (k * c) n = k * sel3 a b c n :=
  _root_.HigherRankBarrington.sel3_scale k a b c n

theorem blockEntry_scale (n : K) (D D' : Nat → Nat → K) (x y z k : K) (r c : Nat) :
    blockEntry n D D' (sel3 (k * y) (k * x) (k * z)) (sel3 (k * x) (k * y) (k * z)) r c
      = k * k * blockEntry n D D' (sel3 y x z) (sel3 x y z) r c :=
  _root_.HigherRankBarrington.blockEntry_scale n D D' x y z k r c

theorem det2_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b i j : Nat) :
    det2 N a b i j = npow k 4 * det2 M a b i j :=
  _root_.HigherRankBarrington.det2_scale e a b i j

theorem det3_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b c i j l : Nat) :
    det3' N a b c i j l = npow k 6 * det3' M a b c i j l :=
  _root_.HigherRankBarrington.det3_scale e a b c i j l

theorem det4_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c) (a b c d i j l m : Nat) :
    det4 N a b c d i j l m = npow k 8 * det4 M a b c d i j l m :=
  _root_.HigherRankBarrington.det4_scale e a b c d i j l m

theorem det5_scale {M N : Nat → Nat → K} {k : K} (e : ∀ r c, N r c = k * k * M r c)
    (a b c d f i j l m n : Nat) : det5 N a b c d f i j l m n = npow k 10 * det5 M a b c d f i j l m n :=
  _root_.HigherRankBarrington.det5_scale e a b c d f i j l m n

theorem cycD_square : (cycD : M3 K).mul cycD = ⟨0, 9, 0, 0, 0, 9, 9, 0, 0⟩ ∧
    (cycD : M3 K).mul cycD.tr = ⟨9, 0, 0, 0, 9, 0, 0, 0, 9⟩ :=
  _root_.HigherRankBarrington.cycD_square

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem transposition_minor_one {h i x y z : K} (hi : i * i = -1) :
    det5 (swapM h i x y z) 0 1 4 5 6 0 1 2 4 5 =
      512 * (x * x * x * (y * y)) * ((x - y) * (x - y)) * ((x - z) * (y - z)) * (h * (x + y - 2 * z) - i * (x - y)) :=
  _root_.HigherRankBarrington.transposition_minor_one hi

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem transposition_minor_two {h i x y z : K} (hi : i * i = -1) :
    det5 (swapM h i x y z) 0 1 3 7 8 0 1 2 3 4 =
      64 * (x * y * (z * z)) * ((h * h - 1) * (h * h - 1) * (h * h - 1)) * ((x - y) * (x - y) * ((x - z) * (y - z))) * (h * (2 * (x * y) - x * z - y * z) + i * ((x - y) * z)) :=
  _root_.HigherRankBarrington.transposition_minor_two hi

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem transposition_minor_three {h i : K} (hi : i * i = -1) :
    det5 (swapM h i ((h + i) * (h + i)) ((h - i) * (h - i)) (h * h + 1)) 0 1 3 4 5 0 1 2 3 5 =
      262144 * npow h 3 * (npow (h * h - 1) 3 * npow (h * h + 1) 4) * (h - i) :=
  _root_.HigherRankBarrington.transposition_minor_three hi

theorem transposition_minor_scale (h i x y z k : K) :
    det5 (swapM h i (k * x) (k * y) (k * z)) 0 1 3 4 5 0 1 2 3 5
      = npow k 10 * det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 :=
  _root_.HigherRankBarrington.transposition_minor_scale h i x y z k

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [CRing K]
theorem three_cycle_minor_one {x y z : K} :
    det5 (cycM x y z) 0 1 6 7 8 0 1 2 3 4 =
      -(2916 * (x * y * z) * ((x - y) * (x - y)) * (x - z) * ((x * y - z * z) * (2 * (x * x) - x * z - y * z))) :=
  _root_.HigherRankBarrington.three_cycle_minor_one

theorem three_cycle_minor_two {x y z : K} :
    det5 (cycM x y z) 0 1 3 5 8 0 1 2 3 4 =
      2916 * (x * y * z) * ((x - z) * (x - z)) * (y - z) * ((x * z - y * y) * (x * z - 2 * (y * y) + y * z)) :=
  _root_.HigherRankBarrington.three_cycle_minor_two

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
theorem Cx.mul_eq_zero {a b : Cx K} (h : a * b = 0) : a = 0 ∨ b = 0 :=
  _root_.HigherRankBarrington.Cx.mul_eq_zero h

theorem Cx.mul_ne_zero {a b : Cx K} (h : a ≠ 0) (h' : b ≠ 0) : a * b ≠ 0 :=
  _root_.HigherRankBarrington.Cx.mul_ne_zero h h'

theorem Cx.lit_ne (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (no_index (OfNat.ofNat n) : Cx K) ≠ 0 :=
  _root_.HigherRankBarrington.Cx.lit_ne n h

theorem Cx.cancel {a b : Cx K} (h : a ≠ 0) (e : a * b = 0) : b = 0 :=
  _root_.HigherRankBarrington.Cx.cancel h e

theorem Cx.pow_ne {a : Cx K} (h : a ≠ 0) : ∀ n : Nat, npow a n ≠ 0 :=
  _root_.HigherRankBarrington.Cx.pow_ne h

end
section
variable {K : Type u} [CRing K]
theorem swap_elim_one {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0)
    (e2 : h * (2 * (x * y) - x * z - y * z) + i * ((x - y) * z) = 0) : 2 * h * (x * y - z * z) = 0 :=
  _root_.HigherRankBarrington.swap_elim_one e1 e2

theorem swap_elim_two {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0) (e3 : x * y - z * z = 0) :
    (x - z) * ((h - i) * x - (h + i) * z) = 0 :=
  _root_.HigherRankBarrington.swap_elim_two e1 e3

theorem swap_elim_three {h i x y z : K} (e1 : h * (x + y - 2 * z) - i * (x - y) = 0) (e3 : x * y - z * z = 0) :
    (y - z) * ((h + i) * y - (h - i) * z) = 0 :=
  _root_.HigherRankBarrington.swap_elim_three e1 e3

theorem swap_mixing {h i : K} (hi : i * i = -1) (e : h - i = 0) : h * h + 1 = 0 :=
  _root_.HigherRankBarrington.swap_mixing hi e

theorem swap_ratio_one {h i x z : K} (hi : i * i = -1) (e4 : (h - i) * x - (h + i) * z = 0) :
    (h * h + 1) * x = z * ((h + i) * (h + i)) :=
  _root_.HigherRankBarrington.swap_ratio_one hi e4

theorem swap_ratio_two {h i y z : K} (hi : i * i = -1) (e5 : (h + i) * y - (h - i) * z = 0) :
    (h * h + 1) * y = z * ((h - i) * (h - i)) :=
  _root_.HigherRankBarrington.swap_ratio_two hi e5

theorem swap_forced {h i x y z : K} (hi : i * i = -1) (e4 : (h - i) * x - (h + i) * z = 0)
    (e5 : (h + i) * y - (h - i) * z = 0) (m : det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 = 0) :
    npow z 10 * (262144 * npow h 3 * (npow (h * h - 1) 3 * npow (h * h + 1) 4) * (h - i)) = 0 :=
  _root_.HigherRankBarrington.swap_forced hi e4 e5 m

theorem unit_ne {x x' : K} (h : x * x' = 1) (e : x = 0) : (1 : K) = 0 :=
  _root_.HigherRankBarrington.unit_ne h e

theorem cycle_rearranged {x y : K} (m : -(2916 * (x * y * 1) * ((x - y) * (x - y)) * (x - 1) *
    ((x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1))) = 0) :
    2916 * (x * y * 1) * ((x - y) * (x - y)) * (x - 1) * ((x * y - 1 * 1) * (2 * (x * x) - x * 1 - y * 1)) = 0 :=
  _root_.HigherRankBarrington.cycle_rearranged m

theorem cycle_one_split {x y : K} (e : x * y - 1 * 1 = 0) : x * y = 1 :=
  _root_.HigherRankBarrington.cycle_one_split e

theorem cycle_one_sum {x y : K} (e : 2 * (x * x) - x * 1 - y * 1 = 0) : x + y = 2 * (x * x) :=
  _root_.HigherRankBarrington.cycle_one_sum e

theorem cycle_two_split {x y : K} (e : x * 1 - y * y = 0) : x = y * y :=
  _root_.HigherRankBarrington.cycle_two_split e

theorem cycle_two_sum {x y : K} (e : x * 1 - 2 * (y * y) + y * 1 = 0) : x + y = 2 * (y * y) :=
  _root_.HigherRankBarrington.cycle_two_sum e

theorem cycle_cubic {x y : K} (f1 : x * y = 1) (f2 : x = y * y) : (y - 1) * (y * y + y + 1) = 0 :=
  _root_.HigherRankBarrington.cycle_cubic f1 f2

theorem inverse_unique {x y x' : K} (hx : x * x' = 1) (f : x * y = 1) : x * (x' - y) = 0 :=
  _root_.HigherRankBarrington.inverse_unique hx f

theorem eq_of_sub {x y : K} (h : x - y = 0) : x = y :=
  _root_.HigherRankBarrington.eq_of_sub h

theorem cycTrace_value {y : K} (f3 : y * y + y + 1 = 0) : cycTrace (y * y) y 1 y (y * y) 1 = -81 :=
  _root_.HigherRankBarrington.cycTrace_value f3

end
section
variable {K : Type u} [ORing K]
theorem transposition_excluded {h i x y z : Cx K} (hi : i * i = -1) (h0 : h ≠ 0) (h1 : h * h - 1 ≠ 0)
    (h2 : h * h + 1 ≠ 0) (hx : x ≠ 0) (hy : y ≠ 0) (hz : z ≠ 0) (hxy : x - y ≠ 0) (hxz : x - z ≠ 0)
    (hyz : y - z ≠ 0) :
    ¬ (det5 (swapM h i x y z) 0 1 4 5 6 0 1 2 4 5 = 0 ∧ det5 (swapM h i x y z) 0 1 3 7 8 0 1 2 3 4 = 0 ∧
      det5 (swapM h i x y z) 0 1 3 4 5 0 1 2 3 5 = 0) :=
  _root_.HigherRankBarrington.transposition_excluded hi h0 h1 h2 hx hy hz hxy hxz hyz

theorem unit_sum_rigid {p q r : Cx K} (hp : p.normSq = 1) (hq : q.normSq = 1) (hr : r.normSq = 1)
    (e : p + q = 2 * (r * r)) : p - q = 0 :=
  _root_.HigherRankBarrington.unit_sum_rigid hp hq hr e

theorem three_cycle_excluded {x y x' y' : Cx K} (ux : x.normSq = 1) (uy : y.normSq = 1)
    (hx' : x * x' = 1) (hy' : y * y' = 1) (hxy : x - y ≠ 0) (hx1 : x - 1 ≠ 0) (hy1 : y - 1 ≠ 0)
    (m1 : det5 (cycM x y 1) 0 1 6 7 8 0 1 2 3 4 = 0) (m2 : det5 (cycM x y 1) 0 1 3 5 8 0 1 2 3 4 = 0) :
    cycTrace x y 1 x' y' 1 = -81 ∧ x + y + 1 = 0 :=
  _root_.HigherRankBarrington.three_cycle_excluded ux uy hx' hy' hxy hx1 hy1 m1 m2

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
section
variable {K : Type u} [ORing K]
theorem schur_small {t D : Cx K} (h : SchurStable t D) : (t - t.conj * D).normSq < 1 :=
  _root_.HigherRankBarrington.schur_small h

theorem doublet_first {f e : K} (hf : f * f = f + 1) (hf1 : 1 < f) (he : e * e = 1) {m n : Cx K}
    (hm : m.normSq = 1) (hn : n.normSq = 1) :
    (Cx.ofK (e * f) * m - (Cx.ofK (e * f) * m).conj * (m * m + n * n)).normSq = f * f ∧
      ¬ SchurStable (Cx.ofK (e * f) * m) (m * m + n * n) :=
  _root_.HigherRankBarrington.doublet_first hf hf1 he hm hn

theorem doublet_second {f e : K} (hf : f * f = f + 1) (hf1 : 1 < f) (he : e * e = 1) {m n : Cx K}
    (hm : m.normSq = 1) (hn : n.normSq = 1) :
    f * f ≤ (Cx.ofK (e * f) * m - (Cx.ofK (e * f) * m).conj * (Cx.ofK (f * f) * (m * m + n * n))).normSq ∧
      ¬ SchurStable (Cx.ofK (e * f) * m) (Cx.ofK (f * f) * (m * m + n * n)) :=
  _root_.HigherRankBarrington.doublet_second hf hf1 he hm hn

theorem spin2_root_modulus {z : Cx K} (h : peval spin2Contracting z = 0) (hz : z ≠ 0) : z.normSq = 3 :=
  _root_.HigherRankBarrington.spin2_root_modulus h hz

theorem a5_dichotomy :
    (∀ z : Cx K, peval spin2Contracting z = 0 → z ≠ 0 → (1 : K) < z.normSq) ∧
      peval spin1Nilpotent (2 : Cx K) = 0 ∧ (1 : K) < (2 : Cx K).normSq :=
  _root_.HigherRankBarrington.a5_dichotomy

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecThms
open CSemi CRing ORing
theorem M2.ext' {K : Type u} {A B : M2 K} (h1 : A.a11 = B.a11) (h2 : A.a12 = B.a12) (h3 : A.a21 = B.a21)
    (h4 : A.a22 = B.a22) : A = B :=
  _root_.HigherRankBarrington.M2.ext' h1 h2 h3 h4

section
variable {K : Type u} [CRing K]
theorem plane_relations : (planeH : M2 K).mul planeH = M2.scalar 2 ∧
    (planeJ : M2 K).mul planeJ = M2.scalar (-4) ∧
    ((planeH : M2 K).mul planeJ).add ((planeJ : M2 K).mul planeH) = M2.scalar 0 :=
  _root_.HigherRankBarrington.plane_relations

theorem plane_square (x y : K) :
    (planeComb x y).mul (planeComb x y) = M2.scalar (⟨2 * (x * x) + 4 * (y * y), 0⟩ : Cx K) :=
  _root_.HigherRankBarrington.plane_square x y

end
theorem plane_invertible {K : Type u} [ORing K] {x y : K} (h : x ≠ 0 ∨ y ≠ 0) :
    2 * (x * x) + 4 * (y * y) ≠ 0 :=
  _root_.HigherRankBarrington.plane_invertible h

section
variable {K : Type u} [ORing K]
theorem commuting_proportional (v1 v2 u1 u2 : Cx K)
    (h : (offDiag v1 v2).mul (offDiag u1 u2) = (offDiag u1 u2).mul (offDiag v1 v2)) :
    Cx.ofK (v1.normSq + v2.normSq) * u1
        = Cx.ofK (v1.re * u1.re + v1.im * u1.im + (v2.re * u2.re + v2.im * u2.im)) * v1 ∧
      Cx.ofK (v1.normSq + v2.normSq) * u2
        = Cx.ofK (v1.re * u1.re + v1.im * u1.im + (v2.re * u2.re + v2.im * u2.im)) * v2 :=
  _root_.HigherRankBarrington.commuting_proportional v1 v2 u1 u2 h

end
theorem commutant_scalar {R : Type u} [CRing R] (dom : ∀ x y : R, x * y = 0 → x = 0 ∨ y = 0)
    {l1 l2 l3 : R} (h12 : l1 - l2 ≠ 0) (h13 : l1 - l3 ≠ 0) (h23 : l2 - l3 ≠ 0) {b x : M3 R}
    (hb2 : b.a12 ≠ 0) (hb3 : b.a13 ≠ 0)
    (ha : x.mul ⟨l1, 0, 0, 0, l2, 0, 0, 0, l3⟩ = M3.mul ⟨l1, 0, 0, 0, l2, 0, 0, 0, l3⟩ x)
    (hb : x.mul b = b.mul x) : x = ⟨x.a11, 0, 0, 0, x.a11, 0, 0, 0, x.a11⟩ :=
  _root_.HigherRankBarrington.commutant_scalar dom h12 h13 h23 hb2 hb3 ha hb

section
variable {K : Type u} [CRing K]
theorem sixty_closure {u v : K} (h : u * v = 1) :
    81 * (u + v + 1) - sixtyTrace u v = ((u + v - 2) * (2 * (u + v) + 5)) * (v * v * peval sixtyQ u) :=
  _root_.HigherRankBarrington.sixty_closure h

theorem sixty_cosine {u v : K} (h : u * v = 1) :
    v * v * peval sixtyQ u * 4 = (4 * (u + v) + 1) * (4 * (u + v) + 1) - 45 :=
  _root_.HigherRankBarrington.sixty_cosine h

theorem repeated_identity {l m r : K} (h : l * m = 1) (hr : r = 1 + l + m) :
    repeatedTrace l m r * repeatedTrace m l r - r * r
      = (r - 3) * (r - 1) * (2 * r ^ 4 - 4 * r ^ 3 - 4 * r ^ 2 + 4 * r + 3) :=
  _root_.HigherRankBarrington.repeated_identity h hr

end
section
variable {K : Type u} [ORing K]
theorem repeated_quartic_pos {r : K} (h1 : -1 ≤ r) (h2 : r ≤ 1) : 0 < peval repeatedQ r :=
  _root_.HigherRankBarrington.repeated_quartic_pos h1 h2

theorem repeated_excluded {l m r : K} (h : l * m = 1) (hr : r = 1 + l + m) (h1 : -1 < r) (h2 : r < 1) :
    repeatedTrace l m r * repeatedTrace m l r ≠ r * r :=
  _root_.HigherRankBarrington.repeated_excluded h hr h1 h2

end
end HigherRankBarrington.SpecThms

namespace HigherRankBarrington.SpecInst
open HigherRankBarrington

theorem ofNat_nat {K : Type u} [CSemi K] (n : Nat) : (instOfNatCSemi n : OfNat K n).ofNat = CSemi.nat n := rfl
theorem pow_npow {K : Type u} [CSemi K] : @HPow.hPow K Nat K instPowCSemi = npow := rfl

theorem int_add : @Add.add Int instORingInt.toAdd = Int.add := rfl
theorem int_mul : @Mul.mul Int instORingInt.toMul = Int.mul := rfl
theorem int_nat : instORingInt.nat = Int.ofNat := rfl
theorem int_neg : @Neg.neg Int instORingInt.toNeg = Int.neg := rfl
theorem int_sub : @Sub.sub Int instORingInt.toSub = Int.sub := rfl
theorem int_lt : @LT.lt Int instORingInt.toLT = Int.lt := rfl
theorem int_le : @LE.le Int instORingInt.toLE = Int.le := rfl

theorem rat_add : @Add.add Rat instOFieldRat.toAdd = ratAdd := rfl
theorem rat_mul : @Mul.mul Rat instOFieldRat.toMul = ratMul := rfl
theorem rat_nat : instOFieldRat.nat = ratNat := rfl
theorem rat_neg : @Neg.neg Rat instOFieldRat.toNeg = Rat.neg := rfl
theorem rat_sub : @Sub.sub Rat instOFieldRat.toSub = (fun a b => ratAdd a (Rat.neg b)) := rfl
theorem rat_inv : @Inv.inv Rat instOFieldRat.toInv = ratInv := rfl
theorem rat_lt : @LT.lt Rat instOFieldRat.toLT = @LT.lt Rat Rat.instLT := rfl
theorem rat_le : @LE.le Rat instOFieldRat.toLE = @LE.le Rat Rat.instLE := rfl

section
variable {K : Type u} [CRing K]
theorem cx_add (a b : Cx K) : instCRingCx.toAdd.add a b = ⟨a.re + b.re, a.im + b.im⟩ := rfl
theorem cx_mul (a b : Cx K) :
    instCRingCx.toMul.mul a b = ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩ := rfl
theorem cx_neg (a : Cx K) : instCRingCx.toNeg.neg a = ⟨-a.re, -a.im⟩ := rfl
theorem cx_sub (a b : Cx K) : instCRingCx.toSub.sub a b = ⟨a.re - b.re, a.im - b.im⟩ := rfl
theorem cx_nat (n : Nat) : (instCRingCx : CRing (Cx K)).nat n = ⟨CSemi.nat n, CSemi.nat 0⟩ := rfl

theorem m3_add : (instNRingM3 : NRing (M3 K)).toAdd.add = M3.add := rfl
theorem m3_mul : (instNRingM3 : NRing (M3 K)).toMul.mul = M3.mul := rfl
theorem m3_neg : (instNRingM3 : NRing (M3 K)).toNeg.neg = M3.neg := rfl
theorem m3_sub : (instNRingM3 : NRing (M3 K)).toSub.sub = M3.sub := rfl
theorem m3_zero : (instNRingM3 : NRing (M3 K)).zero = M3.zero := rfl
theorem m3_one : (instNRingM3 : NRing (M3 K)).one = M3.one := rfl

theorem ops_add : (opsOfCRing : Ops K).toAdd.add = Add.add := rfl
theorem ops_mul : (opsOfCRing : Ops K).toMul.mul = Mul.mul := rfl
theorem ops_sub : (opsOfCRing : Ops K).toSub.sub = Sub.sub := rfl
theorem ops_neg : (opsOfCRing : Ops K).toNeg.neg = Neg.neg := rfl
theorem ops_num : (opsOfCRing : Ops K).num = CSemi.nat := rfl
end

section
variable {p q : Int}
theorem qe_add (a b : QE p q) :
    QE.instCRingQE.toAdd.add a b = ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩ := rfl
theorem qe_mul : (QE.instCRingQE : CRing (QE p q)).toMul.mul = QE.mul := rfl
theorem qe_neg (a : QE p q) : QE.instCRingQE.toNeg.neg a = ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩ := rfl
theorem qe_sub (a b : QE p q) :
    QE.instCRingQE.toSub.sub a b = ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩ := rfl
theorem qe_nat (n : Nat) : (QE.instCRingQE : CRing (QE p q)).nat n = ⟨Int.ofNat n, 0, 0, 0⟩ := rfl
end

theorem ex_add : @Add.add Ex instAddEx = Ex.add := rfl
theorem ex_mul : @Mul.mul Ex instMulEx = Ex.mul := rfl
theorem ex_sub : @Sub.sub Ex instSubEx = Ex.sub := rfl
theorem ex_neg : @Neg.neg Ex instNegEx = Ex.neg := rfl
theorem ex_num (n : Nat) : (instOfNatEx n).ofNat = Ex.num n := rfl
theorem ex_pow : @HPow.hPow Ex Nat Ex instPowEx = Ex.pow := rfl
theorem ex_ops_add : opsEx.toAdd.add = Ex.add := rfl
theorem ex_ops_mul : opsEx.toMul.mul = Ex.mul := rfl
theorem ex_ops_sub : opsEx.toSub.sub = Ex.sub := rfl
theorem ex_ops_neg : opsEx.toNeg.neg = Ex.neg := rfl
theorem ex_ops_num : opsEx.num = Ex.num := rfl
end HigherRankBarrington.SpecInst

namespace H2Check
open Lean

/-- Restated classes, structures, inductive types and the numeral and power instances. -/
def algebraNames : List Name := [`HigherRankBarrington.CSemi,
  `HigherRankBarrington.CRing,
  `HigherRankBarrington.instOfNatCSemi,
  `HigherRankBarrington.npow,
  `HigherRankBarrington.instPowCSemi,
  `HigherRankBarrington.Ex,
  `HigherRankBarrington.ORing,
  `HigherRankBarrington.OField,
  `HigherRankBarrington.Ops,
  `HigherRankBarrington.opsOfCRing,
  `HigherRankBarrington.M3,
  `HigherRankBarrington.Cx,
  `HigherRankBarrington.QE,
  `HigherRankBarrington.Su2Gate,
  `HigherRankBarrington.NRing,
  `HigherRankBarrington.M2]

/-- Restated definitions. -/
def definitionNames : List Name := [`HigherRankBarrington.lk,
  `HigherRankBarrington.evM,
  `HigherRankBarrington.evP,
  `HigherRankBarrington.mergeAux,
  `HigherRankBarrington.merge,
  `HigherRankBarrington.cmpM,
  `HigherRankBarrington.addAux,
  `HigherRankBarrington.addP,
  `HigherRankBarrington.scaleP,
  `HigherRankBarrington.mulS,
  `HigherRankBarrington.altP,
  `HigherRankBarrington.mulGo,
  `HigherRankBarrington.mulP,
  `HigherRankBarrington.eqM,
  `HigherRankBarrington.eqP,
  `HigherRankBarrington.powP,
  `HigherRankBarrington.consP,
  `HigherRankBarrington.cancAux,
  `HigherRankBarrington.canc,
  `HigherRankBarrington.numP,
  `HigherRankBarrington.Ex.nf,
  `HigherRankBarrington.chk,
  `HigherRankBarrington.Ex.ev,
  `HigherRankBarrington.Rp,
  `HigherRankBarrington.Lk,
  `HigherRankBarrington.Rf,
  `HigherRankBarrington.X,
  `HigherRankBarrington.monEx,
  `HigherRankBarrington.termEx,
  `HigherRankBarrington.alt,
  `HigherRankBarrington.pkGo,
  `HigherRankBarrington.pk,
  `HigherRankBarrington.RelsHold,
  `HigherRankBarrington.relL,
  `HigherRankBarrington.relR,
  `HigherRankBarrington.mkQ,
  `HigherRankBarrington.Rep,
  `HigherRankBarrington.ratAdd,
  `HigherRankBarrington.ratMul,
  `HigherRankBarrington.ratInv,
  `HigherRankBarrington.ratNat,
  `HigherRankBarrington.ic,
  `HigherRankBarrington.peval,
  `HigherRankBarrington.icEx,
  `HigherRankBarrington.pevEx,
  `HigherRankBarrington.padd,
  `HigherRankBarrington.psmul,
  `HigherRankBarrington.pmul,
  `HigherRankBarrington.hev,
  `HigherRankBarrington.mulLin,
  `HigherRankBarrington.dpow,
  `HigherRankBarrington.bform,
  `HigherRankBarrington.allPos,
  `HigherRankBarrington.posOn,
  `HigherRankBarrington.posChain,
  `HigherRankBarrington.lastOf,
  `HigherRankBarrington.pdd,
  `HigherRankBarrington.loMul,
  `HigherRankBarrington.hiMul,
  `HigherRankBarrington.pevalBox,
  `HigherRankBarrington.pddBox,
  `HigherRankBarrington.incOn,
  `HigherRankBarrington.pflip,
  `HigherRankBarrington.M3.mul,
  `HigherRankBarrington.M3.add,
  `HigherRankBarrington.M3.sub,
  `HigherRankBarrington.M3.tr,
  `HigherRankBarrington.M3.trace,
  `HigherRankBarrington.M3.second,
  `HigherRankBarrington.M3.det,
  `HigherRankBarrington.M3.normSq,
  `HigherRankBarrington.M3.cols,
  `HigherRankBarrington.cross,
  `HigherRankBarrington.rotXY,
  `HigherRankBarrington.rotZ,
  `HigherRankBarrington.M3.c1,
  `HigherRankBarrington.M3.c2,
  `HigherRankBarrington.M3.c3,
  `HigherRankBarrington.M3.ev,
  `HigherRankBarrington.M3.zero,
  `HigherRankBarrington.M3.smul,
  `HigherRankBarrington.Cx.normSq,
  `HigherRankBarrington.Cx.conj,
  `HigherRankBarrington.Cx.ofK,
  `HigherRankBarrington.mulRoot,
  `HigherRankBarrington.fromRoots,
  `HigherRankBarrington.padZeros,
  `HigherRankBarrington.prodNeg,
  `HigherRankBarrington.QE.mul,
  `HigherRankBarrington.QE.beq,
  `HigherRankBarrington.rowComb,
  `HigherRankBarrington.mmulL,
  `HigherRankBarrington.maddL,
  `HigherRankBarrington.msubL,
  `HigherRankBarrington.msmulL,
  `HigherRankBarrington.kronL,
  `HigherRankBarrington.diagL,
  `HigherRankBarrington.transL,
  `HigherRankBarrington.traceL,
  `HigherRankBarrington.subL,
  `HigherRankBarrington.detL,
  `HigherRankBarrington.HasRank,
  `HigherRankBarrington.gateL,
  `HigherRankBarrington.Q8,
  `HigherRankBarrington.htA,
  `HigherRankBarrington.htB,
  `HigherRankBarrington.htP,
  `HigherRankBarrington.htQ,
  `HigherRankBarrington.htS,
  `HigherRankBarrington.Q12,
  `HigherRankBarrington.swA,
  `HigherRankBarrington.swA',
  `HigherRankBarrington.swW,
  `HigherRankBarrington.swCore,
  `HigherRankBarrington.rtA,
  `HigherRankBarrington.rtA',
  `HigherRankBarrington.rtW,
  `HigherRankBarrington.rtB,
  `HigherRankBarrington.rtB',
  `HigherRankBarrington.rtP,
  `HigherRankBarrington.rtP',
  `HigherRankBarrington.rtQ,
  `HigherRankBarrington.rtQ',
  `HigherRankBarrington.rtS,
  `HigherRankBarrington.dAx,
  `HigherRankBarrington.rotA,
  `HigherRankBarrington.rotB,
  `HigherRankBarrington.axY,
  `HigherRankBarrington.axZ,
  `HigherRankBarrington.frameG,
  `HigherRankBarrington.frameA,
  `HigherRankBarrington.gateU,
  `HigherRankBarrington.gateV,
  `HigherRankBarrington.gateS,
  `HigherRankBarrington.qmul,
  `HigherRankBarrington.commQ,
  `HigherRankBarrington.closedU,
  `HigherRankBarrington.closedV,
  `HigherRankBarrington.det3,
  `HigherRankBarrington.minC,
  `HigherRankBarrington.minS,
  `HigherRankBarrington.min2,
  `HigherRankBarrington.n9,
  `HigherRankBarrington.brA,
  `HigherRankBarrington.brB,
  `HigherRankBarrington.windowP,
  `HigherRankBarrington.traceF,
  `HigherRankBarrington.secondF,
  `HigherRankBarrington.gaugeB,
  `HigherRankBarrington.InBracket,
  `HigherRankBarrington.curve12,
  `HigherRankBarrington.curve13,
  `HigherRankBarrington.quintic,
  `HigherRankBarrington.quartic,
  `HigherRankBarrington.gapNum,
  `HigherRankBarrington.gapDen,
  `HigherRankBarrington.bezoutA,
  `HigherRankBarrington.bezoutB,
  `HigherRankBarrington.InWindow,
  `HigherRankBarrington.swapClosure,
  `HigherRankBarrington.NRing.conj,
  `HigherRankBarrington.NRing.gateOp,
  `HigherRankBarrington.hMat,
  `HigherRankBarrington.tiltM,
  `HigherRankBarrington.M3.one,
  `HigherRankBarrington.M3.neg,
  `HigherRankBarrington.adjointU,
  `HigherRankBarrington.adjointV,
  `HigherRankBarrington.transported,
  `HigherRankBarrington.sel3,
  `HigherRankBarrington.offPair,
  `HigherRankBarrington.outPair,
  `HigherRankBarrington.delta,
  `HigherRankBarrington.blockEntry,
  `HigherRankBarrington.det2,
  `HigherRankBarrington.det3',
  `HigherRankBarrington.det4,
  `HigherRankBarrington.det5,
  `HigherRankBarrington.M3.at,
  `HigherRankBarrington.swapD,
  `HigherRankBarrington.swapD',
  `HigherRankBarrington.swapM,
  `HigherRankBarrington.cycD,
  `HigherRankBarrington.cycM,
  `HigherRankBarrington.cycTrace,
  `HigherRankBarrington.minorTab1,
  `HigherRankBarrington.minorTab2,
  `HigherRankBarrington.minorTab3,
  `HigherRankBarrington.minorTab4,
  `HigherRankBarrington.minorTab5,
  `HigherRankBarrington.tabl,
  `HigherRankBarrington.tabCheck,
  `HigherRankBarrington.SchurStable,
  `HigherRankBarrington.spin2Contracting,
  `HigherRankBarrington.spin1Nilpotent,
  `HigherRankBarrington.M2.mul,
  `HigherRankBarrington.M2.add,
  `HigherRankBarrington.M2.scalar,
  `HigherRankBarrington.planeH,
  `HigherRankBarrington.planeJ,
  `HigherRankBarrington.planeComb,
  `HigherRankBarrington.offDiag,
  `HigherRankBarrington.sixtyQ,
  `HigherRankBarrington.sixty,
  `HigherRankBarrington.diagUV,
  `HigherRankBarrington.sixtyTrace,
  `HigherRankBarrington.repeatedTrace,
  `HigherRankBarrington.repeatedQ]

/-- Restated theorems. -/
def theoremNames : List Name := [`HigherRankBarrington.add_zero',
  `HigherRankBarrington.mul_zero',
  `HigherRankBarrington.mul_one',
  `HigherRankBarrington.add_mul',
  `HigherRankBarrington.add_left_comm',
  `HigherRankBarrington.mul_left_comm',
  `HigherRankBarrington.add_add_comm',
  `HigherRankBarrington.mul_mul_comm',
  `HigherRankBarrington.nat_add,
  `HigherRankBarrington.nat_mul,
  `HigherRankBarrington.beq_sound,
  `HigherRankBarrington.cmpM_eq,
  `HigherRankBarrington.eqM_sound,
  `HigherRankBarrington.eqP_sound,
  `HigherRankBarrington.evM_mergeAux,
  `HigherRankBarrington.evM_merge,
  `HigherRankBarrington.evP_addAux,
  `HigherRankBarrington.evP_addP,
  `HigherRankBarrington.evP_scaleP,
  `HigherRankBarrington.evP_mulS,
  `HigherRankBarrington.evP_altP,
  `HigherRankBarrington.evP_mulGo,
  `HigherRankBarrington.evP_mulP,
  `HigherRankBarrington.evP_one,
  `HigherRankBarrington.evP_powP,
  `HigherRankBarrington.evP_consP,
  `HigherRankBarrington.sub_balance,
  `HigherRankBarrington.evP_cancAux,
  `HigherRankBarrington.evP_canc,
  `HigherRankBarrington.add_right_cancel',
  `HigherRankBarrington.Rp.canc,
  `HigherRankBarrington.Rp.add,
  `HigherRankBarrington.neg_mul',
  `HigherRankBarrington.Rp.neg,
  `HigherRankBarrington.Rp.mul,
  `HigherRankBarrington.Rp.one,
  `HigherRankBarrington.Rp.powGo,
  `HigherRankBarrington.nf_sound,
  `HigherRankBarrington.chk_sound,
  `HigherRankBarrington.ring_eq,
  `HigherRankBarrington.lc1,
  `HigherRankBarrington.stepc,
  `HigherRankBarrington.lc2,
  `HigherRankBarrington.lc3,
  `HigherRankBarrington.lc4,
  `HigherRankBarrington.lcx1,
  `HigherRankBarrington.lcx2,
  `HigherRankBarrington.lcx3,
  `HigherRankBarrington.lcx4,
  `HigherRankBarrington.rel_eq,
  `HigherRankBarrington.cert,
  `HigherRankBarrington.le_refl,
  `HigherRankBarrington.le_of_eq,
  `HigherRankBarrington.le_of_lt,
  `HigherRankBarrington.lt_of_le_of_lt,
  `HigherRankBarrington.lt_of_lt_of_le,
  `HigherRankBarrington.le_trans,
  `HigherRankBarrington.not_le_of_lt,
  `HigherRankBarrington.ne_of_lt,
  `HigherRankBarrington.ne_of_gt,
  `HigherRankBarrington.lt_or_le,
  `HigherRankBarrington.le_antisymm,
  `HigherRankBarrington.lt_shift,
  `HigherRankBarrington.le_shift,
  `HigherRankBarrington.le_shift1,
  `HigherRankBarrington.lt_shift1,
  `HigherRankBarrington.sub_nonneg,
  `HigherRankBarrington.sub_pos,
  `HigherRankBarrington.le_of_sub,
  `HigherRankBarrington.lt_of_sub,
  `HigherRankBarrington.add_nonneg,
  `HigherRankBarrington.add_pos,
  `HigherRankBarrington.add_pos',
  `HigherRankBarrington.add_le_add,
  `HigherRankBarrington.mul_nonneg,
  `HigherRankBarrington.mul_ne_zero,
  `HigherRankBarrington.eq_zero_of_mul,
  `HigherRankBarrington.mul_cancel,
  `HigherRankBarrington.sq_nonneg,
  `HigherRankBarrington.nonneg_of_mul,
  `HigherRankBarrington.pos_of_mul,
  `HigherRankBarrington.le_of_mul_le,
  `HigherRankBarrington.lt_of_mul_lt,
  `HigherRankBarrington.mul_le_mul_left,
  `HigherRankBarrington.zero_le_one,
  `HigherRankBarrington.nat_nonneg,
  `HigherRankBarrington.nat_pos,
  `HigherRankBarrington.lit_pos,
  `HigherRankBarrington.lit_ne,
  `HigherRankBarrington.pow_ne,
  `HigherRankBarrington.two_pos,
  `HigherRankBarrington.lt_of_sq_lt,
  `HigherRankBarrington.eq_of_sq_eq,
  `HigherRankBarrington.eq_zero_of_sq,
  `HigherRankBarrington.le_lcx1,
  `HigherRankBarrington.lt_lcx1,
  `HigherRankBarrington.le_lcx2,
  `HigherRankBarrington.lt_lcx2,
  `HigherRankBarrington.nat_le,
  `HigherRankBarrington.nat_lt,
  `HigherRankBarrington.mkQ_rep,
  `HigherRankBarrington.den_pos,
  `HigherRankBarrington.rat_den_dvd,
  `HigherRankBarrington.rat_eq_of_cross,
  `HigherRankBarrington.int_cancel,
  `HigherRankBarrington.Rep.pos,
  `HigherRankBarrington.Rep.uniq,
  `HigherRankBarrington.Rep.self,
  `HigherRankBarrington.rat_lt_iff,
  `HigherRankBarrington.Rep.lt_iff,
  `HigherRankBarrington.Rep.add,
  `HigherRankBarrington.Rep.mul,
  `HigherRankBarrington.Rep.neg,
  `HigherRankBarrington.ratNat_rep,
  `HigherRankBarrington.ratInv_mul,
  `HigherRankBarrington.rat_lt_tri,
  `HigherRankBarrington.rat_irrefl,
  `HigherRankBarrington.rat_le_iff,
  `HigherRankBarrington.rat_lt_trans,
  `HigherRankBarrington.ic_subNatNat,
  `HigherRankBarrington.ic_neg,
  `HigherRankBarrington.ic_add,
  `HigherRankBarrington.ic_mul,
  `HigherRankBarrington.pevEx_ev,
  `HigherRankBarrington.peval_padd,
  `HigherRankBarrington.peval_psmul,
  `HigherRankBarrington.peval_pmul,
  `HigherRankBarrington.length_psmul,
  `HigherRankBarrington.length_padd,
  `HigherRankBarrington.length_snoc,
  `HigherRankBarrington.length_mulLin,
  `HigherRankBarrington.length_dpow,
  `HigherRankBarrington.length_bform,
  `HigherRankBarrington.hev_psmul,
  `HigherRankBarrington.hev_padd,
  `HigherRankBarrington.hev_snoc,
  `HigherRankBarrington.hev_mulLin,
  `HigherRankBarrington.hev_dpow,
  `HigherRankBarrington.hev_bform,
  `HigherRankBarrington.npow_nonneg,
  `HigherRankBarrington.npow_pos,
  `HigherRankBarrington.allPos_cons,
  `HigherRankBarrington.hev_nonneg,
  `HigherRankBarrington.hev_pos,
  `HigherRankBarrington.ic_pos,
  `HigherRankBarrington.ic_lt,
  `HigherRankBarrington.posOn_sound,
  `HigherRankBarrington.posChain_sound,
  `HigherRankBarrington.peval_neg_of,
  `HigherRankBarrington.peval_sub,
  `HigherRankBarrington.ic_le,
  `HigherRankBarrington.loMul_le,
  `HigherRankBarrington.hiMul_ge,
  `HigherRankBarrington.pevalBox_sound,
  `HigherRankBarrington.pddBox_sound,
  `HigherRankBarrington.incOn_sound,
  `HigherRankBarrington.peval_pflip,
  `HigherRankBarrington.M3.ev_mul,
  `HigherRankBarrington.M3.ev_add,
  `HigherRankBarrington.M3.ev_sub,
  `HigherRankBarrington.M3.ev_tr,
  `HigherRankBarrington.M3.ext',
  `HigherRankBarrington.M3.det_mul,
  `HigherRankBarrington.M3.cayley_hamilton,
  `HigherRankBarrington.M3.trace_cube,
  `HigherRankBarrington.eq_zero_or,
  `HigherRankBarrington.mul_eq_zero,
  `HigherRankBarrington.M3.cube_zero_iff,
  `HigherRankBarrington.Cx.ext',
  `HigherRankBarrington.Cx.normSq_mul,
  `HigherRankBarrington.Cx.normSq_neg,
  `HigherRankBarrington.Cx.ic_eq,
  `HigherRankBarrington.mulRoot_zero,
  `HigherRankBarrington.mulRoot_pad,
  `HigherRankBarrington.head_fromRoots,
  `HigherRankBarrington.Cx.normSq_nonneg,
  `HigherRankBarrington.Cx.eq_zero_or,
  `HigherRankBarrington.split_zero_roots,
  `HigherRankBarrington.prodNeg_small,
  `HigherRankBarrington.int_sq_ge_one,
  `HigherRankBarrington.mem_map_ic,
  `HigherRankBarrington.mem_padC,
  `HigherRankBarrington.kronecker_obstruction,
  `HigherRankBarrington.QE.ext',
  `HigherRankBarrington.QE.beq_iff,
  `HigherRankBarrington.half_turn_closed,
  `HigherRankBarrington.half_turn_index_four,
  `HigherRankBarrington.rational_swap_closed,
  `HigherRankBarrington.rational_swap_linked,
  `HigherRankBarrington.rational_swap_core,
  `HigherRankBarrington.rational_swap_rank,
  `HigherRankBarrington.rank_two_gate_closed,
  `HigherRankBarrington.rank_two_gate_linked,
  `HigherRankBarrington.rank_two_gate_operator,
  `HigherRankBarrington.rank_two_first_power,
  `HigherRankBarrington.rank_two_square,
  `HigherRankBarrington.prod4,
  `HigherRankBarrington.gateU_ev,
  `HigherRankBarrington.gateV_ev,
  `HigherRankBarrington.commutator_axis,
  `HigherRankBarrington.axis_unit,
  `HigherRankBarrington.gateU_a11,
  `HigherRankBarrington.gateU_a12,
  `HigherRankBarrington.gateU_a13,
  `HigherRankBarrington.gateU_a21,
  `HigherRankBarrington.gateU_a22,
  `HigherRankBarrington.gateU_a23,
  `HigherRankBarrington.gateU_a31,
  `HigherRankBarrington.gateU_a32,
  `HigherRankBarrington.gateU_a33,
  `HigherRankBarrington.gateU_closed,
  `HigherRankBarrington.gateV_a11,
  `HigherRankBarrington.gateV_a12,
  `HigherRankBarrington.gateV_a13,
  `HigherRankBarrington.gateV_a21,
  `HigherRankBarrington.gateV_a22,
  `HigherRankBarrington.gateV_a23,
  `HigherRankBarrington.gateV_a31,
  `HigherRankBarrington.gateV_a32,
  `HigherRankBarrington.gateV_a33,
  `HigherRankBarrington.gateV_closed,
  `HigherRankBarrington.det_gauge_split,
  `HigherRankBarrington.det_same,
  `HigherRankBarrington.det_cosine,
  `HigherRankBarrington.det_sine,
  `HigherRankBarrington.su2_det_law,
  `HigherRankBarrington.trace_gauge_split,
  `HigherRankBarrington.trace_C,
  `HigherRankBarrington.trace_S,
  `HigherRankBarrington.trace_K,
  `HigherRankBarrington.trace_L,
  `HigherRankBarrington.trace_0,
  `HigherRankBarrington.su2_trace_law,
  `HigherRankBarrington.second_gauge_split,
  `HigherRankBarrington.second_C,
  `HigherRankBarrington.second_S,
  `HigherRankBarrington.second_K,
  `HigherRankBarrington.second_L,
  `HigherRankBarrington.second_sine,
  `HigherRankBarrington.second_same,
  `HigherRankBarrington.second_cosine,
  `HigherRankBarrington.su2_second_law,
  `HigherRankBarrington.su2_trace_form,
  `HigherRankBarrington.su2_second_form,
  `HigherRankBarrington.one_ne_zero,
  `HigherRankBarrington.gate_nonzero,
  `HigherRankBarrington.unit_parallel,
  `HigherRankBarrington.closure_d,
  `HigherRankBarrington.su2_nilpotent_iff,
  `HigherRankBarrington.su2_nilpotent_exists,
  `HigherRankBarrington.branch_forces_n9,
  `HigherRankBarrington.c0_forms,
  `HigherRankBarrington.su2_nilpotent_c0,
  `HigherRankBarrington.gate_window,
  `HigherRankBarrington.outside_nonzero,
  `HigherRankBarrington.n9_roots_bracketed,
  `HigherRankBarrington.unique_of_inc,
  `HigherRankBarrington.neg_bracket,
  `HigherRankBarrington.n9_root_unique,
  `HigherRankBarrington.pos_on_bracket,
  `HigherRankBarrington.neg_of_mul,
  `HigherRankBarrington.branch_signs,
  `HigherRankBarrington.n9_sign_changes,
  `HigherRankBarrington.su2_nilpotent_locus,
  `HigherRankBarrington.curve13_nonzero,
  `HigherRankBarrington.curve12_bracket,
  `HigherRankBarrington.gap_signs,
  `HigherRankBarrington.curve12_sign_change,
  `HigherRankBarrington.swap_curve_closure,
  `HigherRankBarrington.swap_curve_gap,
  `HigherRankBarrington.swap_curve_third,
  `HigherRankBarrington.quintic_closure,
  `HigherRankBarrington.quintic_bezout,
  `HigherRankBarrington.swap_curve_excluded,
  `HigherRankBarrington.quintic_coprime,
  `HigherRankBarrington.NRing.add_zero,
  `HigherRankBarrington.NRing.add_right_cancel,
  `HigherRankBarrington.NRing.neg_add,
  `HigherRankBarrington.NRing.zero_mul,
  `HigherRankBarrington.NRing.mul_zero,
  `HigherRankBarrington.NRing.neg_mul,
  `HigherRankBarrington.NRing.mul_neg,
  `HigherRankBarrington.NRing.neg_neg,
  `HigherRankBarrington.NRing.add_add_comm,
  `HigherRankBarrington.NRing.neg_add_rev,
  `HigherRankBarrington.NRing.mul_sub,
  `HigherRankBarrington.NRing.sub_mul,
  `HigherRankBarrington.NRing.gate_factorisation,
  `HigherRankBarrington.NRing.transport_first,
  `HigherRankBarrington.NRing.transport_second,
  `HigherRankBarrington.short_arc_bound,
  `HigherRankBarrington.wide_arc_bound,
  `HigherRankBarrington.closure_margin,
  `HigherRankBarrington.endpoint_value,
  `HigherRankBarrington.hMat_normSq,
  `HigherRankBarrington.displacement_law,
  `HigherRankBarrington.M3.mul_assoc',
  `HigherRankBarrington.M3.mul_add',
  `HigherRankBarrington.M3.add_mul'',
  `HigherRankBarrington.M3.one_mul',
  `HigherRankBarrington.M3.mul_one'',
  `HigherRankBarrington.row_isometry,
  `HigherRankBarrington.M3.normSq_mul_right,
  `HigherRankBarrington.M3.normSq_tr,
  `HigherRankBarrington.M3.tr_mul,
  `HigherRankBarrington.M3.normSq_conj,
  `HigherRankBarrington.M3.normSq_sub_comm,
  `HigherRankBarrington.displace_A,
  `HigherRankBarrington.rotA_orth,
  `HigherRankBarrington.displace_B,
  `HigherRankBarrington.rotB_orth,
  `HigherRankBarrington.transported_norms,
  `HigherRankBarrington.su3_pointwise_failure,
  `HigherRankBarrington.all_mem,
  `HigherRankBarrington.det5_congr,
  `HigherRankBarrington.det5_table,
  `HigherRankBarrington.swapD_square,
  `HigherRankBarrington.sel3_scale,
  `HigherRankBarrington.blockEntry_scale,
  `HigherRankBarrington.det2_scale,
  `HigherRankBarrington.det3_scale,
  `HigherRankBarrington.det4_scale,
  `HigherRankBarrington.det5_scale,
  `HigherRankBarrington.cycD_square,
  `HigherRankBarrington.transposition_minor_one,
  `HigherRankBarrington.transposition_minor_two,
  `HigherRankBarrington.transposition_minor_three,
  `HigherRankBarrington.transposition_minor_scale,
  `HigherRankBarrington.three_cycle_minor_one,
  `HigherRankBarrington.three_cycle_minor_two,
  `HigherRankBarrington.Cx.mul_eq_zero,
  `HigherRankBarrington.Cx.mul_ne_zero,
  `HigherRankBarrington.Cx.lit_ne,
  `HigherRankBarrington.Cx.cancel,
  `HigherRankBarrington.Cx.pow_ne,
  `HigherRankBarrington.swap_elim_one,
  `HigherRankBarrington.swap_elim_two,
  `HigherRankBarrington.swap_elim_three,
  `HigherRankBarrington.swap_mixing,
  `HigherRankBarrington.swap_ratio_one,
  `HigherRankBarrington.swap_ratio_two,
  `HigherRankBarrington.swap_forced,
  `HigherRankBarrington.unit_ne,
  `HigherRankBarrington.cycle_rearranged,
  `HigherRankBarrington.cycle_one_split,
  `HigherRankBarrington.cycle_one_sum,
  `HigherRankBarrington.cycle_two_split,
  `HigherRankBarrington.cycle_two_sum,
  `HigherRankBarrington.cycle_cubic,
  `HigherRankBarrington.inverse_unique,
  `HigherRankBarrington.eq_of_sub,
  `HigherRankBarrington.cycTrace_value,
  `HigherRankBarrington.transposition_excluded,
  `HigherRankBarrington.unit_sum_rigid,
  `HigherRankBarrington.three_cycle_excluded,
  `HigherRankBarrington.schur_small,
  `HigherRankBarrington.doublet_first,
  `HigherRankBarrington.doublet_second,
  `HigherRankBarrington.spin2_root_modulus,
  `HigherRankBarrington.a5_dichotomy,
  `HigherRankBarrington.M2.ext',
  `HigherRankBarrington.plane_relations,
  `HigherRankBarrington.plane_square,
  `HigherRankBarrington.plane_invertible,
  `HigherRankBarrington.commuting_proportional,
  `HigherRankBarrington.commutant_scalar,
  `HigherRankBarrington.sixty_closure,
  `HigherRankBarrington.sixty_cosine,
  `HigherRankBarrington.repeated_identity,
  `HigherRankBarrington.repeated_quartic_pos,
  `HigherRankBarrington.repeated_excluded]

/-- Structure locks: name, universe parameter count, parameter count, constructor leaf names, field names. -/
def structureLocks : List (Name × Nat × Nat × List Name × List Name) := [
  (`HigherRankBarrington.CSemi, 1, 1, [`mk],
    [`toAdd, `toMul, `nat, `add_assoc, `add_comm, `mul_assoc, `mul_comm, `mul_add, `zero_add, `zero_mul, `one_mul, `nat_succ]),
  (`HigherRankBarrington.Lk, 1, 5, [`mk],
    [`eq]),
  (`HigherRankBarrington.CRing, 1, 1, [`mk],
    [`toCSemi, `toNeg, `toSub, `add_neg, `sub_eq]),
  (`HigherRankBarrington.Rf, 1, 5, [`mk],
    [`eq]),
  (`HigherRankBarrington.OField, 1, 1, [`mk],
    [`toORing, `toInv, `mul_inv]),
  (`HigherRankBarrington.ORing, 1, 1, [`mk],
    [`toCRing, `toLE, `toLT, `lt_irrefl, `lt_trans, `lt_tri, `le_iff, `add_lt_add_left, `mul_pos, `zero_lt_one]),
  (`HigherRankBarrington.M3, 1, 1, [`mk],
    [`a11, `a12, `a13, `a21, `a22, `a23, `a31, `a32, `a33]),
  (`HigherRankBarrington.Ops, 1, 1, [`mk],
    [`toAdd, `toMul, `toSub, `toNeg, `num]),
  (`HigherRankBarrington.Cx, 1, 1, [`mk],
    [`re, `im]),
  (`HigherRankBarrington.QE, 0, 2, [`mk],
    [`c0, `c1, `c2, `c3]),
  (`HigherRankBarrington.Su2Gate, 1, 7, [`mk],
    [`circle, `axes, `closure, `inv]),
  (`HigherRankBarrington.NRing, 1, 1, [`mk],
    [`toAdd, `toMul, `toNeg, `toSub, `zero, `one, `add_assoc, `add_comm, `zero_add, `add_neg, `sub_eq, `mul_assoc, `one_mul, `mul_one, `mul_add, `add_mul]),
  (`HigherRankBarrington.M2, 1, 1, [`mk],
    [`a11, `a12, `a21, `a22])]

/-- Constructor leaf names and field counts of the inductive expression type. -/
def expressionConstructors : List (Name × Nat) :=
  [(`num, 1), (`var, 1), (`add, 2), (`mul, 2), (`neg, 1), (`sub, 2), (`pow, 2)]

/-- Complete inventory by module. Each entry is a kind letter (`t` theorem, `d` definition, `i` inductive,
`c` constructor, `r` recursor), an axiom digit (`0` none, `1` propext, `2` Quot.sound, `3` both) and the name. -/
def inventory : List (Name × String) := [
  (`HigherRankBarrington.Ring,
    "c0CRing.mk c0CSemi.mk c0Ex.add c0Ex.mul c0Ex.neg c0Ex.num c0Ex.pow c0Ex.sub c0Ex.var c0Lk.mk c0Rf.mk \
    d0CRing.casesOn d0CRing.ctorIdx d0CRing.mk._flat_ctor d0CRing.mk.noConfusion d0CRing.noConfusion \
    d0CRing.noConfusionType d0CRing.recOn d0CRing.toCSemi d0CRing.toNeg d0CRing.toSub d0CSemi.casesOn \
    d0CSemi.ctorIdx d0CSemi.mk._flat_ctor d0CSemi.mk.noConfusion d0CSemi.nat d0CSemi.noConfusion \
    d0CSemi.noConfusionType d0CSemi.recOn d0CSemi.toAdd d0CSemi.toMul d0Ex._sizeOf_1 d0Ex._sizeOf_inst \
    d0Ex.add.elim d0Ex.add.noConfusion d0Ex.below d0Ex.brecOn d0Ex.brecOn.go d0Ex.casesOn d0Ex.ctorElim \
    d0Ex.ctorElimType d0Ex.ctorIdx d0Ex.ctorIdx._impl d0Ex.ev d0Ex.ev._f d0Ex.ev._sunfold \
    d0Ex.ev._unsafe_rec d0Ex.mul.elim d0Ex.mul.noConfusion d0Ex.neg.elim d0Ex.neg.noConfusion d0Ex.nf \
    d0Ex.nf._f d0Ex.nf._sunfold d0Ex.nf._unsafe_rec d0Ex.nf.go d0Ex.nf.go._f d0Ex.nf.go._sunfold \
    d0Ex.nf.go._unsafe_rec d0Ex.nf.go.match_1 d0Ex.nf.match_1 d0Ex.noConfusion d0Ex.noConfusionType \
    d0Ex.num.elim d0Ex.num.noConfusion d0Ex.pow.elim d0Ex.pow.noConfusion d0Ex.recOn d0Ex.sub.elim \
    d0Ex.sub.noConfusion d0Ex.var.elim d0Ex.var.noConfusion d0Lk.casesOn d0Lk.mk._flat_ctor d0Lk.recOn \
    d0RelsHold d0RelsHold._f d0RelsHold._sunfold d0RelsHold._unsafe_rec d0RelsHold.match_1 d0Rf.casesOn \
    d0Rf.mk._flat_ctor d0Rf.recOn d0Rp d0Rp.powGo._f d0Rp.powGo.match_1_1 d0X \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.addAux.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cancAux.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cmpM.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqM.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqP.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evM.match_1.splitter \
    d0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evP.match_1.splitter d0addAux d0addAux._f \
    d0addAux._sunfold d0addAux._unsafe_rec d0addAux.match_1 d0addP d0addP._f d0addP._sunfold \
    d0addP._unsafe_rec d0addP.match_1 d0alt d0alt._f d0alt._sunfold d0alt._unsafe_rec d0alt.match_1 d0altP \
    d0altP._f d0altP._sunfold d0altP._unsafe_rec d0altP.match_1 d0beq_sound._f d0beq_sound.match_1_1 \
    d0beq_sound.match_1_3 d0beq_sound.match_1_5 d0canc d0canc._f d0canc._sunfold d0canc._unsafe_rec \
    d0cancAux d0cancAux._f d0cancAux._sunfold d0cancAux._unsafe_rec d0cancAux.match_1 d0cert._auto_1 d0chk \
    d0cmpM d0cmpM._f d0cmpM._sunfold d0cmpM._unsafe_rec d0cmpM.match_1 d0cmpM_eq._f d0cmpM_eq.match_1_1 \
    d0cmpM_eq.match_1_10 d0cmpM_eq.match_1_3 d0cmpM_eq.match_1_5 d0cmpM_eq.match_1_8 d0consP d0eqM d0eqM._f \
    d0eqM._sunfold d0eqM._unsafe_rec d0eqM.match_1 d0eqM_sound._f d0eqM_sound.match_1_1 \
    d0eqM_sound.match_1_3 d0eqM_sound.match_1_5 d0eqM_sound.match_1_8 d0eqP d0eqP._f d0eqP._sunfold \
    d0eqP._unsafe_rec d0eqP.match_1 d0eqP_sound._f d0eqP_sound.match_1_1 d0eqP_sound.match_1_10 \
    d0eqP_sound.match_1_3 d0eqP_sound.match_1_5 d0eqP_sound.match_1_8 d0evM d0evM._f d0evM._sunfold \
    d0evM._unsafe_rec d0evM.match_1 d0evM_merge._f d0evM_merge.match_1_1 d0evM_mergeAux._f \
    d0evM_mergeAux.match_1_1 d0evP d0evP._f d0evP._sunfold d0evP._unsafe_rec d0evP.match_1 d0evP_addAux._f \
    d0evP_addAux.match_1_1 d0evP_addP._f d0evP_addP.match_1_1 d0evP_altP._f d0evP_altP.match_1_1 \
    d0evP_canc._f d0evP_canc.match_1_1 d0evP_cancAux._f d0evP_cancAux.match_1_1 d0evP_mulGo._f \
    d0evP_mulGo.match_1_1 d0evP_mulS._f d0evP_mulS.match_1_1 d0evP_powP._f d0evP_powP.match_1_1 \
    d0evP_scaleP._f d0evP_scaleP.match_1_1 d0instAddEx d0instMulEx d0instNegEx d0instOfNatCSemi \
    d0instOfNatEx d0instPowCSemi d0instPowEx d0instSubEx d0lc1._auto_1 d0lc2._auto_1 d0lc3._auto_1 \
    d0lc4._auto_1 d0lcx1._auto_1 d0lcx2._auto_1 d0lcx3._auto_1 d0lcx4._auto_1 d0lk d0lk._f d0lk._sunfold \
    d0lk._unsafe_rec d0lk.match_1 d0merge d0merge._f d0merge._sunfold d0merge._unsafe_rec d0merge.match_1 \
    d0mergeAux d0mergeAux._f d0mergeAux._sunfold d0mergeAux._unsafe_rec d0monEx d0monEx._f d0monEx._sunfold \
    d0monEx._unsafe_rec d0monEx.match_1 d0mulGo d0mulGo._f d0mulGo._sunfold d0mulGo._unsafe_rec \
    d0mulGo.match_1 d0mulGo.match_3 d0mulP d0mulS d0mulS._f d0mulS._sunfold d0mulS._unsafe_rec \
    d0nf_sound._f d0nf_sound.match_1_1 d0npow d0npow._f d0npow._sunfold d0npow._unsafe_rec d0npow.match_1 \
    d0numP d0pk d0pkGo d0pkGo._f d0pkGo._sunfold d0pkGo._unsafe_rec d0pkGo.match_1 d0powP d0powP._f \
    d0powP._sunfold d0powP._unsafe_rec d0relL d0relL._f d0relL._sunfold d0relL._unsafe_rec d0relR d0relR._f \
    d0relR._sunfold d0relR._unsafe_rec d0rel_eq._f d0rel_eq.match_1_1 d0ring_eq._auto_1 d0scaleP \
    d0scaleP._f d0scaleP._sunfold d0scaleP._unsafe_rec d0sub_balance._f d0sub_balance.match_1_1 d0termEx \
    i0CRing i0CSemi i0Ex i0Lk i0Rf r0CRing.rec r0CSemi.rec r0Ex.rec r0Lk.rec r0Rf.rec t0CRing.add_neg \
    t0CRing.sub_eq t0CSemi.add_assoc t0CSemi.add_comm t0CSemi.mul_add t0CSemi.mul_assoc t0CSemi.mul_comm \
    t0CSemi.nat_succ t0CSemi.one_mul t0CSemi.zero_add t0CSemi.zero_mul t0Ex.add.inj t0Ex.add.sizeOf_spec \
    t0Ex.brecOn.eq t0Ex.mul.inj t0Ex.mul.sizeOf_spec t0Ex.neg.inj t0Ex.neg.sizeOf_spec t0Ex.num.inj \
    t0Ex.num.sizeOf_spec t0Ex.pow.inj t0Ex.pow.sizeOf_spec t0Ex.sub.inj t0Ex.sub.sizeOf_spec t0Ex.var.inj \
    t0Ex.var.sizeOf_spec t0Lk.eq t0Rf.eq t0Rp.add t0Rp.canc t0Rp.mul t0Rp.neg t0Rp.one t0Rp.powGo \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.addAux.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.addAux.match_1.eq_2 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.addAux.match_1.eq_3 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cancAux.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cmpM.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cmpM.match_1.eq_2 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cmpM.match_1.eq_3 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.cmpM.match_1.eq_4 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqM.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqM.match_1.eq_2 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqM.match_1.eq_3 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqM.match_1.eq_4 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqP.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqP.match_1.eq_2 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqP.match_1.eq_3 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.eqP.match_1.eq_4 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evM.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evM.match_1.eq_2 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evP.match_1.eq_1 \
    t0_private.HigherRankBarrington.Ring.0.HigherRankBarrington.evP.match_1.eq_2 t0addAux.eq_def \
    t0add_add_comm' t0add_left_comm' t0add_mul' t0add_right_cancel' t0add_zero' t0beq_sound \
    t0cancAux.eq_def t0cert t0chk_sound t0cmpM.eq_def t0cmpM_eq t0eqM.eq_def t0eqM_sound t0eqP.eq_def \
    t0eqP_sound t0evM_merge t0evM_mergeAux t0evP_addAux t0evP_addP t0evP_altP t0evP_canc t0evP_cancAux \
    t0evP_consP t0evP_mulGo t0evP_mulP t0evP_mulS t0evP_one t0evP_powP t0evP_scaleP t0lc1 t0lc2 t0lc3 t0lc4 \
    t0lcx1 t0lcx2 t0lcx3 t0lcx4 t0lk0 t0lk1 t0lk10 t0lk11 t0lk12 t0lk13 t0lk14 t0lk15 t0lk16 t0lk17 t0lk18 \
    t0lk19 t0lk2 t0lk3 t0lk4 t0lk5 t0lk6 t0lk7 t0lk8 t0lk9 t0mergeAux.eq_def t0mul_left_comm' \
    t0mul_mul_comm' t0mul_one' t0mul_zero' t0nat_add t0nat_mul t0neg_mul' t0nf_sound t0rel_eq t0rfAdd \
    t0rfMul t0rfNat t0rfNeg t0rfNum t0rfPow t0rfSub t0rfVar t0ring_eq t0stepc t0sub_balance t1Ex.add.injEq \
    t1Ex.mul.injEq t1Ex.neg.injEq t1Ex.num.injEq t1Ex.pow.injEq t1Ex.sub.injEq t1Ex.var.injEq"),
  (`HigherRankBarrington.Ordered,
    "c0OField.mk c0ORing.mk d0OField.casesOn d0OField.ctorIdx d0OField.mk._flat_ctor d0OField.mk.noConfusion \
    d0OField.noConfusion d0OField.noConfusionType d0OField.recOn d0OField.toInv d0OField.toORing \
    d0ORing.casesOn d0ORing.ctorIdx d0ORing.mk._flat_ctor d0ORing.mk.noConfusion d0ORing.noConfusion \
    d0ORing.noConfusionType d0ORing.recOn d0ORing.toCRing d0ORing.toLE d0ORing.toLT d0le_lcx1._auto_1 \
    d0le_lcx2._auto_1 d0le_shift._auto_1 d0le_shift1._auto_1 d0lit_ne._auto_1 d0lit_pos._auto_1 \
    d0lit_pos.match_1_1 d0lt_lcx1._auto_1 d0lt_lcx2._auto_1 d0lt_shift._auto_1 d0lt_shift1._auto_1 \
    d0nat_nonneg._f d0nat_nonneg.match_1_1 d0pow_ne._f d0pow_ne.match_1_1 i0OField i0ORing r0OField.rec \
    r0ORing.rec t0OField.mul_inv t0ORing.add_lt_add_left t0ORing.le_iff t0ORing.lt_irrefl t0ORing.lt_trans \
    t0ORing.lt_tri t0ORing.mul_pos t0ORing.zero_lt_one t0add_le_add t0add_le_add._proof_1_1 t0add_nonneg \
    t0add_nonneg._proof_1_1 t0add_pos t0add_pos' t0add_pos'._proof_1_1 t0add_pos._proof_1_1 t0eq_of_sq_eq \
    t0eq_of_sq_eq._proof_1_1 t0eq_of_sq_eq._proof_1_2 t0eq_zero_of_mul t0eq_zero_of_sq t0le_antisymm \
    t0le_lcx1 t0le_lcx2 t0le_of_eq t0le_of_lt t0le_of_mul_le t0le_of_mul_le._proof_1_1 t0le_of_sub \
    t0le_of_sub._proof_1_1 t0le_refl t0le_shift t0le_shift1 t0le_shift1._proof_1_1 t0le_trans t0lit_ne \
    t0lit_pos t0lt_lcx1 t0lt_lcx2 t0lt_of_le_of_lt t0lt_of_lt_of_le t0lt_of_mul_lt \
    t0lt_of_mul_lt._proof_1_1 t0lt_of_sq_lt t0lt_of_sq_lt._proof_1_1 t0lt_of_sub t0lt_of_sub._proof_1_1 \
    t0lt_or_le t0lt_shift t0lt_shift._proof_1_1 t0lt_shift._proof_1_2 t0lt_shift._proof_1_3 t0lt_shift1 \
    t0lt_shift1._proof_1_1 t0mul_cancel t0mul_cancel._proof_1_1 t0mul_cancel._proof_1_2 t0mul_le_mul_left \
    t0mul_le_mul_left._proof_1_1 t0mul_ne_zero t0mul_ne_zero._proof_1_1 t0mul_ne_zero._proof_1_2 \
    t0mul_ne_zero._proof_1_3 t0mul_ne_zero._proof_1_4 t0mul_ne_zero._proof_1_5 t0mul_nonneg t0nat_le \
    t0nat_le._proof_1_1 t0nat_lt t0nat_lt._proof_1_1 t0nat_nonneg t0nat_pos t0ne_of_gt t0ne_of_lt \
    t0nonneg_of_mul t0nonneg_of_mul._proof_1_1 t0nonneg_of_mul._proof_1_2 t0not_le_of_lt t0pos_of_mul \
    t0pos_of_mul._proof_1_1 t0pow_ne t0sq_nonneg t0sq_nonneg._proof_1_1 t0sq_nonneg._proof_1_2 t0sub_nonneg \
    t0sub_nonneg._proof_1_1 t0sub_pos t0sub_pos._proof_1_1 t0two_pos t0zero_le_one"),
  (`HigherRankBarrington.Scalars,
    "d0Rep d0_private.HigherRankBarrington.Scalars.0.HigherRankBarrington.ratInv.match_1.splitter \
    d0ratInv.match_1 d0rat_le_iff.match_1_1 d0rat_lt_iff.match_1_1 d1instORingInt d3instOFieldRat d3mkQ \
    d3ratAdd d3ratInv d3ratMul d3ratNat t0Rep.add._proof_1_1 t0Rep.lt_iff._proof_1_1 t0Rep.mul._proof_1_1 \
    t0Rep.neg._proof_1_1 t0Rep.self t0Rep.uniq._proof_1_1 \
    t0_private.HigherRankBarrington.Scalars.0.HigherRankBarrington.ratInv.match_1.eq_1 \
    t0_private.HigherRankBarrington.Scalars.0.HigherRankBarrington.ratInv.match_1.eq_2 \
    t0_private.HigherRankBarrington.Scalars.0.HigherRankBarrington.ratInv.match_1.eq_3 \
    t0instOFieldRat._proof_1 t0instOFieldRat._proof_10 t0instOFieldRat._proof_11 t0instOFieldRat._proof_2 \
    t0instOFieldRat._proof_3 t0instOFieldRat._proof_4 t0instOFieldRat._proof_5 t0instOFieldRat._proof_6 \
    t0instOFieldRat._proof_7 t0instOFieldRat._proof_8 t0instOFieldRat._proof_9 t0instORingInt._proof_1 \
    t0instORingInt._proof_2 t0mkQ_rep._proof_1_1 t0ratAdd._proof_1 t0ratInv_mul._proof_1_2 \
    t0ratInv_mul._proof_1_3 t0rat_lt_trans._proof_1_1 t1Rep.lt_iff t1Rep.neg t1Rep.pos t1den_pos \
    t1int_cancel t1rat_irrefl t1rat_lt_iff t1rat_lt_trans t3Rep.add t3Rep.mul t3Rep.uniq \
    t3instOFieldRat._proof_12 t3instOFieldRat._proof_13 t3instOFieldRat._proof_14 t3instOFieldRat._proof_15 \
    t3instOFieldRat._proof_16 t3instOFieldRat._proof_17 t3instOFieldRat._proof_18 t3instOFieldRat._proof_19 \
    t3instOFieldRat._proof_20 t3instOFieldRat._proof_21 t3instOFieldRat._proof_22 t3instOFieldRat._proof_23 \
    t3instOFieldRat._proof_24 t3instOFieldRat._proof_25 t3mkQ._proof_1 t3mkQ._proof_2 t3mkQ_rep \
    t3ratInv_mul t3ratNat_rep t3rat_den_dvd t3rat_eq_of_cross t3rat_le_iff t3rat_lt_tri"),
  (`HigherRankBarrington.IntPoly,
    "d0bform d0bform._f d0bform._sunfold d0bform._unsafe_rec d0dpow d0dpow._f d0dpow._sunfold \
    d0dpow._unsafe_rec d0dpow.match_1 d0hev d0hev._f d0hev._sunfold d0hev._unsafe_rec d0hev.match_1 \
    d0hev_bform.match_1_1 d0hev_dpow.match_1_1 d0hev_padd.match_1_1 d0hev_padd.match_1_3 \
    d0hev_padd.match_1_5 d0hev_pos.match_1_3 d0hev_psmul._f d0hev_psmul.match_1_1 d0hev_snoc._f \
    d0hev_snoc.match_1_1 d0hiMul d0ic d0ic.match_1 d0icEx d0ic_add.match_1_1 d0ic_mul.match_1_1 \
    d0ic_neg.match_1_1 d0ic_pos.match_1_1 d0incOn d0lastOf d0lastOf._f d0lastOf._sunfold \
    d0lastOf._unsafe_rec d0length_bform._f d0length_bform.match_1_1 d0length_dpow._f \
    d0length_dpow.match_1_1 d0length_padd._f d0length_padd.match_1_1 d0length_padd.match_1_3 \
    d0length_psmul._f d0length_psmul.match_1_1 d0length_snoc._f d0length_snoc.match_1_1 d0loMul d0mulLin \
    d0npow_nonneg._f d0npow_nonneg.match_1_1 d0npow_pos._f d0npow_pos.match_1_1 d0padd d0padd._f \
    d0padd._sunfold d0padd._unsafe_rec d0padd.match_1 d0pdd d0pdd._f d0pdd._sunfold d0pdd._unsafe_rec \
    d0pddBox d0pddBox._f d0pddBox._sunfold d0pddBox._unsafe_rec d0pddBox_sound.match_1_1 d0pevEx d0pevEx._f \
    d0pevEx._sunfold d0pevEx._unsafe_rec d0pevEx.match_1 d0pevEx_ev._f d0pevEx_ev.match_1_1 d0peval \
    d0peval._f d0peval._sunfold d0peval._unsafe_rec d0peval.match_1 d0pevalBox d0pevalBox._f \
    d0pevalBox._sunfold d0pevalBox._unsafe_rec d0pevalBox_sound.match_1_1 d0peval_padd.match_1_1 \
    d0peval_pflip._f d0peval_pflip.match_1_1 d0peval_pmul.match_1_1 d0peval_psmul._f \
    d0peval_psmul.match_1_1 d0peval_sub._f d0peval_sub.match_1_1 d0pflip d0pflip._f d0pflip._sunfold \
    d0pflip._unsafe_rec d0pmul d0pmul._f d0pmul._sunfold d0pmul._unsafe_rec d0pmul.match_1 \
    d0posChain_sound.match_1_3 d0posOn_sound.match_1_3 d0posOn_sound.match_1_5 d0psmul d0psmul._f \
    d0psmul._sunfold d0psmul._unsafe_rec d0psmul.match_1 d1allPos d1allPos._f d1allPos._sparseCasesOn_1 \
    d1allPos._sparseCasesOn_2 d1allPos._sunfold d1allPos._unsafe_rec d1allPos.match_1 \
    d1allPos_cons.match_1_1 d1allPos_cons.match_1_3 d1hev_bform._f d1hev_dpow._f d1hev_nonneg._f \
    d1hev_nonneg.match_1_1 d1hev_padd._f d1hev_pos._f d1hev_pos.match_1_1 d1pddBox_sound._f \
    d1pevalBox_sound._f d1peval_padd._f d1peval_pmul._f d1posChain d1posChain._f d1posChain._sunfold \
    d1posChain._unsafe_rec d1posChain_sound._f d1posChain_sound.match_1_1 d1posOn t0hev_bform._proof_1_3 \
    t0hev_bform._proof_1_4 t0hev_dpow._proof_1_3 t0hev_dpow._proof_1_4 t0hev_mulLin._proof_1_1 \
    t0hev_padd._proof_1_7 t0hev_pos._proof_1_3 t0hev_psmul t0hev_psmul._proof_1_3 t0hev_snoc \
    t0hev_snoc._proof_1_3 t0hev_snoc._proof_1_4 t0hiMul_ge._proof_1_1 t0hiMul_ge._proof_1_2 \
    t0ic_add._proof_1_3 t0ic_add._proof_1_4 t0ic_lt._proof_1_1 t0ic_mul t0ic_mul._proof_1_3 \
    t0ic_mul._proof_1_4 t0ic_mul._proof_1_5 t0ic_neg t0ic_neg._proof_1_3 t0ic_neg._proof_1_4 \
    t0ic_subNatNat._proof_1_1 t0ic_subNatNat._proof_1_2 t0incOn_sound._proof_1_1 t0length_bform \
    t0length_dpow t0length_mulLin t0length_padd t0length_psmul t0length_snoc t0loMul_le._proof_1_1 \
    t0loMul_le._proof_1_2 t0npow_nonneg t0npow_pos t0pddBox_sound._proof_1_3 t0pevEx_ev \
    t0pevalBox_sound._proof_1_3 t0pevalBox_sound._proof_1_4 t0peval_neg_of t0peval_neg_of._proof_1_1 \
    t0peval_padd._proof_1_3 t0peval_pflip t0peval_pflip._proof_1_3 t0peval_pmul._proof_1_3 t0peval_psmul \
    t0peval_psmul._proof_1_3 t0peval_sub t0peval_sub._proof_1_3 t0peval_sub._proof_1_4 \
    t0posOn_sound._proof_1_1 t0posOn_sound._proof_1_2 t0posOn_sound._proof_1_3 t0rfIc t0rfPeval \
    t1allPos_cons t1hev_bform t1hev_dpow t1hev_mulLin t1hev_nonneg t1hev_padd t1hev_pos t1hiMul_ge t1ic_add \
    t1ic_le t1ic_lt t1ic_pos t1ic_subNatNat t1incOn_sound t1loMul_le t1pddBox_sound t1pevalBox_sound \
    t1peval_padd t1peval_pmul t1posChain_sound t1posOn_sound"),
  (`HigherRankBarrington.Mat3,
    "c0M3.mk c0Ops.mk d0M3._sizeOf_1 d0M3._sizeOf_inst d0M3.a11 d0M3.a12 d0M3.a13 d0M3.a21 d0M3.a22 d0M3.a23 \
    d0M3.a31 d0M3.a32 d0M3.a33 d0M3.add d0M3.c1 d0M3.c2 d0M3.c3 d0M3.casesOn d0M3.cols d0M3.ctorIdx \
    d0M3.det d0M3.ev d0M3.mk._flat_ctor d0M3.mk.noConfusion d0M3.mul d0M3.noConfusion d0M3.noConfusionType \
    d0M3.normSq d0M3.recOn d0M3.second d0M3.sub d0M3.tr d0M3.trace d0Ops.casesOn d0Ops.ctorIdx \
    d0Ops.mk._flat_ctor d0Ops.mk.noConfusion d0Ops.noConfusion d0Ops.noConfusionType d0Ops.num d0Ops.recOn \
    d0Ops.toAdd d0Ops.toMul d0Ops.toNeg d0Ops.toSub d0cross d0opsEx d0opsOfCRing d0rotXY d0rotZ i0M3 i0Ops \
    r0M3.rec r0Ops.rec t0M3.ev_add t0M3.ev_mul t0M3.ev_sub t0M3.ev_tr t0M3.mk.inj t0M3.mk.sizeOf_spec \
    t1M3.mk.injEq"),
  (`HigherRankBarrington.Nilpotent3,
    "d0M3.smul d0M3.zero t0M3.cayley_hamilton t0M3.cayley_hamilton._proof_1_1 \
    t0M3.cayley_hamilton._proof_1_2 t0M3.cayley_hamilton._proof_1_3 t0M3.cayley_hamilton._proof_1_4 \
    t0M3.cayley_hamilton._proof_1_5 t0M3.cayley_hamilton._proof_1_6 t0M3.cayley_hamilton._proof_1_7 \
    t0M3.cayley_hamilton._proof_1_8 t0M3.cayley_hamilton._proof_1_9 t0M3.cube_zero_iff \
    t0M3.cube_zero_iff._proof_1_1 t0M3.cube_zero_iff._proof_1_2 t0M3.cube_zero_iff._proof_1_3 \
    t0M3.cube_zero_iff._proof_1_4 t0M3.cube_zero_iff._proof_1_5 t0M3.cube_zero_iff._proof_1_6 \
    t0M3.cube_zero_iff._proof_1_7 t0M3.cube_zero_iff._proof_1_8 t0M3.det_mul t0M3.det_mul._proof_1_1 \
    t0M3.ext' t0M3.trace_cube t0M3.trace_cube._proof_1_1 t0eq_zero_or t0mul_eq_zero"),
  (`HigherRankBarrington.Complex,
    "c0Cx.mk d0Cx._sizeOf_1 d0Cx._sizeOf_inst d0Cx.casesOn d0Cx.conj d0Cx.ctorIdx d0Cx.ic_eq.match_1_1 \
    d0Cx.im d0Cx.mk._flat_ctor d0Cx.mk.noConfusion d0Cx.noConfusion d0Cx.noConfusionType d0Cx.normSq \
    d0Cx.ofK d0Cx.re d0Cx.recOn d0fromRoots d0fromRoots._f d0fromRoots._sunfold d0fromRoots._unsafe_rec \
    d0fromRoots.match_1 d0head_fromRoots._f d0head_fromRoots.match_1_1 d0instCRingCx \
    d0kronecker_obstruction.match_1_1 d0mem_map_ic._f d0mem_map_ic.match_1_1 d0mem_map_ic.match_1_3 \
    d0mem_padC._f d0mem_padC.match_1_1 d0mulRoot d0mulRoot._f d0mulRoot._sunfold d0mulRoot._unsafe_rec \
    d0mulRoot.match_1 d0mulRoot_pad._f d0mulRoot_pad.match_1_1 d0mulRoot_zero._f d0mulRoot_zero.match_1_1 \
    d0padZeros d0padZeros._f d0padZeros._sunfold d0padZeros._unsafe_rec d0padZeros.match_1 d0prodNeg \
    d0prodNeg._f d0prodNeg._sunfold d0prodNeg._unsafe_rec d0prodNeg_small._f d0prodNeg_small.match_1_1 \
    d0split_zero_roots._f d0split_zero_roots.match_1_1 d0split_zero_roots.match_1_3 i0Cx r0Cx.rec \
    t0Cx.eq_zero_or t0Cx.ext' t0Cx.ic_eq t0Cx.ic_eq._proof_1_3 t0Cx.mk.inj t0Cx.mk.sizeOf_spec \
    t0Cx.normSq_mul t0Cx.normSq_mul._proof_1_1 t0Cx.normSq_neg t0Cx.normSq_neg._proof_1_1 \
    t0Cx.normSq_nonneg t0head_fromRoots t0head_fromRoots._proof_1_3 t0instCRingCx._proof_1 \
    t0instCRingCx._proof_10 t0instCRingCx._proof_11 t0instCRingCx._proof_12 t0instCRingCx._proof_13 \
    t0instCRingCx._proof_14 t0instCRingCx._proof_15 t0instCRingCx._proof_16 t0instCRingCx._proof_17 \
    t0instCRingCx._proof_18 t0instCRingCx._proof_19 t0instCRingCx._proof_2 t0instCRingCx._proof_20 \
    t0instCRingCx._proof_21 t0instCRingCx._proof_3 t0instCRingCx._proof_4 t0instCRingCx._proof_5 \
    t0instCRingCx._proof_6 t0instCRingCx._proof_7 t0instCRingCx._proof_8 t0instCRingCx._proof_9 \
    t0kronecker_obstruction._proof_1_1 t0mem_map_ic t0mem_padC t0mulRoot_pad t0mulRoot_pad._proof_1_3 \
    t0mulRoot_zero t0mulRoot_zero._proof_1_3 t0prodNeg_small t0prodNeg_small._proof_1_3 \
    t0prodNeg_small._proof_1_4 t0prodNeg_small._proof_1_5 t0split_zero_roots t1Cx.mk.injEq t1int_sq_ge_one \
    t1kronecker_obstruction"),
  (`HigherRankBarrington.Extension,
    "c0QE.mk d0QE._sizeOf_1 d0QE._sizeOf_inst d0QE.beq d0QE.c0 d0QE.c1 d0QE.c2 d0QE.c3 d0QE.casesOn \
    d0QE.ctorIdx d0QE.mk._flat_ctor d0QE.mk.noConfusion d0QE.mul d0QE.noConfusion d0QE.noConfusionType \
    d0QE.recOn d0detL.match_1 d0detL.match_3 d0diagL d0kronL d0maddL d0msmulL d0msubL d0rowComb.match_1 \
    d1HasRank d1QE.instCRingQE d1QE.instDecEqQE d1detL d1detL._f d1detL._sunfold d1detL._unsafe_rec d1mmulL \
    d1rowComb d1rowComb._f d1rowComb._sparseCasesOn_3 d1rowComb._sunfold d1rowComb._unsafe_rec \
    d1rowComb.match_3 d1subL d1traceL d1transL i0QE r0QE.rec t0QE.ext' t0QE.instCRingQE._proof_1 \
    t0QE.instCRingQE._proof_10 t0QE.instCRingQE._proof_11 t0QE.instCRingQE._proof_12 \
    t0QE.instCRingQE._proof_13 t0QE.instCRingQE._proof_14 t0QE.instCRingQE._proof_15 \
    t0QE.instCRingQE._proof_16 t0QE.instCRingQE._proof_17 t0QE.instCRingQE._proof_18 \
    t0QE.instCRingQE._proof_19 t0QE.instCRingQE._proof_2 t0QE.instCRingQE._proof_20 \
    t0QE.instCRingQE._proof_3 t0QE.instCRingQE._proof_4 t0QE.instCRingQE._proof_5 t0QE.instCRingQE._proof_6 \
    t0QE.instCRingQE._proof_7 t0QE.instCRingQE._proof_8 t0QE.instCRingQE._proof_9 t0QE.mk.inj \
    t0QE.mk.sizeOf_spec t1QE.beq_iff t1QE.instCRingQE._proof_21 t1QE.instCRingQE._proof_22 \
    t1QE.instCRingQE._proof_23 t1QE.instCRingQE._proof_24 t1QE.instCRingQE._proof_25 \
    t1QE.instCRingQE._proof_26 t1QE.instCRingQE._proof_27 t1QE.instCRingQE._proof_28 \
    t1QE.instCRingQE._proof_29 t1QE.instCRingQE._proof_30 t1QE.instCRingQE._proof_31 \
    t1QE.instDecEqQE._proof_1 t1QE.mk.injEq"),
  (`HigherRankBarrington.Depth,
    "d0Q12 d0Q8 d0htA d0htB d0htP d0htQ d0rtA d0rtA' d0rtP d0rtP' d0rtQ d0rtQ' d0rtS d0rtW d0swA d0swA' \
    d0swW d1gateL d1htS d1rtB d1rtB' d1swCore t0rank_two_first_power._proof_1_2 \
    t0rank_two_first_power._proof_1_4 t0rank_two_square._proof_1_2 t0rank_two_square._proof_1_4 \
    t0rational_swap_rank._proof_1_2 t0rational_swap_rank._proof_1_4 t0rational_swap_rank._proof_1_5 \
    t1half_turn_closed t1half_turn_closed._proof_1_1 t1half_turn_index_four \
    t1half_turn_index_four._proof_1_1 t1rank_two_first_power t1rank_two_first_power._proof_1_1 \
    t1rank_two_first_power._proof_1_3 t1rank_two_first_power._proof_1_5 t1rank_two_gate_closed \
    t1rank_two_gate_closed._proof_1_1 t1rank_two_gate_linked t1rank_two_gate_linked._proof_1_1 \
    t1rank_two_gate_operator t1rank_two_gate_operator._proof_1_1 t1rank_two_square \
    t1rank_two_square._proof_1_1 t1rank_two_square._proof_1_3 t1rank_two_square._proof_1_5 \
    t1rational_swap_closed t1rational_swap_closed._proof_1_1 t1rational_swap_core \
    t1rational_swap_core._proof_1_1 t1rational_swap_linked t1rational_swap_linked._proof_1_1 \
    t1rational_swap_rank t1rational_swap_rank._proof_1_1 t1rational_swap_rank._proof_1_3 \
    t1rational_swap_rank._proof_1_6"),
  (`HigherRankBarrington.Su2Gate,
    "c0Su2Gate.mk d0Su2Gate.casesOn d0Su2Gate.mk._flat_ctor d0Su2Gate.recOn d0axY d0axZ d0closedU d0closedV \
    d0commQ d0dAx d0frameA d0frameG d0gateS d0gateU d0gateV d0qmul d0rotA d0rotB i0Su2Gate r0Su2Gate.rec \
    t0Su2Gate.axes t0Su2Gate.circle t0Su2Gate.closure t0Su2Gate.inv t0axis_unit t0axis_unit._proof_1_1 \
    t0commutator_axis t0commutator_axis._proof_1_1 t0commutator_axis._proof_1_2 \
    t0commutator_axis._proof_1_3 t0commutator_axis._proof_1_4 t0gateU_ev t0gateV_ev t0prod4"),
  (`HigherRankBarrington.Su2RawU,
    "t0gateU_a11 t0gateU_a11._proof_1_1 t0gateU_a12 t0gateU_a12._proof_1_1 t0gateU_a13 \
    t0gateU_a13._proof_1_1 t0gateU_a21 t0gateU_a21._proof_1_1 t0gateU_a22 t0gateU_a22._proof_1_1 \
    t0gateU_a23 t0gateU_a23._proof_1_1 t0gateU_a31 t0gateU_a31._proof_1_1 t0gateU_a32 \
    t0gateU_a32._proof_1_1 t0gateU_a33 t0gateU_a33._proof_1_1 t0gateU_closed"),
  (`HigherRankBarrington.Su2RawV,
    "t0gateV_a11 t0gateV_a11._proof_1_1 t0gateV_a12 t0gateV_a12._proof_1_1 t0gateV_a13 \
    t0gateV_a13._proof_1_1 t0gateV_a21 t0gateV_a21._proof_1_1 t0gateV_a22 t0gateV_a22._proof_1_1 \
    t0gateV_a23 t0gateV_a23._proof_1_1 t0gateV_a31 t0gateV_a31._proof_1_1 t0gateV_a32 \
    t0gateV_a32._proof_1_1 t0gateV_a33 t0gateV_a33._proof_1_1 t0gateV_closed"),
  (`HigherRankBarrington.Su2Det,
    "d0det3 t0det_cosine t0det_cosine._proof_1_1 t0det_gauge_split t0det_gauge_split._proof_1_1 t0det_same \
    t0det_same._proof_1_1 t0det_sine t0det_sine._proof_1_1 t0su2_det_law t0su2_det_law._proof_1_1"),
  (`HigherRankBarrington.Su2Trace,
    "t0su2_trace_law t0trace_0 t0trace_0._proof_1_1 t0trace_C t0trace_C._proof_1_1 t0trace_K \
    t0trace_K._proof_1_1 t0trace_L t0trace_L._proof_1_1 t0trace_S t0trace_S._proof_1_1 t0trace_gauge_split \
    t0trace_gauge_split._proof_1_1"),
  (`HigherRankBarrington.Su2Second,
    "d0min2 d0minC d0minS t0second_C t0second_C._proof_1_1 t0second_K t0second_K._proof_1_1 t0second_L \
    t0second_L._proof_1_1 t0second_S t0second_S._proof_1_1 t0second_cosine t0second_cosine._proof_1_1 \
    t0second_gauge_split t0second_gauge_split._proof_1_1 t0second_same t0second_same._proof_1_1 \
    t0second_sine t0second_sine._proof_1_1 t0su2_second_law t0su2_second_law._proof_1_1"),
  (`HigherRankBarrington.Su2Nil,
    "d0brA d0brB d0gaugeB d0n9 d0secondF d0traceF d0windowP t0branch_forces_n9 t0branch_forces_n9._proof_1_1 \
    t0c0_forms t0c0_forms._proof_1_1 t0c0_forms._proof_1_2 t0c0_forms._proof_1_3 t0c0_forms._proof_1_4 \
    t0c0_forms._proof_1_5 t0c0_forms._proof_1_6 t0c0_forms._proof_1_7 t0c0_forms._proof_1_8 t0closure_d \
    t0closure_d._proof_1_1 t0gate_nonzero t0gate_nonzero._proof_1_1 t0gate_nonzero._proof_1_2 \
    t0gate_nonzero._proof_1_3 t0gate_nonzero._proof_1_4 t0gate_nonzero._proof_1_5 t0gate_nonzero._proof_1_6 \
    t0one_ne_zero t0su2_nilpotent_c0._proof_1_1 t0su2_nilpotent_c0._proof_1_10 \
    t0su2_nilpotent_c0._proof_1_11 t0su2_nilpotent_c0._proof_1_12 t0su2_nilpotent_c0._proof_1_13 \
    t0su2_nilpotent_c0._proof_1_14 t0su2_nilpotent_c0._proof_1_15 t0su2_nilpotent_c0._proof_1_16 \
    t0su2_nilpotent_c0._proof_1_17 t0su2_nilpotent_c0._proof_1_18 t0su2_nilpotent_c0._proof_1_19 \
    t0su2_nilpotent_c0._proof_1_2 t0su2_nilpotent_c0._proof_1_20 t0su2_nilpotent_c0._proof_1_21 \
    t0su2_nilpotent_c0._proof_1_22 t0su2_nilpotent_c0._proof_1_23 t0su2_nilpotent_c0._proof_1_24 \
    t0su2_nilpotent_c0._proof_1_25 t0su2_nilpotent_c0._proof_1_26 t0su2_nilpotent_c0._proof_1_27 \
    t0su2_nilpotent_c0._proof_1_28 t0su2_nilpotent_c0._proof_1_29 t0su2_nilpotent_c0._proof_1_3 \
    t0su2_nilpotent_c0._proof_1_30 t0su2_nilpotent_c0._proof_1_31 t0su2_nilpotent_c0._proof_1_32 \
    t0su2_nilpotent_c0._proof_1_33 t0su2_nilpotent_c0._proof_1_34 t0su2_nilpotent_c0._proof_1_35 \
    t0su2_nilpotent_c0._proof_1_4 t0su2_nilpotent_c0._proof_1_5 t0su2_nilpotent_c0._proof_1_6 \
    t0su2_nilpotent_c0._proof_1_7 t0su2_nilpotent_c0._proof_1_8 t0su2_nilpotent_c0._proof_1_9 \
    t0su2_nilpotent_exists._proof_1_1 t0su2_nilpotent_exists._proof_1_10 t0su2_nilpotent_exists._proof_1_11 \
    t0su2_nilpotent_exists._proof_1_12 t0su2_nilpotent_exists._proof_1_2 t0su2_nilpotent_exists._proof_1_3 \
    t0su2_nilpotent_exists._proof_1_4 t0su2_nilpotent_exists._proof_1_5 t0su2_nilpotent_exists._proof_1_6 \
    t0su2_nilpotent_exists._proof_1_7 t0su2_nilpotent_exists._proof_1_8 t0su2_nilpotent_exists._proof_1_9 \
    t0su2_nilpotent_iff._proof_1_1 t0su2_nilpotent_iff._proof_1_10 t0su2_nilpotent_iff._proof_1_11 \
    t0su2_nilpotent_iff._proof_1_12 t0su2_nilpotent_iff._proof_1_13 t0su2_nilpotent_iff._proof_1_14 \
    t0su2_nilpotent_iff._proof_1_15 t0su2_nilpotent_iff._proof_1_16 t0su2_nilpotent_iff._proof_1_17 \
    t0su2_nilpotent_iff._proof_1_18 t0su2_nilpotent_iff._proof_1_19 t0su2_nilpotent_iff._proof_1_2 \
    t0su2_nilpotent_iff._proof_1_3 t0su2_nilpotent_iff._proof_1_4 t0su2_nilpotent_iff._proof_1_5 \
    t0su2_nilpotent_iff._proof_1_6 t0su2_nilpotent_iff._proof_1_7 t0su2_nilpotent_iff._proof_1_8 \
    t0su2_nilpotent_iff._proof_1_9 t0su2_second_form t0su2_trace_form t0unit_parallel \
    t0unit_parallel._proof_1_1 t0unit_parallel._proof_1_2 t0unit_parallel._proof_1_3 \
    t0unit_parallel._proof_1_4 t0unit_parallel._proof_1_5 t0unit_parallel._proof_1_6 \
    t0unit_parallel._proof_1_7 t1su2_nilpotent_c0 t1su2_nilpotent_exists t1su2_nilpotent_iff"),
  (`HigherRankBarrington.N9,
    "d0InBracket t0branch_signs._proof_1_1 t0branch_signs._proof_1_2 t0branch_signs._proof_1_3 \
    t0gate_window._proof_1_1 t0gate_window._proof_1_11 t0gate_window._proof_1_2 t0gate_window._proof_1_3 \
    t0gate_window._proof_1_4 t0gate_window._proof_1_5 t0gate_window._proof_1_6 t0gate_window._proof_1_8 \
    t0gate_window._proof_1_9 t0n9_root_unique._proof_1_1 t0n9_root_unique._proof_1_2 \
    t0n9_root_unique._proof_1_3 t0n9_root_unique._proof_1_4 t0n9_root_unique._proof_1_5 \
    t0n9_root_unique._proof_1_6 t0n9_roots_bracketed._proof_1_1 t0n9_roots_bracketed._proof_1_2 \
    t0n9_roots_bracketed._proof_1_3 t0n9_sign_changes._proof_1 t0neg_bracket t0neg_bracket._proof_1_1 \
    t0neg_bracket._proof_1_2 t0neg_of_mul t0neg_of_mul._proof_1_1 t0neg_of_mul._proof_1_2 t1branch_signs \
    t1branch_signs._proof_1_10 t1branch_signs._proof_1_11 t1branch_signs._proof_1_4 \
    t1branch_signs._proof_1_5 t1branch_signs._proof_1_6 t1branch_signs._proof_1_7 t1branch_signs._proof_1_8 \
    t1branch_signs._proof_1_9 t1gate_window t1gate_window._proof_1_10 t1gate_window._proof_1_7 \
    t1n9_root_unique t1n9_roots_bracketed t1n9_roots_bracketed._proof_1_4 t1n9_roots_bracketed._proof_1_5 \
    t1n9_roots_bracketed._proof_1_6 t1n9_roots_bracketed._proof_1_7 t1n9_roots_bracketed._proof_1_8 \
    t1outside_nonzero t1pos_on_bracket t1su2_nilpotent_locus t1unique_of_inc t3n9_sign_changes \
    t3n9_sign_changes._proof_1_1"),
  (`HigherRankBarrington.Elimination,
    "d0InWindow d0bezoutA d0bezoutB d0curve12 d0curve12_bracket.match_1_1 d0curve12_bracket.match_1_3 \
    d0curve13 d0curve13_nonzero.match_1_1 d0gapDen d0gapNum d0quartic d0quintic d0swapClosure \
    t0curve12_sign_change._proof_1 t0quintic_bezout t0quintic_bezout._proof_1_1 t0quintic_closure \
    t0quintic_closure._proof_1_1 t0quintic_coprime._proof_1_1 t0quintic_coprime._proof_1_2 \
    t0quintic_coprime._proof_1_3 t0swap_curve_closure t0swap_curve_closure._proof_1_1 \
    t0swap_curve_closure._proof_1_2 t0swap_curve_gap t0swap_curve_gap._proof_1_1 t0swap_curve_third \
    t0swap_curve_third._proof_1_1 t1curve12_bracket t1curve12_bracket._proof_1_3 \
    t1curve12_bracket._proof_1_5 t1curve13_nonzero t1curve13_nonzero._proof_1_3 t1gap_signs \
    t1gap_signs._proof_1_1 t1gap_signs._proof_1_2 t1quintic_coprime t1swap_curve_excluded \
    t3curve12_sign_change t3curve12_sign_change._proof_1_1"),
  (`HigherRankBarrington.NRing,
    "c0NRing.mk d0NRing.casesOn d0NRing.conj d0NRing.ctorIdx d0NRing.gateOp d0NRing.mk._flat_ctor \
    d0NRing.mk.noConfusion d0NRing.noConfusion d0NRing.noConfusionType d0NRing.one d0NRing.recOn \
    d0NRing.toAdd d0NRing.toMul d0NRing.toNeg d0NRing.toSub d0NRing.zero i0NRing r0NRing.rec \
    t0NRing.add_add_comm t0NRing.add_assoc t0NRing.add_comm t0NRing.add_mul t0NRing.add_neg \
    t0NRing.add_right_cancel t0NRing.add_zero t0NRing.gate_factorisation t0NRing.mul_add t0NRing.mul_assoc \
    t0NRing.mul_neg t0NRing.mul_one t0NRing.mul_sub t0NRing.mul_zero t0NRing.neg_add t0NRing.neg_add_rev \
    t0NRing.neg_mul t0NRing.neg_neg t0NRing.one_mul t0NRing.sub_eq t0NRing.sub_mul t0NRing.transport_first \
    t0NRing.transport_second t0NRing.zero_add t0NRing.zero_mul"),
  (`HigherRankBarrington.Norm,
    "d0hMat d0short_arc_bound.match_1_7 d0tiltM t0closure_margin t0closure_margin._proof_1_1 \
    t0displacement_law t0displacement_law._proof_1_1 t0endpoint_value t0endpoint_value._proof_1_1 \
    t0hMat_normSq t0hMat_normSq._proof_1_1 t0short_arc_bound._proof_1_1 t0short_arc_bound._proof_1_10 \
    t0short_arc_bound._proof_1_3 t0short_arc_bound._proof_1_4 t0short_arc_bound._proof_1_5 \
    t0short_arc_bound._proof_1_6 t0short_arc_bound._proof_1_7 t0wide_arc_bound t0wide_arc_bound._proof_1_1 \
    t0wide_arc_bound._proof_1_2 t1short_arc_bound t1short_arc_bound._proof_1_2 t1short_arc_bound._proof_1_9"),
  (`HigherRankBarrington.PointwiseSU3,
    "d0M3.neg d0M3.one d0adjointU d0adjointV d0instNRingM3 d0transported t0M3.add_mul'' \
    t0M3.add_mul''._proof_1_1 t0M3.mul_add' t0M3.mul_add'._proof_1_1 t0M3.mul_assoc' \
    t0M3.mul_assoc'._proof_1_1 t0M3.mul_assoc'._proof_1_2 t0M3.mul_assoc'._proof_1_3 \
    t0M3.mul_assoc'._proof_1_4 t0M3.mul_assoc'._proof_1_5 t0M3.mul_assoc'._proof_1_6 \
    t0M3.mul_assoc'._proof_1_7 t0M3.mul_assoc'._proof_1_8 t0M3.mul_assoc'._proof_1_9 t0M3.mul_one'' \
    t0M3.mul_one''._proof_1_1 t0M3.mul_one''._proof_1_2 t0M3.mul_one''._proof_1_3 t0M3.normSq_conj \
    t0M3.normSq_mul_right t0M3.normSq_sub_comm t0M3.normSq_sub_comm._proof_1_1 t0M3.normSq_tr \
    t0M3.normSq_tr._proof_1_1 t0M3.one_mul' t0M3.one_mul'._proof_1_1 t0M3.one_mul'._proof_1_2 \
    t0M3.one_mul'._proof_1_3 t0M3.tr_mul t0M3.tr_mul._proof_1_1 t0displace_A t0displace_A._proof_1_1 \
    t0displace_B t0displace_B._proof_1_1 t0instNRingM3._proof_1 t0instNRingM3._proof_2 \
    t0instNRingM3._proof_3 t0instNRingM3._proof_4 t0instNRingM3._proof_5 t0rotA_orth t0rotA_orth._proof_1_1 \
    t0rotA_orth._proof_1_2 t0rotA_orth._proof_1_3 t0rotA_orth._proof_1_4 t0rotA_orth._proof_1_5 \
    t0rotA_orth._proof_1_6 t0rotA_orth._proof_1_7 t0rotA_orth._proof_1_8 t0rotA_orth._proof_1_9 t0rotB_orth \
    t0rotB_orth._proof_1_1 t0rotB_orth._proof_1_2 t0rotB_orth._proof_1_3 t0rotB_orth._proof_1_4 \
    t0rotB_orth._proof_1_5 t0rotB_orth._proof_1_6 t0rotB_orth._proof_1_7 t0rotB_orth._proof_1_8 \
    t0rotB_orth._proof_1_9 t0row_isometry t0row_isometry._proof_1_1 t0su3_pointwise_failure \
    t0su3_pointwise_failure._proof_1_1 t0su3_pointwise_failure._proof_1_2 \
    t0su3_pointwise_failure._proof_1_3 t0su3_pointwise_failure._proof_1_4 t0transported_norms"),
  (`HigherRankBarrington.MinorTables,
    "d0M3.at d0all_mem.match_1_1 d0all_mem.match_1_3 d0blockEntry d0cycD d0cycM d0cycTrace d0delta d0det2 \
    d0det3' d0det4 d0det5 d0minorTab1 d0minorTab2 d0minorTab3 d0minorTab4 d0minorTab5 d0offPair \
    d0offPair.match_1 d0outPair d0outPair.match_1 d0sel3 d0sel3.match_1 d0sel3_scale.match_1_1 d0swapD \
    d0swapD' d0swapM d1all_mem._f d1tabCheck d1tabl t0blockEntry_scale t0blockEntry_scale._proof_1_1 \
    t0cycD_square t0cycD_square._proof_1_1 t0cycD_square._proof_1_10 t0cycD_square._proof_1_11 \
    t0cycD_square._proof_1_12 t0cycD_square._proof_1_13 t0cycD_square._proof_1_14 t0cycD_square._proof_1_15 \
    t0cycD_square._proof_1_16 t0cycD_square._proof_1_17 t0cycD_square._proof_1_18 t0cycD_square._proof_1_2 \
    t0cycD_square._proof_1_3 t0cycD_square._proof_1_4 t0cycD_square._proof_1_5 t0cycD_square._proof_1_6 \
    t0cycD_square._proof_1_7 t0cycD_square._proof_1_8 t0cycD_square._proof_1_9 t0det2_scale \
    t0det2_scale._proof_1_1 t0det3_scale t0det3_scale._proof_1_1 t0det4_scale t0det4_scale._proof_1_1 \
    t0det5_congr t0det5_scale t0det5_scale._proof_1_1 t0sel3_scale t0swapD_square t0swapD_square._proof_1_1 \
    t0swapD_square._proof_1_10 t0swapD_square._proof_1_11 t0swapD_square._proof_1_12 \
    t0swapD_square._proof_1_13 t0swapD_square._proof_1_14 t0swapD_square._proof_1_15 \
    t0swapD_square._proof_1_16 t0swapD_square._proof_1_17 t0swapD_square._proof_1_18 \
    t0swapD_square._proof_1_2 t0swapD_square._proof_1_3 t0swapD_square._proof_1_4 t0swapD_square._proof_1_5 \
    t0swapD_square._proof_1_6 t0swapD_square._proof_1_7 t0swapD_square._proof_1_8 t0swapD_square._proof_1_9 \
    t1all_mem t1det5_table"),
  (`HigherRankBarrington.MinorSwapOne,
    "t1transposition_minor_one t1transposition_minor_one._proof_1_1 t1transposition_minor_one._proof_1_2"),
  (`HigherRankBarrington.MinorSwapTwo,
    "t1transposition_minor_two t1transposition_minor_two._proof_1_1 t1transposition_minor_two._proof_1_2"),
  (`HigherRankBarrington.MinorSwapThree,
    "t0transposition_minor_scale t1transposition_minor_three t1transposition_minor_three._proof_1_1 \
    t1transposition_minor_three._proof_1_2"),
  (`HigherRankBarrington.MinorCycle,
    "t1three_cycle_minor_one t1three_cycle_minor_one._proof_1_1 t1three_cycle_minor_one._proof_1_2 \
    t1three_cycle_minor_two t1three_cycle_minor_two._proof_1_1 t1three_cycle_minor_two._proof_1_2"),
  (`HigherRankBarrington.Exclusion,
    "d0Cx.lit_ne._auto_1 d0Cx.pow_ne._f d0Cx.pow_ne.match_1_1 t0Cx.cancel t0Cx.lit_ne t0Cx.mul_eq_zero \
    t0Cx.mul_eq_zero._proof_1_1 t0Cx.mul_ne_zero t0Cx.pow_ne t0Cx.pow_ne._proof_1_3 t0cycTrace_value \
    t0cycTrace_value._proof_1_1 t0cycle_cubic t0cycle_cubic._proof_1_1 t0cycle_one_split \
    t0cycle_one_split._proof_1_1 t0cycle_one_sum t0cycle_one_sum._proof_1_1 t0cycle_rearranged \
    t0cycle_rearranged._proof_1_1 t0cycle_two_split t0cycle_two_split._proof_1_1 t0cycle_two_sum \
    t0cycle_two_sum._proof_1_1 t0eq_of_sub t0eq_of_sub._proof_1_1 t0inverse_unique \
    t0inverse_unique._proof_1_1 t0swap_elim_one t0swap_elim_one._proof_1_1 t0swap_elim_three \
    t0swap_elim_three._proof_1_1 t0swap_elim_two t0swap_elim_two._proof_1_1 t0swap_mixing \
    t0swap_mixing._proof_1_1 t0swap_ratio_one t0swap_ratio_one._proof_1_1 t0swap_ratio_two \
    t0swap_ratio_two._proof_1_1 t0three_cycle_excluded._proof_1_1 t0three_cycle_excluded._proof_1_2 \
    t0transposition_excluded._proof_1_1 t0transposition_excluded._proof_1_2 \
    t0transposition_excluded._proof_1_3 t0transposition_excluded._proof_1_4 t0unit_ne t0unit_ne._proof_1_1 \
    t0unit_sum_rigid t0unit_sum_rigid._proof_1_1 t0unit_sum_rigid._proof_1_2 t1swap_forced \
    t1three_cycle_excluded t1transposition_excluded"),
  (`HigherRankBarrington.FiniteGate,
    "d0SchurStable d0spin1Nilpotent d0spin2Contracting t0a5_dichotomy t0a5_dichotomy._proof_1_1 \
    t0a5_dichotomy._proof_1_2 t0a5_dichotomy._proof_1_3 t0a5_dichotomy._proof_1_4 t0a5_dichotomy._proof_1_5 \
    t0doublet_first t0doublet_first._proof_1_1 t0doublet_first._proof_1_2 t0doublet_second \
    t0doublet_second._proof_1_1 t0doublet_second._proof_1_2 t0doublet_second._proof_1_3 \
    t0doublet_second._proof_1_4 t0schur_small t0schur_small._proof_1_1 t0spin2_root_modulus \
    t0spin2_root_modulus._proof_1_1 t0spin2_root_modulus._proof_1_2 t0spin2_root_modulus._proof_1_3 \
    t0spin2_root_modulus._proof_1_4 t0spin2_root_modulus._proof_1_5 t0spin2_root_modulus._proof_1_6"),
  (`HigherRankBarrington.Swap,
    "c0M2.mk d0M2._sizeOf_1 d0M2._sizeOf_inst d0M2.a11 d0M2.a12 d0M2.a21 d0M2.a22 d0M2.add d0M2.casesOn \
    d0M2.ctorIdx d0M2.mk._flat_ctor d0M2.mk.noConfusion d0M2.mul d0M2.noConfusion d0M2.noConfusionType \
    d0M2.recOn d0M2.scalar d0diagUV d0offDiag d0planeComb d0planeH d0planeJ d0repeatedQ d0repeatedTrace \
    d0repeated_quartic_pos.match_1_1 d0sixty d0sixtyQ d0sixtyTrace i0M2 r0M2.rec t0M2.ext' t0M2.mk.inj \
    t0M2.mk.sizeOf_spec t0commutant_scalar t0commutant_scalar._proof_1_1 t0commutant_scalar._proof_1_2 \
    t0commutant_scalar._proof_1_3 t0commutant_scalar._proof_1_4 t0commutant_scalar._proof_1_5 \
    t0commutant_scalar._proof_1_6 t0commutant_scalar._proof_1_7 t0commutant_scalar._proof_1_8 \
    t0commutant_scalar._proof_1_9 t0commuting_proportional t0commuting_proportional._proof_1_1 \
    t0commuting_proportional._proof_1_2 t0commuting_proportional._proof_1_3 \
    t0commuting_proportional._proof_1_4 t0commuting_proportional._proof_1_5 \
    t0commuting_proportional._proof_1_6 t0commuting_proportional._proof_1_7 \
    t0commuting_proportional._proof_1_8 t0commuting_proportional._proof_1_9 t0plane_invertible \
    t0plane_invertible._proof_1_1 t0plane_invertible._proof_1_2 t0plane_relations \
    t0plane_relations._proof_1_1 t0plane_relations._proof_1_10 t0plane_relations._proof_1_11 \
    t0plane_relations._proof_1_12 t0plane_relations._proof_1_2 t0plane_relations._proof_1_3 \
    t0plane_relations._proof_1_4 t0plane_relations._proof_1_5 t0plane_relations._proof_1_6 \
    t0plane_relations._proof_1_7 t0plane_relations._proof_1_8 t0plane_relations._proof_1_9 t0plane_square \
    t0plane_square._proof_1_1 t0plane_square._proof_1_2 t0plane_square._proof_1_3 t0plane_square._proof_1_4 \
    t0plane_square._proof_1_5 t0plane_square._proof_1_6 t0plane_square._proof_1_7 t0plane_square._proof_1_8 \
    t0repeated_excluded._proof_1_1 t0repeated_excluded._proof_1_2 t0repeated_excluded._proof_1_3 \
    t0repeated_excluded._proof_1_4 t0repeated_excluded._proof_1_5 t0repeated_identity \
    t0repeated_identity._proof_1_1 t0repeated_quartic_pos._proof_1_4 t0repeated_quartic_pos._proof_1_5 \
    t0repeated_quartic_pos._proof_1_6 t0sixty_closure t0sixty_closure._proof_1_1 t0sixty_cosine \
    t0sixty_cosine._proof_1_1 t1M2.mk.injEq t1repeated_excluded t1repeated_quartic_pos \
    t1repeated_quartic_pos._proof_1_3")]

/-- Every instance the library registers, in registration order: name, priority, and the order in which its
instance arguments are synthesized. -/
def instanceTable : List (Name × List (Name × Nat × List Nat)) := [
  (`HigherRankBarrington.Ring, [
    (`HigherRankBarrington.CSemi.toAdd, 1000, [1]),
    (`HigherRankBarrington.CSemi.toMul, 1000, [1]),
    (`HigherRankBarrington.CRing.toCSemi, 1000, [1]),
    (`HigherRankBarrington.CRing.toNeg, 1000, [1]),
    (`HigherRankBarrington.CRing.toSub, 1000, [1]),
    (`HigherRankBarrington.instOfNatCSemi, 100, [1]),
    (`HigherRankBarrington.instPowCSemi, 100, [1]),
    (`HigherRankBarrington.Ex._sizeOf_inst, 1000, []),
    (`HigherRankBarrington.instAddEx, 1000, []),
    (`HigherRankBarrington.instMulEx, 1000, []),
    (`HigherRankBarrington.instSubEx, 1000, []),
    (`HigherRankBarrington.instNegEx, 1000, []),
    (`HigherRankBarrington.instOfNatEx, 1000, []),
    (`HigherRankBarrington.lk0, 10000, [1]),
    (`HigherRankBarrington.lk1, 10000, [1]),
    (`HigherRankBarrington.lk2, 10000, [1]),
    (`HigherRankBarrington.lk3, 10000, [1]),
    (`HigherRankBarrington.lk4, 10000, [1]),
    (`HigherRankBarrington.lk5, 10000, [1]),
    (`HigherRankBarrington.lk6, 10000, [1]),
    (`HigherRankBarrington.lk7, 10000, [1]),
    (`HigherRankBarrington.lk8, 10000, [1]),
    (`HigherRankBarrington.lk9, 10000, [1]),
    (`HigherRankBarrington.lk10, 10000, [1]),
    (`HigherRankBarrington.lk11, 10000, [1]),
    (`HigherRankBarrington.lk12, 10000, [1]),
    (`HigherRankBarrington.lk13, 10000, [1]),
    (`HigherRankBarrington.lk14, 10000, [1]),
    (`HigherRankBarrington.lk15, 10000, [1]),
    (`HigherRankBarrington.lk16, 10000, [1]),
    (`HigherRankBarrington.lk17, 10000, [1]),
    (`HigherRankBarrington.lk18, 10000, [1]),
    (`HigherRankBarrington.lk19, 10000, [1]),
    (`HigherRankBarrington.rfAdd, 1000, [1, 7, 8]),
    (`HigherRankBarrington.rfMul, 1000, [1, 7, 8]),
    (`HigherRankBarrington.rfSub, 1000, [1, 7, 8]),
    (`HigherRankBarrington.rfNeg, 1000, [1, 5]),
    (`HigherRankBarrington.rfPow, 1000, [1, 6]),
    (`HigherRankBarrington.rfNum, 1000, [1]),
    (`HigherRankBarrington.rfNat, 1000, [1]),
    (`HigherRankBarrington.rfVar, 10000, [1, 5]),
    (`HigherRankBarrington.instPowEx, 1000, [])]),
  (`HigherRankBarrington.Ordered, [
    (`HigherRankBarrington.ORing.toCRing, 1000, [1]),
    (`HigherRankBarrington.ORing.toLE, 1000, [1]),
    (`HigherRankBarrington.ORing.toLT, 1000, [1]),
    (`HigherRankBarrington.OField.toORing, 1000, [1]),
    (`HigherRankBarrington.OField.toInv, 1000, [1])]),
  (`HigherRankBarrington.Scalars, [
    (`HigherRankBarrington.instORingInt, 1000, []),
    (`HigherRankBarrington.instOFieldRat, 1000, [])]),
  (`HigherRankBarrington.IntPoly, [
    (`HigherRankBarrington.rfIc, 1000, [1]),
    (`HigherRankBarrington.rfPeval, 1000, [1, 6])]),
  (`HigherRankBarrington.Mat3, [
    (`HigherRankBarrington.Ops.toAdd, 1000, [1]),
    (`HigherRankBarrington.Ops.toMul, 1000, [1]),
    (`HigherRankBarrington.Ops.toSub, 1000, [1]),
    (`HigherRankBarrington.Ops.toNeg, 1000, [1]),
    (`HigherRankBarrington.opsOfCRing, 100, [1]),
    (`HigherRankBarrington.opsEx, 1000, []),
    (`HigherRankBarrington.M3._sizeOf_inst, 1000, [1])]),
  (`HigherRankBarrington.Complex, [
    (`HigherRankBarrington.Cx._sizeOf_inst, 1000, [1]),
    (`HigherRankBarrington.instCRingCx, 1000, [1])]),
  (`HigherRankBarrington.Extension, [
    (`HigherRankBarrington.QE._sizeOf_inst, 1000, []),
    (`HigherRankBarrington.QE.instCRingQE, 1000, []),
    (`HigherRankBarrington.QE.instDecEqQE, 1000, [])]),
  (`HigherRankBarrington.NRing, [
    (`HigherRankBarrington.NRing.toAdd, 1000, [1]),
    (`HigherRankBarrington.NRing.toMul, 1000, [1]),
    (`HigherRankBarrington.NRing.toNeg, 1000, [1]),
    (`HigherRankBarrington.NRing.toSub, 1000, [1])]),
  (`HigherRankBarrington.PointwiseSU3, [
    (`HigherRankBarrington.instNRingM3, 1000, [1])]),
  (`HigherRankBarrington.Swap, [
    (`HigherRankBarrington.M2._sizeOf_inst, 1000, [1])])]

/-- Targets of the `#print axioms` commands in `VerifyAxioms.lean`, in order, without the library prefix. -/
def printNames : List String :=
  ("CSemi CSemi.casesOn CSemi.noConfusion CSemi.recOn CSemi.mk CSemi.mk.noConfusion CSemi.toAdd \
    CSemi.toMul CSemi.nat CSemi.add_assoc CSemi.add_comm CSemi.mul_assoc CSemi.mul_comm CSemi.mul_add \
    CSemi.zero_add CSemi.zero_mul CSemi.one_mul CSemi.nat_succ CRing CRing.casesOn CRing.noConfusion \
    CRing.recOn CRing.mk CRing.mk.noConfusion CRing.toCSemi CRing.toNeg CRing.toSub CRing.add_neg \
    CRing.sub_eq instOfNatCSemi npow instPowCSemi add_zero' mul_zero' mul_one' add_mul' add_left_comm' \
    mul_left_comm' add_add_comm' mul_mul_comm' nat_add nat_mul lk evM evP mergeAux merge cmpM addAux \
    addP scaleP mulS altP mulGo mulP eqM eqP beq_sound cmpM_eq eqM_sound eqP_sound evM_mergeAux \
    evM_merge evP_addAux evP_addP evP_scaleP evP_mulS evP_altP evP_mulGo evP_mulP powP evP_one evP_powP \
    consP cancAux canc evP_consP sub_balance evP_cancAux evP_canc Ex Ex.below Ex.brecOn Ex.casesOn \
    Ex.ctorElim Ex.noConfusion Ex.recOn Ex.num Ex.num.elim Ex.num.noConfusion Ex.var Ex.var.elim \
    Ex.var.noConfusion Ex.add Ex.add.elim Ex.add.noConfusion Ex.mul Ex.mul.elim Ex.mul.noConfusion \
    Ex.neg Ex.neg.elim Ex.neg.noConfusion Ex.sub Ex.sub.elim Ex.sub.noConfusion Ex.pow Ex.pow.elim \
    Ex.pow.noConfusion instAddEx instMulEx instSubEx instNegEx instOfNatEx numP Ex.nf Ex.nf.go chk Ex.ev \
    add_right_cancel' Rp Rp.canc Rp.add neg_mul' Rp.neg Rp.mul Rp.one Rp.powGo nf_sound chk_sound Lk \
    Lk.casesOn Lk.recOn Lk.mk Lk.eq lk0 lk1 lk2 lk3 lk4 lk5 lk6 lk7 lk8 lk9 lk10 lk11 lk12 lk13 lk14 \
    lk15 lk16 lk17 lk18 lk19 Rf Rf.casesOn Rf.recOn Rf.mk Rf.eq rfAdd rfMul rfSub rfNeg rfPow rfNum \
    rfNat rfVar ring_eq lc1 stepc lc2 lc3 lc4 lcx1 lcx2 lcx3 lcx4 X instPowEx monEx termEx alt pkGo pk \
    RelsHold relL relR rel_eq cert ORing ORing.casesOn ORing.noConfusion ORing.recOn ORing.mk \
    ORing.mk.noConfusion ORing.toCRing ORing.toLE ORing.toLT ORing.lt_irrefl ORing.lt_trans ORing.lt_tri \
    ORing.le_iff ORing.add_lt_add_left ORing.mul_pos ORing.zero_lt_one OField OField.casesOn \
    OField.noConfusion OField.recOn OField.mk OField.mk.noConfusion OField.toInv OField.toORing \
    OField.mul_inv le_refl le_of_eq le_of_lt lt_of_le_of_lt lt_of_lt_of_le le_trans not_le_of_lt \
    ne_of_lt ne_of_gt lt_or_le le_antisymm lt_shift le_shift le_shift1 lt_shift1 sub_nonneg sub_pos \
    le_of_sub lt_of_sub add_nonneg add_pos add_pos' add_le_add mul_nonneg mul_ne_zero eq_zero_of_mul \
    mul_cancel sq_nonneg nonneg_of_mul pos_of_mul le_of_mul_le lt_of_mul_lt mul_le_mul_left zero_le_one \
    nat_nonneg nat_pos lit_pos lit_ne pow_ne two_pos lt_of_sq_lt eq_of_sq_eq eq_zero_of_sq le_lcx1 \
    lt_lcx1 le_lcx2 lt_lcx2 nat_le nat_lt instORingInt mkQ Rep mkQ_rep den_pos rat_den_dvd \
    rat_eq_of_cross int_cancel Rep.pos Rep.uniq Rep.self rat_lt_iff Rep.lt_iff ratAdd ratMul ratInv \
    Rep.add Rep.mul Rep.neg ratNat ratNat_rep ratInv_mul rat_lt_tri rat_irrefl rat_le_iff rat_lt_trans \
    instOFieldRat ic ic_subNatNat ic_neg ic_add ic_mul peval icEx pevEx rfIc pevEx_ev rfPeval padd psmul \
    pmul peval_padd peval_psmul peval_pmul hev mulLin dpow bform length_psmul length_padd length_snoc \
    length_mulLin length_dpow length_bform hev_psmul hev_padd hev_snoc hev_mulLin hev_dpow hev_bform \
    allPos posOn npow_nonneg npow_pos allPos_cons hev_nonneg hev_pos ic_pos ic_lt posOn_sound posChain \
    lastOf posChain_sound peval_neg_of pdd peval_sub loMul hiMul pevalBox pddBox ic_le loMul_le hiMul_ge \
    pevalBox_sound pddBox_sound incOn incOn_sound pflip peval_pflip Ops Ops.casesOn Ops.noConfusion \
    Ops.recOn Ops.mk Ops.mk.noConfusion Ops.toAdd Ops.toMul Ops.toNeg Ops.toSub Ops.num opsOfCRing opsEx \
    M3 M3.casesOn M3.noConfusion M3.recOn M3.mk M3.mk.noConfusion M3.a11 M3.a12 M3.a13 M3.a21 M3.a22 \
    M3.a23 M3.a31 M3.a32 M3.a33 M3.mul M3.add M3.sub M3.tr M3.trace M3.second M3.det M3.normSq M3.cols \
    cross rotXY rotZ M3.c1 M3.c2 M3.c3 M3.ev M3.ev_mul M3.ev_add M3.ev_sub M3.ev_tr M3.ext' M3.zero \
    M3.smul M3.det_mul M3.cayley_hamilton M3.trace_cube eq_zero_or mul_eq_zero M3.cube_zero_iff Cx \
    Cx.casesOn Cx.noConfusion Cx.recOn Cx.mk Cx.mk.noConfusion Cx.re Cx.im Cx.ext' instCRingCx Cx.normSq \
    Cx.conj Cx.ofK Cx.normSq_mul Cx.normSq_neg Cx.ic_eq mulRoot fromRoots padZeros mulRoot_zero \
    mulRoot_pad prodNeg head_fromRoots Cx.normSq_nonneg Cx.eq_zero_or split_zero_roots prodNeg_small \
    int_sq_ge_one mem_map_ic mem_padC kronecker_obstruction QE QE.casesOn QE.noConfusion QE.recOn QE.mk \
    QE.mk.noConfusion QE.c0 QE.c1 QE.c2 QE.c3 QE.ext' QE.mul QE.instCRingQE QE.beq QE.beq_iff \
    QE.instDecEqQE rowComb mmulL maddL msubL msmulL kronL diagL transL traceL subL detL HasRank gateL Q8 \
    htA htB htP htQ htS half_turn_closed half_turn_index_four Q12 swA swA' swW rational_swap_closed \
    rational_swap_linked swCore rational_swap_core rational_swap_rank rtA rtA' rtW rtB rtB' rtP rtP' rtQ \
    rtQ' rank_two_gate_closed rank_two_gate_linked rtS rank_two_gate_operator rank_two_first_power \
    rank_two_square dAx rotA rotB axY axZ frameG frameA gateU gateV gateS qmul commQ closedU closedV \
    Su2Gate Su2Gate.casesOn Su2Gate.recOn Su2Gate.mk Su2Gate.circle Su2Gate.axes Su2Gate.closure \
    Su2Gate.inv prod4 gateU_ev gateV_ev commutator_axis axis_unit gateU_a11 gateU_a12 gateU_a13 \
    gateU_a21 gateU_a22 gateU_a23 gateU_a31 gateU_a32 gateU_a33 gateU_closed gateV_a11 gateV_a12 \
    gateV_a13 gateV_a21 gateV_a22 gateV_a23 gateV_a31 gateV_a32 gateV_a33 gateV_closed det3 \
    det_gauge_split det_same det_cosine det_sine su2_det_law trace_gauge_split trace_C trace_S trace_K \
    trace_L trace_0 su2_trace_law minC minS min2 second_gauge_split second_C second_S second_K second_L \
    second_sine second_same second_cosine su2_second_law n9 brA brB windowP traceF secondF gaugeB \
    su2_trace_form su2_second_form one_ne_zero gate_nonzero unit_parallel closure_d su2_nilpotent_iff \
    su2_nilpotent_exists branch_forces_n9 c0_forms su2_nilpotent_c0 gate_window InBracket \
    outside_nonzero n9_roots_bracketed unique_of_inc neg_bracket n9_root_unique pos_on_bracket \
    neg_of_mul branch_signs n9_sign_changes su2_nilpotent_locus curve12 curve13 quintic quartic gapNum \
    gapDen bezoutA bezoutB InWindow curve13_nonzero curve12_bracket gap_signs curve12_sign_change \
    swap_curve_closure swap_curve_gap swap_curve_third swapClosure quintic_closure quintic_bezout \
    swap_curve_excluded quintic_coprime NRing NRing.casesOn NRing.noConfusion NRing.recOn NRing.mk \
    NRing.mk.noConfusion NRing.toAdd NRing.toMul NRing.toNeg NRing.toSub NRing.zero NRing.one \
    NRing.add_assoc NRing.add_comm NRing.zero_add NRing.add_neg NRing.sub_eq NRing.mul_assoc \
    NRing.one_mul NRing.mul_one NRing.mul_add NRing.add_mul NRing.add_zero NRing.add_right_cancel \
    NRing.neg_add NRing.zero_mul NRing.mul_zero NRing.neg_mul NRing.mul_neg NRing.neg_neg \
    NRing.add_add_comm NRing.neg_add_rev NRing.mul_sub NRing.sub_mul NRing.conj NRing.gateOp \
    NRing.gate_factorisation NRing.transport_first NRing.transport_second short_arc_bound wide_arc_bound \
    closure_margin endpoint_value hMat hMat_normSq tiltM displacement_law M3.one M3.neg M3.mul_assoc' \
    M3.mul_add' M3.add_mul'' M3.one_mul' M3.mul_one'' instNRingM3 row_isometry M3.normSq_mul_right \
    M3.normSq_tr M3.tr_mul M3.normSq_conj M3.normSq_sub_comm displace_A rotA_orth displace_B rotB_orth \
    adjointU adjointV transported transported_norms su3_pointwise_failure sel3 offPair outPair delta \
    blockEntry det2 det3' det4 det5 M3.at swapD swapD' swapM cycD cycM cycTrace minorTab1 minorTab2 \
    minorTab3 minorTab4 minorTab5 tabl tabCheck all_mem det5_congr det5_table swapD_square sel3_scale \
    blockEntry_scale det2_scale det3_scale det4_scale det5_scale cycD_square transposition_minor_one \
    transposition_minor_two transposition_minor_three transposition_minor_scale three_cycle_minor_one \
    three_cycle_minor_two Cx.mul_eq_zero Cx.mul_ne_zero Cx.lit_ne Cx.cancel Cx.pow_ne swap_elim_one \
    swap_elim_two swap_elim_three swap_mixing swap_ratio_one swap_ratio_two swap_forced unit_ne \
    cycle_rearranged cycle_one_split cycle_one_sum cycle_two_split cycle_two_sum cycle_cubic \
    inverse_unique eq_of_sub cycTrace_value transposition_excluded unit_sum_rigid three_cycle_excluded \
    SchurStable schur_small doublet_first doublet_second spin2Contracting spin1Nilpotent \
    spin2_root_modulus a5_dichotomy M2 M2.casesOn M2.noConfusion M2.recOn M2.mk M2.mk.noConfusion M2.a11 \
    M2.a12 M2.a21 M2.a22 M2.mul M2.add M2.scalar M2.ext' planeH planeJ plane_relations planeComb \
    plane_square plane_invertible offDiag commuting_proportional commutant_scalar sixtyQ sixty diagUV \
    sixtyTrace sixty_closure sixty_cosine repeatedTrace repeated_identity repeatedQ repeated_quartic_pos \
    repeated_excluded").splitOn " "

/-- Name equality modulo hygiene marks. -/
def eqName (a b : Name) : Bool := a.eraseMacroScopes == b.eraseMacroScopes

/-- Exact structural equality: constructors, binder names, binder infos, levels, literals. -/
def eqExprExact : Expr → Expr → Bool
  | .bvar i, .bvar j => i == j
  | .fvar a, .fvar b => a == b
  | .mvar a, .mvar b => a == b
  | .sort a, .sort b => a == b
  | .const a us, .const b vs => a == b && us == vs
  | .app f a, .app g b => eqExprExact f g && eqExprExact a b
  | .lam n t b i, .lam m s c j => eqName n m && i == j && eqExprExact t s && eqExprExact b c
  | .forallE n t b i, .forallE m s c j =>
    eqName n m && i == j && eqExprExact t s && eqExprExact b c
  | .letE n t v b x, .letE m s w c y =>
    eqName n m && x == y && eqExprExact t s && eqExprExact v w && eqExprExact b c
  | .lit a, .lit b => a == b
  | .mdata _ a, .mdata _ b => eqExprExact a b
  | .proj s i a, .proj t j b => s == t && i == j && eqExprExact a b
  | _, _ => false

def specRoots : List Name :=
  [`HigherRankBarrington.SpecAlg, `HigherRankBarrington.SpecDefs, `HigherRankBarrington.SpecThms]

def isCopy (n : Name) : Bool := specRoots.any (·.isPrefixOf n)

/-- Send restated names to the library namespace. -/
def toLib (n : Name) : Name :=
  specRoots.foldl (fun m r => m.replacePrefix r `HigherRankBarrington) n

/-- Rename every restated constant inside an expression. -/
def toLibExpr : Expr → Expr
  | .const n us => .const (toLib n) us
  | .app f a => .app (toLibExpr f) (toLibExpr a)
  | .lam n t b i => .lam n (toLibExpr t) (toLibExpr b) i
  | .forallE n t b i => .forallE n (toLibExpr t) (toLibExpr b) i
  | .letE n t v b x => .letE n (toLibExpr t) (toLibExpr v) (toLibExpr b) x
  | .mdata m e => .mdata m (toLibExpr e)
  | .proj s i e => .proj (toLib s) i (toLibExpr e)
  | e => e

/-- Blank all bound names. -/
def blankNames : Expr → Expr
  | .app f a => .app (blankNames f) (blankNames a)
  | .lam _ t b i => .lam `m (blankNames t) (blankNames b) i
  | .forallE _ t b i => .forallE `m (blankNames t) (blankNames b) i
  | .letE _ t v b x => .letE `m (blankNames t) (blankNames v) (blankNames b) x
  | .mdata m e => .mdata m (blankNames e)
  | .proj s i e => .proj s i (blankNames e)
  | e => e

/-- Unfold pattern-matching auxiliaries. Lean shares identical matchers between definitions, so their
generated names, and the bound names inside them, depend on which definition came first. Bound names are
therefore blanked inside matcher bodies, and only there. -/
def openOnce (env : Environment) (e : Expr) : Expr := e.replace fun
  | .const n us =>
    match n with
    | .str _ s =>
      if s.startsWith "match_" || s.startsWith "_sparseCasesOn_" then
        match env.find? n with
        | some i => (i.value?).map fun v => blankNames (v.instantiateLevelParams i.levelParams us)
        | none => none
      else none
    | _ => none
  | _ => none

/-- Matchers may use sparse case eliminators, which are shared in the same way, so opening is repeated. -/
def openMatchers (env : Environment) (e : Expr) : Expr :=
  openOnce env (openOnce env (openOnce env (openOnce env e)))

def isLib (m : Name) : Bool := (`HigherRankBarrington).isPrefixOf m

/-- Compiler-generated companions that the kernel marks as not safe. -/
def isCompilerAux (n : Name) : Bool :=
  let s := n.toString
  s.endsWith "ctorIdx._impl" || s.endsWith "._unsafe_rec"

/-- Matching auxiliaries and proof fragments are opened in place, so a missing counterpart is allowed. -/
def isShared (n : Name) : Bool :=
  match n with
  | .str _ s => s.startsWith "match_" || s.startsWith "_sparseCasesOn_" || s.startsWith "_proof_"
  | _ => false

/-- Every authored theorem has the restated statement. -/
def theoremCheck : CoreM Nat := do
  let env ← getEnv
  for a in theoremNames do
    let b := a.replacePrefix `HigherRankBarrington `HigherRankBarrington.SpecThms
    let some (.thmInfo x) := env.find? a | throwError "missing theorem {a}"
    let some (.thmInfo y) := env.find? b | throwError "missing statement {b}"
    unless x.levelParams == y.levelParams do throwError "universe mismatch at {a}"
    unless eqExprExact x.type (toLibExpr y.type) do throwError "statement mismatch at {a}"
  return theoremNames.length

/-- Every restated constant agrees with the library in kind, universes, type, and value for definitions. -/
def definitionCheck : CoreM Nat := do
  let env ← getEnv
  let mut n : Nat := 0
  for (r, l) in [(`HigherRankBarrington.SpecAlg, algebraNames), (`HigherRankBarrington.SpecDefs, definitionNames)] do
    for a in l do
      let b := a.replacePrefix `HigherRankBarrington r
      unless env.contains a && env.contains b do throwError "missing definition {a}"
  for (c, i) in env.constants.map₂.toList do
    unless isCopy c do continue
    let some j := env.find? (toLib c) | if isShared c then continue else throwError "no library counterpart for {c}"
    if isShared c then continue
    unless i.levelParams == j.levelParams do throwError "universe mismatch at {c}"
    unless eqExprExact (toLibExpr (openMatchers env i.type)) (openMatchers env j.type) do throwError "type mismatch at {c}"
    match i, j with
    | .defnInfo v, .defnInfo w =>
      unless eqExprExact (toLibExpr (openMatchers env v.value)) (openMatchers env w.value) do
        throwError "value mismatch at {c}"
    | .thmInfo _, .thmInfo _ | .inductInfo _, .inductInfo _ | .ctorInfo _, .ctorInfo _
    | .recInfo _, .recInfo _ => pure ()
    | _, _ => throwError "kind mismatch at {c}"
    n := n + 1
  return n

/-- Constructor leaf names, field names, parameter counts and universe counts. -/
def structureCheck : CoreM Nat := do
  let env ← getEnv
  let known := `HigherRankBarrington.Ex :: structureLocks.map Prod.fst
  for (m, d) in env.header.moduleNames.zip env.header.moduleData do
    unless isLib m do continue
    for c in d.constNames do
      if let some (.inductInfo _) := env.find? c then
        unless known.contains c do throwError "unlisted inductive type {c}"
  for (s, u, p, cs, fs) in structureLocks do
    let some (.inductInfo i) := env.find? s | throwError "missing structure {s}"
    unless i.levelParams.length == u && i.numParams == p do throwError "parameter mismatch at {s}"
    unless i.numIndices == 0 && !i.isRec do throwError "shape mismatch at {s}"
    unless i.ctors == cs.map (s ++ ·) do throwError "constructor mismatch at {s}"
    unless (getStructureFields env s).toList == fs do throwError "field mismatch at {s}"
    for c in i.ctors do
      let some (.ctorInfo ci) := env.find? c | throwError "missing constructor {c}"
      unless ci.numFields == fs.length && ci.numParams == p do throwError "field count mismatch at {c}"
  let e := `HigherRankBarrington.Ex
  let some (.inductInfo i) := env.find? e | throwError "missing expression type"
  unless i.ctors == expressionConstructors.map (fun c => e ++ c.1) do throwError "constructor mismatch at {e}"
  for (c, k) in expressionConstructors do
    let some (.ctorInfo ci) := env.find? (e ++ c) | throwError "missing constructor {c}"
    unless ci.numFields == k do throwError "field count mismatch at {c}"
  return structureLocks.length + 1

/-- Library modules and the axiom audit import only `Init` and library modules. -/
def importCheck : CoreM Nat := do
  let env ← getEnv
  let mut n : Nat := 0
  for (m, d) in env.header.moduleNames.zip env.header.moduleData do
    if isLib m || m == `VerifyAxioms then
      n := n + 1
      for i in d.imports do
        unless i.module == `Init || isLib i.module do throwError "{m} imports {i.module}"
      if m == `VerifyAxioms then
        unless d.constNames.isEmpty do throwError "the axiom audit declares constants"
  unless n == 31 do throwError "expected 31 modules, found {n}"
  return n

/-- Kind letter of a constant. -/
def kindOf : ConstantInfo → Option Char
  | .thmInfo _ => some 't'
  | .defnInfo _ => some 'd'
  | .inductInfo _ => some 'i'
  | .ctorInfo _ => some 'c'
  | .recInfo _ => some 'r'
  | _ => none

/-- Bidirectional inventory of (module, name, kind) with exact axiom sets. -/
def inventoryCheck : CoreM MessageData := do
  let env ← getEnv
  let mut counts : List (Char × Nat) := [('t', 0), ('d', 0), ('i', 0), ('c', 0), ('r', 0)]
  let mut axs : List (Char × Nat) := [('0', 0), ('1', 0), ('2', 0), ('3', 0)]
  let mut total : Nat := 0
  let mut aux : Nat := 0
  let mut authored : Nat := 0
  let mut left := inventory
  let mut authoredNames : Array String := #[]
  for (m, d) in env.header.moduleNames.zip env.header.moduleData do
    unless isLib m do continue
    if m == `HigherRankBarrington then
      unless d.constNames.isEmpty do throwError "the root module declares constants"
      continue
    let some s := left.lookup m | throwError "module {m} is not in the inventory"
    left := left.filter (·.1 != m)
    let mut have' : Array String := #[]
    for c in d.constNames do
      let some i := env.find? c | throwError "missing constant {c}"
      let some k := kindOf i | throwError "forbidden kind at {c}"
      unless (`HigherRankBarrington).isPrefixOf (privateToUserName c) do throwError "constant {c} outside the library namespace"
      if i.isUnsafe || i.isPartial then
        unless isCompilerAux c do throwError "not kernel-safe: {c}"
        aux := aux + 1
      let ax ← collectAxioms c
      unless ax.all (fun a => a == ``propext || a == ``Quot.sound) do throwError "{c} depends on {ax}"
      let a := match ax.contains ``propext, ax.contains ``Quot.sound with
        | false, false => '0'
        | true, false => '1'
        | false, true => '2'
        | true, true => '3'
      have' := have'.push (String.singleton k ++ String.singleton a
        ++ (c.replacePrefix `HigherRankBarrington .anonymous).toString)
      counts := counts.map fun (x, n) => if x == k then (x, n + 1) else (x, n)
      axs := axs.map fun (x, n) => if x == a then (x, n + 1) else (x, n)
      total := total + 1
      if k != 'r' && !c.isInternalDetail && (← findDeclarationRanges? c).isSome then
        authored := authored + 1
        authoredNames := authoredNames.push c.toString
    let want := (s.splitOn " ").toArray
    let lt := fun a b : String => decide (a < b)
    let x := have'.qsort lt
    let y := want.qsort lt
    unless x == y do
      let extra := x.filter fun a => !y.contains a
      let gone := y.filter fun a => !x.contains a
      throwError "inventory mismatch in {m}: unlisted {extra}, missing {gone}"
  unless left.isEmpty do throwError "inventory lists absent modules {left.map (·.1)}"
  unless authored == 801 do throwError "expected 801 authored declarations, found {authored}"
  let lt := fun a b : String => decide (a < b)
  let printed := (printNames.map ("HigherRankBarrington." ++ ·)).toArray
  unless authoredNames.qsort lt == printed.qsort lt do throwError "the pinned print list is not the set of authored declarations"
  let show' := fun (l : List (Char × Nat)) => " ".intercalate (l.map fun (c, n) => s!"{c}={n}")
  return m!"constants={total} {show' counts}\naxiom_sets {show' axs} (0 none, 1 propext, 2 Quot.sound, 3 both)\n\
    authored_public={authored} compiler_aux={aux} choice=0 sorry=0 declared=0 sealed=0"

/-- All `rfl` locks are theorems without extra axioms. -/
def instanceCheck : CoreM Nat := do
  let env ← getEnv
  let mut n : Nat := 0
  for (c, i) in env.constants.map₂.toList do
    if (`HigherRankBarrington.SpecInst).isPrefixOf c then
      let .thmInfo _ := i | throwError "instance lock {c} is not a theorem"
      let ax ← collectAxioms c
      unless ax.all (fun a => a == ``propext || a == ``Quot.sound) do throwError "instance lock {c} depends on {ax}"
      n := n + 1
  unless n == 49 do throwError "expected 49 instance locks, found {n}"
  return n

/-- Registrations live in environment metadata, so comparing constants does not cover them. The entries stored
in every library module and in the axiom audit are compared with `instanceTable`, order included. -/
def registrationCheck : CoreM Nat := do
  let env ← getEnv
  let mods := env.header.moduleNames
  let mut found : List (Name × List (Name × Nat × List Nat)) := []
  let mut n : Nat := 0
  for i in [0:mods.size] do
    let m := mods[i]!
    unless isLib m || m == `VerifyAxioms do continue
    for e in Meta.defaultInstanceExtension.getModuleEntries env i do
      throwError "default instance {e.instanceName} in {m}"
    let mut here : Array (Name × Nat × List Nat) := #[]
    for entry in Meta.instanceExtension.ext.getModuleEntries env i do
      match entry with
      | .scoped ns _ => throwError "scoped instance for {ns} in {m}"
      | .global e =>
        let some c := e.globalName? | throwError "unnamed instance in {m}"
        unless e.attrKind == .global do throwError "instance {c} is not global"
        here := here.push (c, e.priority, e.synthOrder.toList)
    n := n + here.size
    let want := (instanceTable.lookup m).getD []
    for (a, b) in here.toList.zip want do
      unless a == b do throwError "instance registration mismatch in {m}: found {a}, pinned {b}"
    unless here.size == want.length do throwError "{m} registers {here.size} instances, pinned {want.length}"
    unless here.isEmpty do found := (m, here.toList) :: found
  unless found.reverse == instanceTable do throwError "instance table differs from the registered instances"
  return n

/-- Replace line comments and nested block comments by a space. Line breaks survive. -/
def stripComments (s : String) : CoreM String := do
  let cs := s.toList.toArray
  let mut out : Array Char := #[]
  let mut i : Nat := 0
  let mut depth : Nat := 0
  while i < cs.size do
    let c := cs[i]!
    let next := if i + 1 < cs.size then cs[i + 1]! else ' '
    if c == '/' && next == '-' then
      depth := depth + 1
      out := out.push ' '
      i := i + 2
    else if depth > 0 && c == '-' && next == '/' then
      depth := depth - 1
      i := i + 2
    else if depth > 0 then
      if c == '\n' then out := out.push c
      i := i + 1
    else if c == '-' && next == '-' then
      while i < cs.size && cs[i]! != '\n' do i := i + 1
    else
      out := out.push c
      i := i + 1
  unless depth == 0 do throwError "unterminated comment in VerifyAxioms.lean"
  return String.ofList out.toList

/-- `VerifyAxioms.lean` holds one import and then the pinned print commands, in the pinned order, and nothing
else. The commands leave no trace in the compiled module, so the source text next to this file is read. -/
def printCheck : CoreM Nat := do
  let dir := (System.FilePath.mk (← getFileName)).parent.getD "."
  let text ← stripComments (← IO.FS.readFile (dir / "VerifyAxioms.lean"))
  let lines := ((text.splitOn "\n").map (·.trimAscii.toString)).filter (· != "")
  let want := "import HigherRankBarrington" :: printNames.map ("#print axioms HigherRankBarrington." ++ ·)
  for (a, b) in lines.zip want do
    unless a == b do throwError "VerifyAxioms.lean has {repr a} where {repr b} is pinned"
  unless lines.length == want.length do
    throwError "VerifyAxioms.lean has {lines.length} commands, pinned {want.length}"
  unless lines == want do throwError "VerifyAxioms.lean differs from the pinned list"
  return printNames.length

def main : CoreM Unit := do
  let t ← theoremCheck
  let g ← definitionCheck
  let s ← structureCheck
  let l ← instanceCheck
  let m ← importCheck
  let r ← registrationCheck
  let p ← printCheck
  logInfo (← inventoryCheck)
  logInfo m!"theorems_restated={t} definitions_restated={definitionNames.length} \
    algebra_restated={algebraNames.length} generated_constants_compared={g}\n\
    structures={s} instance_locks={l} init_only_modules={m}\n\
    instances_registered={r} axiom_prints_ordered={p}\nH2_CHECK_SIGNATURES_OK=1"

end H2Check

#eval H2Check.main
