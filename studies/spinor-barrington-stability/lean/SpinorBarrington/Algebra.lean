import Init
/-
Exact, axiom-free algebra for the Spinor-Barrington formalisation.

Core Lean's own arithmetic lemmas and tactics (`omega`, `simp`, `grind`, many `Int` lemmas) depend
on `propext`, `Quot.sound` or `Classical.choice`. This file therefore builds what it needs from
structural recursion. Section 1 (ring normalisation by kernel reflection) and Section 2 (the
integers as signed pairs of naturals) are adapted from the sibling project
`f0b_choi_lam_phase_diagram` (`ChoiLamPhase/Ring.lean`, `ChoiLamPhase/Arith.lean`).
-/
universe u v

set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace SpinorBarrington

/-! ## 1. Commutative ring normalisation by reflection -/


/-- Commutative semiring with a chosen numeral map `nat`. -/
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

/-- Commutative ring. -/
class CRing (K : Type u) extends CSemi K, Neg K, Sub K where
  add_neg : ∀ a : K, a + -a = nat 0
  sub_eq : ∀ a b : K, a - b = a + -b

instance (priority := low) instOfNatCSemi {K : Type u} [CSemi K] (n : Nat) : OfNat K n :=
  ⟨CSemi.nat n⟩

/-- Natural powers, by structural recursion on the exponent. -/
def npow {K : Type u} [CSemi K] (a : K) : Nat → K
  | 0 => CSemi.nat 1
  | n + 1 => npow a n * a

instance (priority := low) instPowCSemi {K : Type u} [CSemi K] : HPow K Nat K := ⟨npow⟩

section Semi
variable {K : Type u} [CSemi K]
open CSemi

theorem add_zero' (a : K) : a + nat 0 = a := by rw [add_comm, zero_add]
theorem mul_zero' (a : K) : a * nat 0 = nat 0 := by rw [mul_comm, zero_mul]
theorem mul_one' (a : K) : a * nat 1 = a := by rw [mul_comm, one_mul]
theorem add_mul' (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, mul_add, mul_comm c a, mul_comm c b]
theorem add_left_comm' (a b c : K) : a + (b + c) = b + (a + c) := by
  rw [← add_assoc, add_comm a b, add_assoc]
theorem mul_left_comm' (a b c : K) : a * (b * c) = b * (a * c) := by
  rw [← mul_assoc, mul_comm a b, mul_assoc]
theorem add_add_comm' (a b c d : K) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [add_assoc, add_left_comm' b c d, ← add_assoc]

theorem mul_mul_comm' (a b c d : K) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [mul_assoc, mul_left_comm' b c d, ← mul_assoc]

theorem nat_add (m n : Nat) : (nat (m + n) : K) = nat m + nat n := by
  induction n with
  | zero => exact (add_zero' _).symm
  | succ n ih => rw [← Nat.add_assoc, nat_succ, ih, nat_succ n, add_assoc]

theorem nat_mul (m n : Nat) : (nat (m * n) : K) = nat m * nat n := by
  induction n with
  | zero => exact (mul_zero' _).symm
  | succ n ih => rw [Nat.mul_succ, nat_add, ih, nat_succ n, mul_add, mul_one']

/-- Context lookup. -/
def lk : List K → Nat → K
  | [], _ => nat 0
  | x :: _, 0 => x
  | _ :: l, i + 1 => lk l i

/-- Value of a monomial, a list of variable indices. -/
def evM (l : List K) : List Nat → K
  | [] => nat 1
  | i :: m => lk l i * evM l m

/-- Value of a polynomial, a list of coefficient-monomial pairs. -/
def evP (l : List K) : List (Nat × List Nat) → K
  | [] => nat 0
  | (c, m) :: p => nat c * evM l m + evP l p
end Semi

/-- Inner loop of the monomial merge. -/
def mergeAux (x : Nat) (xs : List Nat) (r : List Nat → List Nat) : List Nat → List Nat
  | [] => x :: xs
  | y :: ys => cond (Nat.ble x y) (x :: r (y :: ys)) (y :: mergeAux x xs r ys)

/-- Sorted merge of monomials. -/
def merge : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, ys => mergeAux x xs (merge xs) ys

/-- Lexicographic comparison of monomials. -/
def cmpM : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | x :: xs, y :: ys => cond (Nat.beq x y) (cmpM xs ys) (cond (Nat.ble x y) .lt .gt)

/-- Inner loop of polynomial addition. -/
def addAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat)) :
    List (Nat × List Nat) → List (Nat × List Nat)
  | [] => (c, m) :: p
  | (c', m') :: q => match cmpM m m' with
    | .lt => (c, m) :: r ((c', m') :: q)
    | .eq => (c + c', m) :: r q
    | .gt => (c', m') :: addAux c m p r q

/-- Sorted polynomial addition. -/
def addP : List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | [], q => q
  | (c, m) :: p, q => addAux c m p (addP p) q

/-- Insert one term. -/
def insP (c : Nat) (m : List Nat) : List (Nat × List Nat) → List (Nat × List Nat) :=
  addP [(c, m)]

/-- Add `c * m * q` to an accumulator. -/
def scaleP (c : Nat) (m : List Nat) : List (Nat × List Nat) → List (Nat × List Nat)
  | [] => []
  | (c', m') :: q => insP (c * c') (merge m m') (scaleP c m q)

/-- Polynomial product. -/
def mulP : List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | [], _ => []
  | (c, m) :: p, q => addP (scaleP c m q) (mulP p q)

/-- Structural equality test on monomials. -/
def eqM : List Nat → List Nat → Bool
  | [], [] => true
  | x :: xs, y :: ys => cond (Nat.beq x y) (eqM xs ys) false
  | [], _ :: _ => false
  | _ :: _, [] => false

/-- Structural equality test on polynomials. -/
def eqP : List (Nat × List Nat) → List (Nat × List Nat) → Bool
  | [], [] => true
  | (c, m) :: p, (c', m') :: q => cond (Nat.beq c c') (cond (eqM m m') (eqP p q) false) false
  | [], _ :: _ => false
  | _ :: _, [] => false

theorem beq_sound : ∀ {x y : Nat}, Nat.beq x y = true → x = y
  | 0, 0, _ => rfl
  | _ + 1, _ + 1, h => congrArg Nat.succ (beq_sound h)
  | 0, _ + 1, h => nomatch h
  | _ + 1, 0, h => nomatch h

theorem cmpM_eq : ∀ {m n : List Nat}, cmpM m n = .eq → m = n
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | x :: xs, y :: ys, h => by
    unfold cmpM at h
    cases hb : Nat.beq x y with
    | true => rw [hb] at h; rw [beq_sound hb, cmpM_eq h]
    | false =>
      rw [hb] at h
      cases hc : Nat.ble x y with
      | true => rw [hc] at h; exact nomatch h
      | false => rw [hc] at h; exact nomatch h

theorem eqM_sound : ∀ {m n : List Nat}, eqM m n = true → m = n
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | x :: xs, y :: ys, h => by
    unfold eqM at h
    cases hb : Nat.beq x y with
    | true => rw [hb] at h; rw [beq_sound hb, eqM_sound h]
    | false => rw [hb] at h; exact nomatch h

theorem eqP_sound : ∀ {p q : List (Nat × List Nat)}, eqP p q = true → p = q
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | (c, m) :: p, (c', m') :: q, h => by
    unfold eqP at h
    cases hb : Nat.beq c c' with
    | true =>
      rw [hb] at h
      cases hm : eqM m m' with
      | true => rw [hm] at h; rw [beq_sound hb, eqM_sound hm, eqP_sound h]
      | false => rw [hm] at h; exact nomatch h
    | false => rw [hb] at h; exact nomatch h

section Sound
variable {K : Type u} [CSemi K] (l : List K)
open CSemi

theorem evM_mergeAux (x : Nat) (xs : List Nat) (r : List Nat → List Nat)
    (hr : ∀ ys, evM l (r ys) = evM l xs * evM l ys) :
    ∀ ys, evM l (mergeAux x xs r ys) = lk l x * evM l xs * evM l ys
  | [] => (mul_one' _).symm
  | y :: ys => by
    unfold mergeAux
    cases Nat.ble x y with
    | true =>
      show lk l x * evM l (r (y :: ys)) = _
      rw [hr, mul_assoc]
    | false =>
      show lk l y * evM l (mergeAux x xs r ys) = _ * (lk l y * evM l ys)
      rw [evM_mergeAux x xs r hr ys, mul_left_comm']

theorem evM_merge : ∀ xs ys, evM l (merge xs ys) = evM l xs * evM l ys
  | [], _ => (one_mul _).symm
  | x :: xs, ys => evM_mergeAux l x xs (merge xs) (evM_merge xs) ys

theorem evP_addAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat))
    (hr : ∀ q, evP l (r q) = evP l p + evP l q) :
    ∀ q, evP l (addAux c m p r q) = nat c * evM l m + evP l p + evP l q
  | [] => (add_zero' _).symm
  | (c', m') :: q => by
    unfold addAux
    cases h : cmpM m m' with
    | lt =>
      show nat c * evM l m + evP l (r ((c', m') :: q)) = _
      rw [hr, add_assoc]
    | eq =>
      show nat (c + c') * evM l m + evP l (r q) = _ + (nat c' * evM l m' + evP l q)
      rw [hr, nat_add, add_mul', ← cmpM_eq h, add_add_comm']
    | gt =>
      show nat c' * evM l m' + evP l (addAux c m p r q) = _ + (nat c' * evM l m' + evP l q)
      rw [evP_addAux c m p r hr q, add_left_comm']

theorem evP_addP : ∀ p q, evP l (addP p q) = evP l p + evP l q
  | [], _ => (zero_add _).symm
  | (c, m) :: p, q => evP_addAux l c m p (addP p) (evP_addP p) q

theorem evP_scaleP (c : Nat) (m : List Nat) :
    ∀ q, evP l (scaleP c m q) = nat c * evM l m * evP l q
  | [] => (mul_zero' _).symm
  | (c', m') :: q => by
    show evP l (addP [(c * c', merge m m')] (scaleP c m q)) = _ * (nat c' * evM l m' + evP l q)
    rw [evP_addP, evP_scaleP c m q, mul_add]
    show nat (c * c') * evM l (merge m m') + nat 0 + _ = _
    rw [add_zero', nat_mul, evM_merge, mul_mul_comm']

theorem evP_mulP : ∀ p q, evP l (mulP p q) = evP l p * evP l q
  | [], _ => (zero_mul _).symm
  | (c, m) :: p, q => by
    show evP l (addP (scaleP c m q) (mulP p q)) = (nat c * evM l m + evP l p) * evP l q
    rw [evP_addP, evP_scaleP, evP_mulP p q, add_mul']

/-- Iterated product. -/
def powP (p : List (Nat × List Nat)) : Nat → List (Nat × List Nat)
  | 0 => [(1, [])]
  | n + 1 => mulP (powP p n) p

theorem evP_one : evP l [(1, [])] = nat 1 := by
  show nat 1 * nat 1 + nat 0 = _
  rw [add_zero', one_mul]

theorem evP_powP (p : List (Nat × List Nat)) : ∀ n, evP l (powP p n) = npow (evP l p) n
  | 0 => evP_one l
  | n + 1 => by
    show evP l (mulP (powP p n) p) = npow _ n * _
    rw [evP_mulP, evP_powP p n]
end Sound

/-- Reified ring expressions. -/
inductive Ex where
  | num (n : Nat)
  | var (i : Nat)
  | add (a b : Ex)
  | mul (a b : Ex)
  | neg (a : Ex)
  | sub (a b : Ex)
  | pow (a : Ex) (n : Nat)

/-- Constant polynomial (empty for zero). -/
def numP : Nat → List (Nat × List Nat)
  | 0 => []
  | n + 1 => [(n + 1, [])]

/-- Positive and negative parts of the normal form. -/
def Ex.nf : Ex → List (Nat × List Nat) × List (Nat × List Nat)
  | .num n => (numP n, [])
  | .var i => ([(1, [i])], [])
  | .add a b => match a.nf, b.nf with
    | (p, n), (p', n') => (addP p p', addP n n')
  | .mul a b => match a.nf, b.nf with
    | (p, n), (p', n') => (addP (mulP p p') (mulP n n'), addP (mulP p n') (mulP n p'))
  | .neg a => match a.nf with
    | (p, n) => (n, p)
  | .sub a b => match a.nf, b.nf with
    | (p, n), (p', n') => (addP p n', addP n p')
  | .pow a k => go a.nf k
where
  /-- Power loop on signed pairs. -/
  go (a : List (Nat × List Nat) × List (Nat × List Nat)) :
      Nat → List (Nat × List Nat) × List (Nat × List Nat)
    | 0 => ([(1, [])], [])
    | k + 1 => match go a k, a with
      | (p, n), (p', n') => (addP (mulP p p') (mulP n n'), addP (mulP p n') (mulP n p'))

/-- The boolean identity test. -/
def chk (a b : Ex) : Bool := match a.nf, b.nf with
  | (p, n), (p', n') => eqP (addP p n') (addP p' n)

section Ring
variable {K : Type u} [CRing K]
open CSemi CRing

/-- Value of a reified expression. -/
def Ex.ev (l : List K) : Ex → K
  | .num n => nat n
  | .var i => lk l i
  | .add a b => a.ev l + b.ev l
  | .mul a b => a.ev l * b.ev l
  | .neg a => -a.ev l
  | .sub a b => a.ev l - b.ev l
  | .pow a n => npow (a.ev l) n

theorem add_right_cancel' {a b c : K} (h : a + c = b + c) : a = b := by
  have h2 : a + c + -c = b + c + -c := by rw [h]
  rw [add_assoc, add_assoc, add_neg, add_zero', add_zero'] at h2
  exact h2

/-- `x` is represented by the signed pair `s`: `x + n = p`. -/
def Rp (l : List K) (x : K) (s : List (Nat × List Nat) × List (Nat × List Nat)) : Prop :=
  x + evP l s.2 = evP l s.1

theorem Rp.add {l : List K} {x y : K} {p n p' n'} (h : Rp l x (p, n)) (h' : Rp l y (p', n')) :
    Rp l (x + y) (addP p p', addP n n') := by
  show x + y + evP l (addP n n') = evP l (addP p p')
  rw [evP_addP, evP_addP, add_add_comm', h, h']

theorem neg_mul' (a b : K) : -a * b = -(a * b) := by
  apply add_right_cancel' (c := a * b)
  rw [← add_mul', add_comm (-a), add_neg, zero_mul, add_comm, add_neg]

theorem Rp.neg {l : List K} {x : K} {p n} (h : Rp l x (p, n)) : Rp l (-x) (n, p) := by
  show -x + evP l p = evP l n
  have h : x + evP l n = evP l p := h
  rw [← h, ← add_assoc, add_comm (-x), add_neg, zero_add]

theorem Rp.mul {l : List K} {x y : K} {p n p' n'} (h : Rp l x (p, n)) (h' : Rp l y (p', n')) :
    Rp l (x * y) (addP (mulP p p') (mulP n n'), addP (mulP p n') (mulP n p')) := by
  show x * y + evP l (addP (mulP p n') (mulP n p')) = evP l (addP (mulP p p') (mulP n n'))
  rw [evP_addP, evP_addP, evP_mulP, evP_mulP, evP_mulP, evP_mulP]
  have h : x + evP l n = evP l p := h
  have h' : y + evP l n' = evP l p' := h'
  rw [← h, ← h']
  generalize evP l n = a
  generalize evP l n' = b
  rw [add_mul', add_mul', mul_add, mul_add]
  generalize a * y + a * b = s
  rw [add_assoc (x * b), add_comm (a * b) s, add_assoc _ s, add_assoc (x * y)]

theorem Rp.one (l : List K) : Rp l (nat 1) ([(1, [])], []) := by
  show nat 1 + nat 0 = evP l [(1, [])]
  rw [evP_one, add_zero']

theorem Rp.powGo {l : List K} {x : K} {s} (h : Rp l x s) : ∀ k, Rp l (npow x k) (Ex.nf.go s k)
  | 0 => Rp.one l
  | k + 1 => Rp.mul (Rp.powGo h k) h

theorem nf_sound (l : List K) : ∀ e : Ex, Rp l (e.ev l) e.nf
  | .num 0 => add_zero' _
  | .num (n + 1) => by
    show nat (n + 1) + nat 0 = nat (n + 1) * nat 1 + nat 0
    rw [mul_one']
  | .var i => by
    show lk l i + nat 0 = nat 1 * (lk l i * nat 1) + nat 0
    rw [mul_one', one_mul]
  | .add a b => (nf_sound l a).add (nf_sound l b)
  | .mul a b => (nf_sound l a).mul (nf_sound l b)
  | .neg a => (nf_sound l a).neg
  | .sub a b => by
    show Rp l (a.ev l - b.ev l) _
    rw [sub_eq]
    exact (nf_sound l a).add (nf_sound l b).neg
  | .pow a k => (nf_sound l a).powGo k

theorem chk_sound (l : List K) {a b : Ex} (h : chk a b = true) : a.ev l = b.ev l := by
  have ha : a.ev l + evP l a.nf.2 = evP l a.nf.1 := nf_sound l a
  have hb : b.ev l + evP l b.nf.2 = evP l b.nf.1 := nf_sound l b
  have h2 : evP l (addP a.nf.1 b.nf.2) = evP l (addP b.nf.1 a.nf.2) :=
    congrArg (evP l) (eqP_sound h)
  rw [evP_addP, evP_addP, ← ha, ← hb, add_assoc, add_assoc, add_comm (evP l b.nf.2)] at h2
  exact add_right_cancel' h2

/-- Context lookup as a class, for reification by instance search. -/
class Lk (l : List K) (i : outParam Nat) (x : K) : Prop where
  eq : lk l i = x

instance (priority := high) lkZero (x : K) (l : List K) : Lk (x :: l) 0 x := ⟨rfl⟩
instance lkSucc (x y : K) (l : List K) (i : Nat) [h : Lk l i x] : Lk (y :: l) (i + 1) x := ⟨h.eq⟩

/-- Reification of `x` as `e` in context `l`. -/
class Rf (l : List K) (e : outParam Ex) (x : K) : Prop where
  eq : e.ev l = x

instance rfAdd (l : List K) (a b : K) (x y : Ex) [h : Rf l x a] [h' : Rf l y b] :
    Rf l (.add x y) (a + b) := ⟨by rw [← h.eq, ← h'.eq]; rfl⟩
instance rfMul (l : List K) (a b : K) (x y : Ex) [h : Rf l x a] [h' : Rf l y b] :
    Rf l (.mul x y) (a * b) := ⟨by rw [← h.eq, ← h'.eq]; rfl⟩
instance rfSub (l : List K) (a b : K) (x y : Ex) [h : Rf l x a] [h' : Rf l y b] :
    Rf l (.sub x y) (a - b) := ⟨by rw [← h.eq, ← h'.eq]; rfl⟩
instance rfNeg (l : List K) (a : K) (x : Ex) [h : Rf l x a] :
    Rf l (.neg x) (-a) := ⟨by rw [← h.eq]; rfl⟩
instance rfPow (l : List K) (a : K) (x : Ex) (n : Nat) [h : Rf l x a] :
    Rf l (.pow x n) (a ^ n) := ⟨by rw [← h.eq]; rfl⟩
instance (priority := 50) rfNum (l : List K) (n : Nat) : Rf l (.num n) (no_index (OfNat.ofNat n) : K) := ⟨rfl⟩
instance rfNat (l : List K) (n : Nat) : Rf l (.num n) (nat n : K) := ⟨rfl⟩
instance (priority := low) rfVar (l : List K) (x : K) (i : Nat) [h : Lk l i x] :
    Rf l (.var i) x := ⟨h.eq⟩

/-- Prove a ring identity in the listed atoms. -/
theorem ring_eq (l : List K) {a b : K} {x y : Ex} [ha : Rf l x a] [hb : Rf l y b]
    (h : chk x y = true := by decide +kernel) : a = b := by
  rw [← ha.eq, ← hb.eq]; exact chk_sound l h

/-- `a = b` because `a - b = c * (p - q)` and `p = q`. -/
theorem lc1 (l : List K) (c : K) {p q : K} (e : p = q) {a b : K} {x y : Ex}
    [ha : Rf l x (a + c * q)] [hb : Rf l y (b + c * p)]
    (h : chk x y = true := by decide +kernel) : a = b := by
  have h := @ring_eq K _ l _ _ x y ha hb h
  rw [e] at h; exact add_right_cancel' h

/-- One step of a chained linear combination. -/
theorem stepc (c : K) {p q : K} (e : p = q) {a b : K} (h : a + c * q = b + c * p) : a = b := by
  rw [e] at h; exact add_right_cancel' h

/-- Two-hypothesis linear combination. -/
theorem lc2 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    {a b : K} {x y : Ex} [ha : Rf l x (a + (c * q + c' * q'))] [hb : Rf l y (b + (c * p + c' * p'))]
    (h : chk x y = true := by decide +kernel) : a = b := by
  have h := @ring_eq K _ l _ _ x y ha hb h
  rw [e, e'] at h; exact add_right_cancel' h

/-- Three-hypothesis linear combination. -/
theorem lc3 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    (d : K) {r s : K} (f : r = s) {a b : K} {x y : Ex}
    [ha : Rf l x (a + (c * q + c' * q' + d * s))] [hb : Rf l y (b + (c * p + c' * p' + d * r))]
    (h : chk x y = true := by decide +kernel) : a = b := by
  have h := @ring_eq K _ l _ _ x y ha hb h
  rw [e, e', f] at h; exact add_right_cancel' h

/-- Four-hypothesis linear combination. -/
theorem lc4 (l : List K) (c : K) {p q : K} (e : p = q) (c' : K) {p' q' : K} (e' : p' = q')
    (d : K) {r s : K} (f : r = s) (d' : K) {r' s' : K} (f' : r' = s') {a b : K} {x y : Ex}
    [ha : Rf l x (a + (c * q + c' * q' + d * s + d' * s'))]
    [hb : Rf l y (b + (c * p + c' * p' + d * r + d' * r'))]
    (h : chk x y = true := by decide +kernel) : a = b := by
  have h := @ring_eq K _ l _ _ x y ha hb h
  rw [e, e', f, f'] at h; exact add_right_cancel' h
end Ring

/-! ### Semiring version (used for `Nat`) -/

/-- Reified semiring expressions. -/
inductive Sx where
  | num (n : Nat)
  | var (i : Nat)
  | add (a b : Sx)
  | mul (a b : Sx)

/-- Semiring normal form. -/
def Sx.nf : Sx → List (Nat × List Nat)
  | .num n => numP n
  | .var i => [(1, [i])]
  | .add a b => addP a.nf b.nf
  | .mul a b => mulP a.nf b.nf

section SemiReify
variable {K : Type u} [CSemi K]
open CSemi

/-- Value of a reified semiring expression. -/
def Sx.ev (l : List K) : Sx → K
  | .num n => nat n
  | .var i => lk l i
  | .add a b => a.ev l + b.ev l
  | .mul a b => a.ev l * b.ev l

theorem snf_sound (l : List K) : ∀ e : Sx, evP l e.nf = e.ev l
  | .num 0 => rfl
  | .num (n + 1) => by
    show nat (n + 1) * nat 1 + nat 0 = nat (n + 1)
    rw [mul_one', add_zero']
  | .var i => by
    show nat 1 * (lk l i * nat 1) + nat 0 = lk l i
    rw [mul_one', one_mul, add_zero']
  | .add a b => by
    show evP l (addP a.nf b.nf) = a.ev l + b.ev l
    rw [evP_addP, snf_sound l a, snf_sound l b]
  | .mul a b => by
    show evP l (mulP a.nf b.nf) = a.ev l * b.ev l
    rw [evP_mulP, snf_sound l a, snf_sound l b]

/-- Lookup class over semirings. -/
class SLk (l : List K) (i : outParam Nat) (x : K) : Prop where
  eq : lk l i = x

instance (priority := high) slkZero (x : K) (l : List K) : SLk (x :: l) 0 x := ⟨rfl⟩
instance slkSucc (x y : K) (l : List K) (i : Nat) [h : SLk l i x] : SLk (y :: l) (i + 1) x := ⟨h.eq⟩

/-- Reification class over semirings. -/
class Sf (l : List K) (e : outParam Sx) (x : K) : Prop where
  eq : e.ev l = x

instance sfAdd (l : List K) (a b : K) (x y : Sx) [h : Sf l x a] [h' : Sf l y b] :
    Sf l (.add x y) (a + b) := ⟨by rw [← h.eq, ← h'.eq]; rfl⟩
instance sfMul (l : List K) (a b : K) (x y : Sx) [h : Sf l x a] [h' : Sf l y b] :
    Sf l (.mul x y) (a * b) := ⟨by rw [← h.eq, ← h'.eq]; rfl⟩
instance (priority := 50) sfNum (l : List K) (n : Nat) : Sf l (.num n) (no_index (OfNat.ofNat n) : K) := ⟨rfl⟩
instance (priority := low) sfVar (l : List K) (x : K) (i : Nat) [h : SLk l i x] :
    Sf l (.var i) x := ⟨h.eq⟩

/-- Prove a commutative semiring identity in the listed atoms. -/
theorem semi_eq (l : List K) {a b : K} {x y : Sx} [ha : Sf l x a] [hb : Sf l y b]
    (h : eqP x.nf y.nf = true := by decide +kernel) : a = b := by
  rw [← ha.eq, ← hb.eq, ← snf_sound l x, ← snf_sound l y, eqP_sound h]
end SemiReify


/-! ## 2. The integers -/

instance instCSemiNat : CSemi Nat where
  nat n := n
  add_assoc := Nat.add_assoc
  add_comm := Nat.add_comm
  mul_assoc a b c := by
    induction c with
    | zero => rfl
    | succ c ih => rw [Nat.mul_succ, ih, Nat.mul_succ, Nat.mul_add]
  mul_comm := Nat.mul_comm
  mul_add := Nat.mul_add
  zero_add a := Nat.add_comm 0 a
  zero_mul a := Nat.mul_comm 0 a
  one_mul := Nat.one_mul
  nat_succ _ := rfl


instance (priority := 50) sfNat (l : List Nat) (n : Nat) : Sf l (.num n) (no_index (OfNat.ofNat n) : Nat) := ⟨rfl⟩

theorem nat_add_right_cancel {a b c : Nat} (h : a + c = b + c) : a = b := by
  induction c with
  | zero => exact h
  | succ c ih => exact ih (congrArg Nat.pred h)

/-! ### The integers as signed pairs of naturals -/

/-- `x` is the difference `p - n`. -/
def ZR : Int → Nat → Nat → Prop
  | .ofNat k, p, n => k + n = p
  | .negSucc k, p, n => p + (k + 1) = n

theorem ZR.uniq : ∀ {x y : Int} {p n : Nat}, ZR x p n → ZR y p n → x = y
  | .ofNat a, .ofNat b, p, n, h, h' => by
    have h : a + n = p := h
    have h' : b + n = p := h'
    rw [nat_add_right_cancel (h.trans h'.symm)]
  | .negSucc a, .negSucc b, p, n, h, h' => by
    have h : p + (a + 1) = n := h
    have h' : p + (b + 1) = n := h'
    have e : a + (p + 1) = b + (p + 1) :=
      (semi_eq [a, p]).trans ((h.trans h'.symm).trans (semi_eq [b, p]))
    rw [nat_add_right_cancel e]
  | .ofNat a, .negSucc b, p, n, h, h' => by
    have h : a + n = p := h
    have h' : p + (b + 1) = n := h'
    rw [← h] at h'
    have e : (a + b + 1) + n = 0 + n := (semi_eq [a, b, n]).trans (h'.trans (semi_eq [n]))
    exact nomatch nat_add_right_cancel e
  | .negSucc a, .ofNat b, p, n, h, h' => by
    have h : p + (a + 1) = n := h
    have h' : b + n = p := h'
    rw [← h'] at h
    have e : (a + b + 1) + n = 0 + n := (semi_eq [a, b, n]).trans (h.trans (semi_eq [n]))
    exact nomatch nat_add_right_cancel e

theorem ZR.congr : ∀ {x : Int} {p n p' n' : Nat}, ZR x p n → p + n' = p' + n → ZR x p' n'
  | .ofNat a, p, n, p', n', h, e => by
    have h : a + n = p := h
    show a + n' = p'
    rw [← h] at e
    exact nat_add_right_cancel (c := n) ((semi_eq [a, n, n']).trans e)
  | .negSucc a, p, n, p', n', h, e => by
    have h : p + (a + 1) = n := h
    show p' + (a + 1) = n'
    rw [← h] at e
    exact nat_add_right_cancel (c := p) ((semi_eq [a, p, p']).trans (e.symm.trans (semi_eq [p, n'])))

/-- Positive part. -/
def zp : Int → Nat
  | .ofNat k => k
  | .negSucc _ => 0
/-- Negative part. -/
def zn : Int → Nat
  | .ofNat _ => 0
  | .negSucc k => k + 1

theorem ZR.self : ∀ x : Int, ZR x (zp x) (zn x)
  | .ofNat _ => rfl
  | .negSucc k => Nat.zero_add (k + 1)

theorem ZR.subNat : ∀ m n : Nat, ZR (Int.subNatNat m n) m n
  | m, 0 => by
    have e : 0 - m = 0 := Nat.eq_zero_of_le_zero (Nat.sub_le 0 m)
    unfold Int.subNatNat
    rw [e]
    exact rfl
  | 0, n + 1 => by
    show ZR (Int.subNatNat 0 (n + 1)) 0 (n + 1)
    unfold Int.subNatNat
    exact Nat.zero_add (n + 1)
  | m + 1, n + 1 => by
    have h := ZR.subNat m n
    have e : Int.subNatNat (m + 1) (n + 1) = Int.subNatNat m n := by
      unfold Int.subNatNat
      rw [Nat.succ_sub_succ, Nat.succ_sub_succ]
    rw [e]
    exact h.congr (semi_eq [m, n])

theorem ZR.add : ∀ {x y : Int} {p n p' n' : Nat}, ZR x p n → ZR y p' n' →
    ZR (x + y) (p + p') (n + n')
  | .ofNat a, .ofNat b, p, n, p', n', h, h' => by
    have h : a + n = p := h
    have h' : b + n' = p' := h'
    show (a + b) + (n + n') = p + p'
    rw [← h, ← h']; exact semi_eq [a, b, n, n']
  | .negSucc a, .negSucc b, p, n, p', n', h, h' => by
    have h : p + (a + 1) = n := h
    have h' : p' + (b + 1) = n' := h'
    show p + p' + (a + b + 1 + 1) = n + n'
    rw [← h, ← h']; exact semi_eq [a, b, p, p']
  | .ofNat a, .negSucc b, p, n, p', n', h, h' => by
    have h : a + n = p := h
    have h' : p' + (b + 1) = n' := h'
    show ZR (Int.subNatNat a (b + 1)) _ _
    refine (ZR.subNat a (b + 1)).congr ?_
    rw [← h, ← h']; exact semi_eq [a, b, n, p']
  | .negSucc a, .ofNat b, p, n, p', n', h, h' => by
    have h : p + (a + 1) = n := h
    have h' : b + n' = p' := h'
    show ZR (Int.subNatNat b (a + 1)) _ _
    refine (ZR.subNat b (a + 1)).congr ?_
    rw [← h, ← h']; exact semi_eq [a, b, p, n']

theorem ZR.neg : ∀ {x : Int} {p n : Nat}, ZR x p n → ZR (-x) n p
  | .ofNat 0, p, n, h => by
    have h : 0 + n = p := h
    show 0 + p = n
    rw [← h]; exact semi_eq [n]
  | .ofNat (a + 1), p, n, h => by
    have h : a + 1 + n = p := h
    show n + (a + 1) = p
    rw [← h]; exact semi_eq [a, n]
  | .negSucc a, p, n, h => by
    have h : p + (a + 1) = n := h
    show a + 1 + p = n
    rw [← h]; exact semi_eq [a, p]

theorem ZR.negOfNat : ∀ k : Nat, ZR (Int.negOfNat k) 0 k
  | 0 => rfl
  | k + 1 => Nat.zero_add (k + 1)

theorem ZR.mul : ∀ {x y : Int} {p n p' n' : Nat}, ZR x p n → ZR y p' n' →
    ZR (x * y) (p * p' + n * n') (p * n' + n * p')
  | .ofNat a, .ofNat b, p, n, p', n', h, h' => by
    have h : a + n = p := h
    have h' : b + n' = p' := h'
    show (a * b) + (p * n' + n * p') = p * p' + n * n'
    rw [← h, ← h']; exact semi_eq [a, b, n, n']
  | .negSucc a, .negSucc b, p, n, p', n', h, h' => by
    have h : p + (a + 1) = n := h
    have h' : p' + (b + 1) = n' := h'
    show ((a + 1) * (b + 1)) + (p * n' + n * p') = p * p' + n * n'
    rw [← h, ← h']; exact semi_eq [a, b, p, p']
  | .ofNat a, .negSucc b, p, n, p', n', h, h' => by
    have h : a + n = p := h
    have h' : p' + (b + 1) = n' := h'
    show ZR (Int.negOfNat (a * (b + 1))) _ _
    refine (ZR.negOfNat _).congr ?_
    rw [← h, ← h']; exact semi_eq [a, b, n, p']
  | .negSucc a, .ofNat b, p, n, p', n', h, h' => by
    have h : p + (a + 1) = n := h
    have h' : b + n' = p' := h'
    show ZR (Int.negOfNat ((a + 1) * b)) _ _
    refine (ZR.negOfNat _).congr ?_
    rw [← h, ← h']; exact semi_eq [a, b, p, n']

instance instCRingInt : CRing Int where
  nat n := Int.ofNat n
  add_assoc a b c := (((ZR.self a).add (ZR.self b)).add (ZR.self c)).uniq
    (((ZR.self a).add ((ZR.self b).add (ZR.self c))).congr
      (semi_eq [zp a, zp b, zp c, zn a, zn b, zn c]))
  add_comm a b := ((ZR.self a).add (ZR.self b)).uniq
    (((ZR.self b).add (ZR.self a)).congr (semi_eq [zp a, zp b, zn a, zn b]))
  mul_assoc a b c := (((ZR.self a).mul (ZR.self b)).mul (ZR.self c)).uniq
    (((ZR.self a).mul ((ZR.self b).mul (ZR.self c))).congr
      (semi_eq [zp a, zp b, zp c, zn a, zn b, zn c]))
  mul_comm a b := ((ZR.self a).mul (ZR.self b)).uniq
    (((ZR.self b).mul (ZR.self a)).congr (semi_eq [zp a, zp b, zn a, zn b]))
  mul_add a b c := ((ZR.self a).mul ((ZR.self b).add (ZR.self c))).uniq
    ((((ZR.self a).mul (ZR.self b)).add ((ZR.self a).mul (ZR.self c))).congr
      (semi_eq [zp a, zp b, zp c, zn a, zn b, zn c]))
  zero_add a := (ZR.add (x := .ofNat 0) (p := 0) (n := 0) rfl (ZR.self a)).uniq
    ((ZR.self a).congr (semi_eq [zp a, zn a]))
  zero_mul a := (ZR.mul (x := .ofNat 0) (p := 0) (n := 0) rfl (ZR.self a)).uniq
    (ZR.congr (x := .ofNat 0) (p := 0) (n := 0) rfl (semi_eq [zp a, zn a]))
  one_mul a := (ZR.mul (x := .ofNat 1) (p := 1) (n := 0) rfl (ZR.self a)).uniq
    ((ZR.self a).congr (semi_eq [zp a, zn a]))
  nat_succ _ := rfl
  add_neg a := ((ZR.self a).add (ZR.self a).neg).uniq
    (ZR.congr (x := .ofNat 0) (p := 0) (n := 0) rfl (semi_eq [zp a, zn a]))
  sub_eq _ _ := rfl

instance (priority := 50) rfIntLit (l : List Int) (n : Nat) : Rf l (.num n) (no_index (OfNat.ofNat n) : Int) := ⟨rfl⟩

theorem int_mul_eq_zero : ∀ {a b : Int}, a * b = 0 → a = 0 ∨ b = 0
  | .ofNat 0, _, _ => .inl rfl
  | _, .ofNat 0, _ => .inr rfl
  | .ofNat (_ + 1), .ofNat (_ + 1), h => nomatch h
  | .ofNat (_ + 1), .negSucc _, h => nomatch h
  | .negSucc _, .ofNat (_ + 1), h => nomatch h
  | .negSucc _, .negSucc _, h => nomatch h

/-! ## 3. Ordered commutative rings (no division, no quotients, no classical logic)

Trichotomy is a field of the structure, stated as a disjunction. `Int`, `ZSqrt5` and `ZPhi` are
proved to be models below; the reals are (classically) a model as well. -/

/-- A linearly ordered commutative ring. -/
class ORing (K : Type u) extends CRing K, LT K where
  zero_lt_one : (CSemi.nat 0 : K) < CSemi.nat 1
  lt_irrefl : ∀ a : K, ¬ a < a
  lt_trans : ∀ a b c : K, a < b → b < c → a < c
  lt_tri : ∀ a b : K, a < b ∨ a = b ∨ b < a
  add_lt : ∀ a b c : K, a < b → a + c < b + c
  mul_pos : ∀ a b : K, CSemi.nat 0 < a → CSemi.nat 0 < b → CSemi.nat 0 < a * b

instance (priority := low) instLEORing {K : Type u} [ORing K] : LE K := ⟨fun a b => a < b ∨ a = b⟩

section Order
variable {K : Type u} [ORing K]
open ORing

theorem one_pos : (0 : K) < 1 := zero_lt_one
theorem ne_of_pos {a : K} (h : 0 < a) : a ≠ 0 := fun e => lt_irrefl a (by rw [e] at h ⊢; exact h)
theorem lt_asymm {a b : K} (h : a < b) (h' : b < a) : False := lt_irrefl a (lt_trans a b a h h')
theorem le_refl' (a : K) : a ≤ a := .inr rfl
theorem le_of_lt {a b : K} (h : a < b) : a ≤ b := .inl h
theorem not_lt_of_le {a b : K} (h : a ≤ b) (h' : b < a) : False := by
  cases h with
  | inl h => exact lt_asymm h h'
  | inr h => rw [h] at h'; exact lt_irrefl b h'
theorem lt_or_ge (a b : K) : a < b ∨ b ≤ a := by
  cases lt_tri a b with
  | inl h => exact .inl h
  | inr h => cases h with
    | inl h => exact .inr (.inr h.symm)
    | inr h => exact .inr (.inl h)
theorem eq_or_ne (a b : K) : a = b ∨ a ≠ b := by
  cases lt_tri a b with
  | inl h => exact .inr (fun e => lt_irrefl b (by rw [e] at h; exact h))
  | inr h => cases h with
    | inl h => exact .inl h
    | inr h => exact .inr (fun e => lt_irrefl b (by rw [e] at h; exact h))
theorem lt_of_lt_of_le {a b c : K} (h : a < b) (h' : b ≤ c) : a < c := by
  cases h' with
  | inl h' => exact lt_trans _ _ _ h h'
  | inr h' => rw [← h']; exact h
theorem lt_of_le_of_lt {a b c : K} (h : a ≤ b) (h' : b < c) : a < c := by
  cases h with
  | inl h => exact lt_trans _ _ _ h h'
  | inr h => rw [h]; exact h'
theorem le_trans {a b c : K} (h : a ≤ b) (h' : b ≤ c) : a ≤ c := by
  cases h with
  | inl h => exact .inl (lt_of_lt_of_le h h')
  | inr h => rw [h]; exact h'
theorem le_antisymm {a b : K} (h : a ≤ b) (h' : b ≤ a) : a = b := by
  cases h with
  | inl h => exact (not_lt_of_le h' h).elim
  | inr h => exact h
theorem sub_pos {a b : K} (h : a < b) : 0 < b - a := by
  have h1 := add_lt a b (-a) h
  have e1 : a + -a = 0 := ring_eq [a]
  have e2 : b + -a = b - a := ring_eq [a, b]
  rw [e1, e2] at h1; exact h1
theorem lt_of_sub_pos {a b : K} (h : 0 < b - a) : a < b := by
  have h1 := add_lt 0 (b - a) a h
  have e1 : 0 + a = a := ring_eq [a]
  have e2 : b - a + a = b := ring_eq [a, b]
  rw [e1, e2] at h1; exact h1
theorem sub_nonneg {a b : K} (h : a ≤ b) : 0 ≤ b - a := by
  cases h with
  | inl h => exact .inl (sub_pos h)
  | inr h => rw [h]; exact .inr (ring_eq [b])
theorem le_of_sub_nonneg {a b : K} (h : 0 ≤ b - a) : a ≤ b := by
  cases h with
  | inl h => exact .inl (lt_of_sub_pos h)
  | inr h => exact .inr (lc1 [a, b] 1 h)
theorem add_pos {a b : K} (h : 0 < a) (h' : 0 < b) : 0 < a + b := by
  have h1 := add_lt 0 a b h
  have e1 : 0 + b = b := ring_eq [b]
  rw [e1] at h1; exact lt_trans _ _ _ h' h1
theorem pos_mul {a b : K} (h : 0 < a) (h' : 0 < b) : 0 < a * b := mul_pos a b h h'
theorem add_pos_nn {a b : K} (h : 0 < a) (h' : 0 ≤ b) : 0 < a + b := by
  cases h' with
  | inl h' => exact add_pos h h'
  | inr h' => rw [← h']; have e : a + 0 = a := ring_eq [a]
              rw [e]; exact h
theorem add_nn_pos {a b : K} (h : 0 ≤ a) (h' : 0 < b) : 0 < a + b := by
  rw [CSemi.add_comm]; exact add_pos_nn h' h
theorem nn_add {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a + b := by
  cases h with
  | inl h => exact .inl (add_pos_nn h h')
  | inr h => rw [← h]; have e : 0 + b = b := ring_eq [b]
             rw [e]; exact h'
theorem nn_mul {a b : K} (h : 0 ≤ a) (h' : 0 ≤ b) : 0 ≤ a * b := by
  cases h with
  | inr h => rw [← h]; exact .inr (ring_eq [b])
  | inl h => cases h' with
    | inl h' => exact .inl (pos_mul h h')
    | inr h' => rw [← h']; exact .inr (ring_eq [a])
theorem pos_of_eq {a b : K} (h : 0 < b) (e : a = b) : 0 < a := by rw [e]; exact h
theorem nn_of_eq {a b : K} (h : 0 ≤ b) (e : a = b) : 0 ≤ a := by rw [e]; exact h
/-- `a ≤ b` because `b - a = c` and `0 ≤ c`. -/
theorem le_of_diff {a b c : K} (h : 0 ≤ c) (e : b - a = c) : a ≤ b := le_of_sub_nonneg (nn_of_eq h e)
/-- `a < b` because `b - a = c` and `0 < c`. -/
theorem lt_of_diff {a b c : K} (h : 0 < c) (e : b - a = c) : a < b := lt_of_sub_pos (pos_of_eq h e)
theorem neg_pos {a : K} (h : a < 0) : 0 < -a := pos_of_eq (sub_pos h) (ring_eq [a])
theorem neg_of_neg_pos {a : K} (h : 0 < -a) : a < 0 := lt_of_sub_pos (pos_of_eq h (ring_eq [a]))
theorem sq_pos {a : K} (h : a ≠ 0) : 0 < a * a := by
  cases lt_tri a 0 with
  | inl h1 => exact pos_of_eq (pos_mul (neg_pos h1) (neg_pos h1)) (ring_eq [a])
  | inr h1 => cases h1 with
    | inl h1 => exact absurd h1 h
    | inr h1 => exact pos_mul h1 h1
theorem sq_nn (a : K) : 0 ≤ a * a := by
  cases eq_or_ne a 0 with
  | inl h => rw [h]; exact .inr (ring_eq [])
  | inr h => exact .inl (sq_pos h)
theorem mul_eq_zero' {a b : K} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  cases eq_or_ne a 0 with
  | inl h1 => exact .inl h1
  | inr h1 => cases eq_or_ne b 0 with
    | inl h2 => exact .inr h2
    | inr h2 => exact absurd (show (a * a) * (b * b) = 0 from lc1 [a, b] (a * b) h)
                  (ne_of_pos (pos_mul (sq_pos h1) (sq_pos h2)))
theorem sq_eq_zero {a : K} (h : a * a = 0) : a = 0 := (mul_eq_zero' h).elim id id
theorem cancel {a b c : K} (hc : c ≠ 0) (h : c * a = c * b) : a = b := by
  have h0 : c * (a - b) = 0 := lc1 [a, b, c] 1 h
  cases mul_eq_zero' h0 with
  | inl h1 => exact absurd h1 hc
  | inr h1 => exact lc1 [a, b] 1 h1
theorem pos_of_mul_pos {a b : K} (ha : 0 < a) (h : 0 < a * b) : 0 < b := by
  cases lt_or_ge 0 b with
  | inl h1 => exact h1
  | inr h1 => exact (lt_irrefl (0 : K) (pos_of_eq (add_pos_nn h (nn_mul (.inl ha) (sub_nonneg h1)))
                (ring_eq [a, b]))).elim
theorem nn_of_mul_nn {a b : K} (ha : 0 < a) (h : 0 ≤ a * b) : 0 ≤ b := by
  cases lt_or_ge b 0 with
  | inr h1 => exact h1
  | inl h1 => exact (lt_irrefl (0 : K) (pos_of_eq (add_nn_pos h (pos_mul ha (sub_pos h1)))
                (ring_eq [a, b]))).elim
/-- If two nonnegative terms sum to zero, the first vanishes. -/
theorem left_zero {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) : a = 0 := by
  cases ha with
  | inr ha => exact ha.symm
  | inl ha => exact absurd h (ne_of_pos (add_pos_nn ha hb))
theorem nat_pos : ∀ n : Nat, (0 : K) < CSemi.nat (n + 1)
  | 0 => one_pos
  | n + 1 => by rw [CSemi.nat_succ]; exact add_pos (nat_pos n) one_pos
theorem nat_nn : ∀ n : Nat, (0 : K) ≤ CSemi.nat n
  | 0 => .inr rfl
  | n + 1 => .inl (nat_pos n)
/-- Positive numerals are positive. -/
theorem lit_pos (n : Nat) (h : Nat.ble 1 n = true := by decide +kernel) :
    (0 : K) < OfNat.ofNat n := by
  cases n with
  | zero => exact nomatch h
  | succ n => exact nat_pos n
/-- `a² ≤ b²` and `0 ≤ b` give `a ≤ b`. -/
theorem le_of_sq {a b : K} (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  cases lt_or_ge b a with
  | inr h1 => exact h1
  | inl h1 =>
    refine (not_lt_of_le h (lt_of_diff (add_pos_nn (pos_mul (sub_pos h1) (sub_pos h1))
      (nn_mul (nn_mul (.inl (lit_pos 2)) hb) (sub_nonneg (.inl h1)))) (ring_eq [a, b]))).elim
theorem sq_lt_sq_or {a b : K} (ha : 0 < a) (h : b * b < a * a) : 0 < a + b ∧ 0 < a - b := by
  have k : 0 < (a + b) * (a - b) := pos_of_eq (sub_pos h) (ring_eq [a, b])
  cases lt_or_ge 0 (a + b) with
  | inl h1 => exact ⟨h1, pos_of_mul_pos h1 k⟩
  | inr h1 =>
    have h2 : 0 < a - b := pos_of_eq (add_pos_nn (add_pos ha ha) (sub_nonneg h1)) (ring_eq [a, b])
    exact (not_lt_of_le h1 (pos_of_mul_pos h2 (pos_of_eq k (ring_eq [a, b])))).elim
/-- Products of strict inequalities between nonnegative numbers. -/
theorem mul_lt_mul_nn {p q r t : K} (hq : 0 ≤ q) (ht : 0 ≤ t) (h : q < p) (h' : t < r) :
    q * t < p * r :=
  lt_of_diff (add_pos_nn (pos_mul (sub_pos h) (sub_pos h'))
    (nn_add (nn_mul hq (sub_nonneg (.inl h'))) (nn_mul ht (sub_nonneg (.inl h)))))
    (ring_eq [p, q, r, t])
end Order

/-! ### `Int` is an ordered ring -/

theorem int_nonneg_ex {x : Int} (h : Int.NonNeg x) : ∃ n : Nat, x = Int.ofNat n := by
  cases h with | mk n => exact ⟨n, rfl⟩

theorem int_lt_ex {a b : Int} (h : a < b) : ∃ n : Nat, b = a + Int.ofNat (n + 1) := by
  have h : Int.NonNeg (b - (a + 1)) := h
  obtain ⟨n, hn⟩ := int_nonneg_ex h
  refine ⟨n, ?_⟩
  have e : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
  rw [e]; generalize Int.ofNat n = m at hn
  exact lc1 [a, b, m] 1 hn

theorem int_lt_of {a b : Int} {n : Nat} (h : b = a + Int.ofNat (n + 1)) : a < b := by
  show Int.NonNeg (b - (a + 1))
  have e : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
  have h2 : b - (a + 1) = Int.ofNat n := by
    rw [e] at h; generalize Int.ofNat n = m at h ⊢
    exact lc1 [a, b, m] 1 h
  rw [h2]; exact .mk n

instance instORingInt : ORing Int where
  zero_lt_one := int_lt_of (n := 0) rfl
  lt_irrefl a h := by
    obtain ⟨n, hn⟩ := int_lt_ex h
    have e : Int.ofNat (n + 1) = Int.ofNat 0 := by
      show _ = (0 : Int)
      generalize Int.ofNat (n + 1) = m at hn ⊢
      exact lc1 [a, m] (-1) hn
    exact nomatch e
  lt_trans a b c h h' := by
    obtain ⟨n, hn⟩ := int_lt_ex h
    obtain ⟨m, hm⟩ := int_lt_ex h'
    refine int_lt_of (n := n + 1 + m) ?_
    show c = a + (Int.ofNat (n + 1) + Int.ofNat (m + 1))
    generalize Int.ofNat (n + 1) = x at hn ⊢
    generalize Int.ofNat (m + 1) = y at hm ⊢
    exact lc2 [a, b, c, x, y] 1 hn 1 hm
  lt_tri a b := by
    have e : b = a + (b - a) := ring_eq [a, b]
    cases h : b - a with
    | ofNat n => cases n with
      | zero =>
        have h : b - a = 0 := h
        exact .inr (.inl (lc1 [a, b] (-1) h))
      | succ n => rw [h] at e; exact .inl (int_lt_of e)
    | negSucc n =>
      have h : b - a = -Int.ofNat (n + 1) := h
      refine .inr (.inr (int_lt_of (n := n) ?_))
      generalize Int.ofNat (n + 1) = x at h ⊢
      exact lc1 [a, b, x] (-1) h
  add_lt a b c h := by
    obtain ⟨n, hn⟩ := int_lt_ex h
    refine int_lt_of (n := n) ?_
    generalize Int.ofNat (n + 1) = x at hn ⊢
    exact lc1 [a, b, c, x] 1 hn
  mul_pos a b h h' := by
    obtain ⟨n, hn⟩ := int_lt_ex h
    obtain ⟨m, hm⟩ := int_lt_ex h'
    refine int_lt_of (n := n * (m + 1) + m) ?_
    have ha : a = Int.ofNat (n + 1) := hn.trans (CSemi.zero_add _)
    have hb : b = Int.ofNat (m + 1) := hm.trans (CSemi.zero_add _)
    rw [ha, hb]
    show Int.ofNat ((n + 1) * (m + 1)) = Int.ofNat 0 + _
    refine Eq.trans (congrArg Int.ofNat ?_) (CSemi.zero_add (K := Int) _).symm
    exact semi_eq [n, m]

theorem int_le_iff (a b : Int) : @LE.le Int instLEORing a b ↔ Int.le a b := by
  constructor
  · intro h
    show Int.NonNeg (b - a)
    cases h with
    | inl h =>
      obtain ⟨n, hn⟩ := int_lt_ex h
      have e : b - a = Int.ofNat (n + 1) := by
        generalize Int.ofNat (n + 1) = x at hn ⊢
        exact lc1 [a, b, x] 1 hn
      rw [e]; exact .mk _
    | inr h => rw [h, show b - b = Int.ofNat 0 from (ring_eq [b] : b - b = 0)]; exact .mk _
  · intro h
    have h : Int.NonNeg (b - a) := h
    obtain ⟨n, hn⟩ := int_nonneg_ex h
    cases n with
    | zero => have hn : b - a = 0 := hn
              exact .inr (lc1 [a, b] (-1) hn)
    | succ n =>
      refine .inl (int_lt_of (n := n) ?_)
      generalize Int.ofNat (n + 1) = x at hn ⊢
      exact lc1 [a, b, x] 1 hn

/-! ### Integer casts into an arbitrary commutative ring -/

/-- The canonical map `Int → K`. -/
def zc {K : Type u} [CRing K] : Int → K
  | .ofNat n => CSemi.nat n
  | .negSucc n => -CSemi.nat (n + 1)

section Cast
variable {K : Type u} [CRing K]

theorem zc_rep : ∀ {x : Int} {p n : Nat}, ZR x p n → (zc x : K) + CSemi.nat n = CSemi.nat p
  | .ofNat a, p, n, h => by
    have h : a + n = p := h
    rw [← h, nat_add]; rfl
  | .negSucc a, p, n, h => by
    have h : p + (a + 1) = n := h
    show -(CSemi.nat (a + 1) : K) + CSemi.nat n = CSemi.nat p
    rw [← h, nat_add p (a + 1)]
    generalize (CSemi.nat (a + 1) : K) = x
    generalize (CSemi.nat p : K) = y
    exact ring_eq [x, y]

theorem zc_add (x y : Int) : (zc (x + y) : K) = zc x + zc y := by
  have h := zc_rep (K := K) ((ZR.self x).add (ZR.self y))
  have hx := zc_rep (K := K) (ZR.self x)
  have hy := zc_rep (K := K) (ZR.self y)
  rw [nat_add, nat_add] at h
  generalize (zc (x + y) : K) = s at *
  generalize (zc x : K) = a at *
  generalize (zc y : K) = b at *
  generalize (CSemi.nat (zp x) : K) = p at *
  generalize (CSemi.nat (zn x) : K) = q at *
  generalize (CSemi.nat (zp y) : K) = p' at *
  generalize (CSemi.nat (zn y) : K) = q' at *
  exact lc3 [s, a, b, p, q, p', q'] 1 h (-1) hx (-1) hy

theorem zc_mul (x y : Int) : (zc (x * y) : K) = zc x * zc y := by
  have h := zc_rep (K := K) ((ZR.self x).mul (ZR.self y))
  have hx := zc_rep (K := K) (ZR.self x)
  have hy := zc_rep (K := K) (ZR.self y)
  rw [nat_add, nat_add, nat_mul, nat_mul, nat_mul, nat_mul] at h
  generalize (zc (x * y) : K) = s at *
  generalize (zc x : K) = a at *
  generalize (zc y : K) = b at *
  generalize (CSemi.nat (zp x) : K) = p at *
  generalize (CSemi.nat (zn x) : K) = q at *
  generalize (CSemi.nat (zp y) : K) = p' at *
  generalize (CSemi.nat (zn y) : K) = q' at *
  rw [← hx, ← hy] at h
  exact lc1 [s, a, b, q, q'] 1 h

theorem zc_neg (x : Int) : (zc (-x) : K) = -zc x := by
  have h := zc_rep (K := K) (ZR.self x).neg
  have hx := zc_rep (K := K) (ZR.self x)
  generalize (zc (-x) : K) = s at *
  generalize (zc x : K) = a at *
  generalize (CSemi.nat (zp x) : K) = p at *
  generalize (CSemi.nat (zn x) : K) = q at *
  exact lc2 [s, a, p, q] 1 h 1 hx

theorem zc_sub (x y : Int) : (zc (x - y) : K) = zc x - zc y := by
  show (zc (x + -y) : K) = _
  rw [zc_add, zc_neg]
  generalize (zc x : K) = a
  generalize (zc y : K) = b
  exact ring_eq [a, b]
end Cast

theorem zc_pos {K : Type u} [ORing K] {x : Int} (h : 0 < x) : (0 : K) < zc x := by
  obtain ⟨n, hn⟩ := int_lt_ex h
  rw [hn.trans (CSemi.zero_add _)]; exact nat_pos n

theorem zc_nn {K : Type u} [ORing K] {x : Int} (h : 0 ≤ x) : (0 : K) ≤ zc x := by
  cases (int_le_iff 0 x).2 h with
  | inl h => exact .inl (zc_pos h)
  | inr h => rw [← h]; exact .inr rfl

theorem zc_le {K : Type u} [ORing K] {x y : Int} (h : x ≤ y) : (zc x : K) ≤ zc y := by
  have h1 : (0 : Int) ≤ y - x := (int_le_iff _ _).1 (sub_nonneg ((int_le_iff x y).2 h))
  have h2 := zc_nn (K := K) h1
  rw [zc_sub] at h2; exact le_of_sub_nonneg h2

theorem zc_id : ∀ x : Int, (zc x : Int) = x
  | .ofNat _ => rfl
  | .negSucc _ => rfl

/-- A ring homomorphism, as a bare predicate. -/
structure IsHom {R : Type u} {K : Type v} [CRing R] [CRing K] (f : R → K) : Prop where
  add : ∀ x y, f (x + y) = f x + f y
  mul : ∀ x y, f (x * y) = f x * f y
  neg : ∀ x, f (-x) = -f x
  sub : ∀ x y, f (x - y) = f x - f y
  nat : ∀ n, f (CSemi.nat n) = CSemi.nat n

/-! ## 4. The exact number rings

* `ZSqrt5`  : `a + b √5`
* `ZPhi`    : `a + b φ`, `φ² = φ + 1`
* `Quartic` : `Z[s]/(s⁴ - 4 s² + 2)`, `s = 2 cos (π/8)`
* `Tow`     : `(a + b √5) + (c + d √5) σ`, `σ² = 10 - 2 √5`, `σ = 4 sin 36°`
-/

/-! ### `Z[√5]` -/

/-- `a + b √5`. -/
structure ZSqrt5 where
  a : Int
  b : Int

namespace ZSqrt5
theorem ext' : ∀ {x y : ZSqrt5}, x.a = y.a → x.b = y.b → x = y
  | ⟨_, _⟩, ⟨_, _⟩, rfl, rfl => rfl
instance : DecidableEq ZSqrt5 := fun x y =>
  match (inferInstance : Decidable (x.a = y.a)), (inferInstance : Decidable (x.b = y.b)) with
  | isTrue h, isTrue h' => isTrue (ext' h h')
  | isFalse h, _ => isFalse fun e => h (congrArg a e)
  | _, isFalse h => isFalse fun e => h (congrArg b e)
instance : Add ZSqrt5 := ⟨fun x y => ⟨x.a + y.a, x.b + y.b⟩⟩
instance : Mul ZSqrt5 := ⟨fun x y => ⟨x.a * y.a + 5 * (x.b * y.b), x.a * y.b + x.b * y.a⟩⟩
instance : Neg ZSqrt5 := ⟨fun x => ⟨-x.a, -x.b⟩⟩
instance : Sub ZSqrt5 := ⟨fun x y => ⟨x.a - y.a, x.b - y.b⟩⟩
/-- Numerals. -/
def ofN (n : Nat) : ZSqrt5 := ⟨CSemi.nat n, CSemi.nat 0⟩
theorem add_a (x y : ZSqrt5) : (x + y).a = x.a + y.a := rfl
theorem add_b (x y : ZSqrt5) : (x + y).b = x.b + y.b := rfl
theorem mul_a (x y : ZSqrt5) : (x * y).a = x.a * y.a + 5 * (x.b * y.b) := rfl
theorem mul_b (x y : ZSqrt5) : (x * y).b = x.a * y.b + x.b * y.a := rfl
theorem neg_a (x : ZSqrt5) : (-x).a = -x.a := rfl
theorem neg_b (x : ZSqrt5) : (-x).b = -x.b := rfl
theorem sub_a (x y : ZSqrt5) : (x - y).a = x.a - y.a := rfl
theorem sub_b (x y : ZSqrt5) : (x - y).b = x.b - y.b := rfl
theorem ofN_a (n : Nat) : (ofN n).a = CSemi.nat n := rfl
theorem ofN_b (n : Nat) : (ofN n).b = CSemi.nat 0 := rfl
/-- Componentwise reduction to `Int`. -/
macro "zs5" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine ZSqrt5.ext' ?_ ?_ <;> dsimp only [ZSqrt5.add_a, ZSqrt5.add_b, ZSqrt5.mul_a,
    ZSqrt5.mul_b, ZSqrt5.neg_a, ZSqrt5.neg_b, ZSqrt5.sub_a, ZSqrt5.sub_b, ZSqrt5.ofN_a,
    ZSqrt5.ofN_b] <;> exact ring_eq [$ls,*]))
instance instCRing : CRing ZSqrt5 where
  nat := ofN
  add_assoc x y z := by zs5 [x.a, x.b, y.a, y.b, z.a, z.b]
  add_comm x y := by zs5 [x.a, x.b, y.a, y.b]
  mul_assoc x y z := by zs5 [x.a, x.b, y.a, y.b, z.a, z.b]
  mul_comm x y := by zs5 [x.a, x.b, y.a, y.b]
  mul_add x y z := by zs5 [x.a, x.b, y.a, y.b, z.a, z.b]
  zero_add x := by zs5 [x.a, x.b]
  zero_mul x := by zs5 [x.a, x.b]
  one_mul x := by zs5 [x.a, x.b]
  nat_succ _ := rfl
  add_neg x := by zs5 [x.a, x.b]
  sub_eq x y := by zs5 [x.a, x.b, y.a, y.b]

/-- Galois conjugation `√5 ↦ -√5`. -/
def conj (x : ZSqrt5) : ZSqrt5 := ⟨x.a, -x.b⟩
theorem conj_hom : IsHom conj where
  add x y := by dsimp only [conj]; zs5 [x.a, x.b, y.a, y.b]
  mul x y := by dsimp only [conj]; zs5 [x.a, x.b, y.a, y.b]
  neg x := by dsimp only [conj]; zs5 [x.a, x.b]
  sub x y := by dsimp only [conj]; zs5 [x.a, x.b, y.a, y.b]
  nat _ := rfl
theorem conj_conj (x : ZSqrt5) : conj (conj x) = x := by dsimp only [conj]; zs5 [x.a, x.b]

/-- Exact positivity of `a + b √5`, decided by integer square comparison. -/
def Pos (z : ZSqrt5) : Prop :=
  (0 < z.a ∧ 5 * (z.b * z.b) < z.a * z.a) ∨ (0 < z.b ∧ z.a * z.a < 5 * (z.b * z.b))
instance (z : ZSqrt5) : Decidable (Pos z) :=
  inferInstanceAs (Decidable ((0 < z.a ∧ 5 * (z.b * z.b) < z.a * z.a) ∨
    (0 < z.b ∧ z.a * z.a < 5 * (z.b * z.b))))
/-- Boolean form of `Pos`. -/
def pos (z : ZSqrt5) : Bool := decide (Pos z)

/-- `√5` is irrational: Fermat descent `(a, b) ↦ (5b - 2a, a - 2b)`. -/
theorem irr_go : ∀ (n : Nat) (a b : Int), 0 < a → 0 < b → b < Int.ofNat n → a * a ≠ 5 * (b * b)
  | 0, _, _, _, hb, hn, _ => lt_asymm hb hn
  | n + 1, a, b, ha, hb, hn, e => by
    have hbb := pos_mul hb hb
    have h1 : 0 < a - 2 * b := (sq_lt_sq_or ha (lt_of_diff hbb (lc1 [a, b] 1 e))).2
    have h2 : 0 < 5 * b - 2 * a := (sq_lt_sq_or (pos_mul (lit_pos 5) hb)
      (lt_of_diff (pos_mul (lit_pos 5) hbb) (lc1 [a, b] (-4) e))).2
    have h3 : 0 < 3 * b - a := (sq_lt_sq_or (pos_mul (lit_pos 3) hb)
      (lt_of_diff (pos_mul (lit_pos 4) hbb) (lc1 [a, b] (-1) e))).2
    refine irr_go n (5 * b - 2 * a) (a - 2 * b) h2 h1 ?_ (lc1 [a, b] (-1) e)
    obtain ⟨m, hm⟩ := int_lt_ex hn
    have hm : Int.ofNat n + 1 = b + (Int.ofNat m + 1) := hm
    refine lt_of_diff (add_pos_nn h3 (nat_nn m)) ?_
    show Int.ofNat n - (a - 2 * b) = (3 * b - a) + Int.ofNat m
    generalize Int.ofNat n = x at hm ⊢
    generalize Int.ofNat m = y at hm ⊢
    exact lc1 [a, b, x, y] 1 hm

theorem irr {a b : Int} (e : a * a = 5 * (b * b)) : a = 0 ∧ b = 0 := by
  cases eq_or_ne b 0 with
  | inl hb => exact ⟨sq_eq_zero (by rw [hb] at e; exact e), hb⟩
  | inr hb =>
    have key : ∀ a b : Int, 0 < a → 0 < b → a * a ≠ 5 * (b * b) := fun a b ha hb => by
      obtain ⟨n, hn⟩ := int_lt_ex hb
      refine irr_go (n + 1 + 1) a b ha hb (int_lt_of (n := 0) ?_)
      rw [hn.trans (CSemi.zero_add _)]; rfl
    have ha : a ≠ 0 := fun h => by
      rw [h] at e; exact ne_of_pos (pos_mul (lit_pos 5) (sq_pos hb)) e.symm
    cases lt_or_ge 0 a with
    | inl h1 => cases lt_or_ge 0 b with
      | inl h2 => exact (key a b h1 h2 e).elim
      | inr h2 =>
        have h2 : 0 < -b := neg_pos (h2.elim id fun h => absurd h hb)
        exact (key a (-b) h1 h2 (lc1 [a, b] 1 e)).elim
    | inr h1 =>
      have h1 : 0 < -a := neg_pos (h1.elim id fun h => absurd h ha)
      cases lt_or_ge 0 b with
      | inl h2 => exact (key (-a) b h1 h2 (lc1 [a, b] 1 e)).elim
      | inr h2 =>
        have h2 : 0 < -b := neg_pos (h2.elim id fun h => absurd h hb)
        exact (key (-a) (-b) h1 h2 (lc1 [a, b] 1 e)).elim

theorem pos_excl {x : ZSqrt5} (h : Pos x) (h' : Pos (-x)) : False := by
  have h' : (0 < -x.a ∧ 5 * (-x.b * -x.b) < -x.a * -x.a) ∨
    (0 < -x.b ∧ -x.a * -x.a < 5 * (-x.b * -x.b)) := h'
  rw [show -x.a * -x.a = x.a * x.a from ring_eq [x.a],
    show -x.b * -x.b = x.b * x.b from ring_eq [x.b]] at h'
  cases h with
  | inl h => cases h' with
    | inl h' => exact lt_asymm h.1 (neg_of_neg_pos h'.1)
    | inr h' => exact lt_asymm h.2 h'.2
  | inr h => cases h' with
    | inl h' => exact lt_asymm h.2 h'.2
    | inr h' => exact lt_asymm h.1 (neg_of_neg_pos h'.1)

theorem pos_tri (x : ZSqrt5) : Pos x ∨ x = 0 ∨ Pos (-x) := by
  have na : -x.a * -x.a = x.a * x.a := ring_eq [x.a]
  have nb : -x.b * -x.b = x.b * x.b := ring_eq [x.b]
  cases ORing.lt_tri (x.a * x.a) (5 * (x.b * x.b)) with
  | inl h =>
    cases ORing.lt_tri 0 x.b with
    | inl hb => exact .inl (.inr ⟨hb, h⟩)
    | inr hb => cases hb with
      | inl hb => rw [← hb] at h; exact (not_lt_of_le (sq_nn x.a) h).elim
      | inr hb => exact .inr (.inr (.inr ⟨neg_pos hb, by
          show -x.a * -x.a < 5 * (-x.b * -x.b); rw [na, nb]; exact h⟩))
  | inr h => cases h with
    | inl h => exact .inr (.inl (ext' (irr h).1 (irr h).2))
    | inr h =>
      cases ORing.lt_tri 0 x.a with
      | inl ha => exact .inl (.inl ⟨ha, h⟩)
      | inr ha => cases ha with
        | inl ha =>
          rw [← ha] at h
          exact (not_lt_of_le (nn_mul (.inl (lit_pos 5)) (sq_nn x.b)) h).elim
        | inr ha => exact .inr (.inr (.inl ⟨neg_pos ha, by
            show 5 * (-x.b * -x.b) < -x.a * -x.a; rw [na, nb]; exact h⟩))

theorem pos_mul' {x y : ZSqrt5} (h : Pos x) (h' : Pos y) : Pos (x * y) := by
  obtain ⟨a, b⟩ := x
  obtain ⟨c, d⟩ := y
  show (0 < a * c + 5 * (b * d) ∧ 5 * ((a * d + b * c) * (a * d + b * c)) <
      (a * c + 5 * (b * d)) * (a * c + 5 * (b * d))) ∨
    (0 < a * d + b * c ∧ (a * c + 5 * (b * d)) * (a * c + 5 * (b * d)) <
      5 * ((a * d + b * c) * (a * d + b * c)))
  have h : (0 < a ∧ 5 * (b * b) < a * a) ∨ (0 < b ∧ a * a < 5 * (b * b)) := h
  have h' : (0 < c ∧ 5 * (d * d) < c * c) ∨ (0 < d ∧ c * c < 5 * (d * d)) := h'
  have s5 := fun (x : Int) => nn_mul (.inl (lit_pos (K := Int) 5)) (sq_nn x)
  cases h with
  | inl h => cases h' with
    | inl h' =>
      refine .inl ⟨(sq_lt_sq_or (pos_mul h.1 h'.1) (lt_of_diff
        (sub_pos (mul_lt_mul_nn (s5 b) (s5 d) h.2 h'.2)) (ring_eq [a, b, c, d]))).1, ?_⟩
      exact lt_of_diff (pos_mul (sub_pos h.2) (sub_pos h'.2)) (ring_eq [a, b, c, d])
    | inr h' =>
      have k := sub_pos (mul_lt_mul_nn (s5 b) (sq_nn c) h.2 h'.2)
      have k2 : 0 < (a * d) * (a * d) - (b * c) * (b * c) :=
        pos_of_mul_pos (lit_pos 5) (pos_of_eq k (ring_eq [a, b, c, d]))
      refine .inr ⟨(sq_lt_sq_or (pos_mul h.1 h'.1) (lt_of_sub_pos k2)).1, ?_⟩
      exact lt_of_diff (pos_mul (sub_pos h.2) (sub_pos h'.2)) (ring_eq [a, b, c, d])
  | inr h => cases h' with
    | inl h' =>
      have k := sub_pos (mul_lt_mul_nn (sq_nn a) (s5 d) h.2 h'.2)
      have k2 : 0 < (b * c) * (b * c) - (a * d) * (a * d) :=
        pos_of_mul_pos (lit_pos 5) (pos_of_eq k (ring_eq [a, b, c, d]))
      refine .inr ⟨pos_of_eq (sq_lt_sq_or (pos_mul h.1 h'.1) (lt_of_sub_pos k2)).1
        (ring_eq [a, b, c, d]), ?_⟩
      exact lt_of_diff (pos_mul (sub_pos h.2) (sub_pos h'.2)) (ring_eq [a, b, c, d])
    | inr h' =>
      refine .inl ⟨pos_of_eq (sq_lt_sq_or (pos_mul (lit_pos 5) (pos_mul h.1 h'.1)) (b := a * c) (lt_of_diff
        (sub_pos (mul_lt_mul_nn (sq_nn a) (sq_nn c) h.2 h'.2)) (ring_eq [a, b, c, d]))).1
        (ring_eq [a, b, c, d]), ?_⟩
      exact lt_of_diff (pos_mul (sub_pos h.2) (sub_pos h'.2)) (ring_eq [a, b, c, d])

/-- Two positive elements whose dominant coordinate is of the same kind have positive sum. -/
theorem pos_add_same {a b c d : Int} : (0 < a ∧ 5 * (b * b) < a * a) → (0 < c ∧ 5 * (d * d) < c * c) →
    0 < a + c ∧ 5 * ((b + d) * (b + d)) < (a + c) * (a + c) := fun h h' => by
  have s5 := fun (x : Int) => nn_mul (.inl (lit_pos (K := Int) 5)) (sq_nn x)
  have k := (sq_lt_sq_or (pos_mul h.1 h'.1) (b := 5 * (b * d)) (lt_of_diff
        (sub_pos (mul_lt_mul_nn (s5 b) (s5 d) h.2 h'.2)) (ring_eq [a, b, c, d]))).2
  exact ⟨add_pos h.1 h'.1, lt_of_diff (add_pos (add_pos k k) (add_pos (sub_pos h.2) (sub_pos h'.2)))
    (ring_eq [a, b, c, d])⟩
theorem pos_add_same' {a b c d : Int} : (0 < b ∧ a * a < 5 * (b * b)) → (0 < d ∧ c * c < 5 * (d * d)) →
    0 < b + d ∧ (a + c) * (a + c) < 5 * ((b + d) * (b + d)) := fun h h' => by
  have k := (sq_lt_sq_or (pos_mul (lit_pos 5) (pos_mul h.1 h'.1)) (b := a * c) (lt_of_diff
        (sub_pos (mul_lt_mul_nn (sq_nn a) (sq_nn c) h.2 h'.2)) (ring_eq [a, b, c, d]))).2
  exact ⟨add_pos h.1 h'.1, lt_of_diff (add_pos (add_pos k k) (add_pos (sub_pos h.2) (sub_pos h'.2)))
    (ring_eq [a, b, c, d])⟩

theorem pos_add {x y : ZSqrt5} (h : Pos x) (h' : Pos y) : Pos (x + y) := by
  cases pos_tri (x + y) with
  | inl p => exact p
  | inr p => cases p with
    | inl p =>
      have e : y = -x := lc1 [x, y] 1 p
      rw [e] at h'; exact (pos_excl h h').elim
    | inr p =>
      have e1 : x + -(x + y) = -y := ring_eq [x, y]
      have e2 : y + -(x + y) = -x := ring_eq [x, y]
      cases h with
      | inl hx => cases h' with
        | inl hy => exact .inl (pos_add_same hx hy)
        | inr hy => cases p with
          | inl p => exact (pos_excl (.inr hy) (e1 ▸ .inl (pos_add_same hx p))).elim
          | inr p => exact (pos_excl (.inl hx) (e2 ▸ .inr (pos_add_same' hy p))).elim
      | inr hx => cases h' with
        | inr hy => exact .inr (pos_add_same' hx hy)
        | inl hy => cases p with
          | inl p => exact (pos_excl (.inr hx) (e2 ▸ .inl (pos_add_same hy p))).elim
          | inr p => exact (pos_excl (.inl hy) (e1 ▸ .inr (pos_add_same' hx p))).elim

instance : LT ZSqrt5 := ⟨fun x y => Pos (y - x)⟩
instance (x y : ZSqrt5) : Decidable (x < y) := inferInstanceAs (Decidable (Pos (y - x)))
theorem zero_lt_iff_pos (x : ZSqrt5) : (0 < x) = Pos x :=
  congrArg Pos (show x - 0 = x from ring_eq [x])

/-- `Z[√5]` with its real order is an ordered ring. -/
instance instORing : ORing ZSqrt5 where
  zero_lt_one := by decide +kernel
  lt_irrefl a h := by
    have h : Pos (a - a) := h
    have e : a - a = -(a - a) := ring_eq [a]
    exact pos_excl h (e ▸ h)
  lt_trans a b c h h' := by
    have e : (b - a) + (c - b) = c - a := ring_eq [a, b, c]
    exact show Pos (c - a) from e ▸ pos_add h h'
  lt_tri a b := by
    have e : -(b - a) = a - b := ring_eq [a, b]
    cases pos_tri (b - a) with
    | inl h => exact .inl h
    | inr h => cases h with
      | inl h => exact .inr (.inl (lc1 [a, b] (-1) h))
      | inr h => exact .inr (.inr (show Pos (a - b) from e ▸ h))
  add_lt a b c h := by
    have e : b - a = (b + c) - (a + c) := ring_eq [a, b, c]
    exact show Pos ((b + c) - (a + c)) from e ▸ h
  mul_pos a b h h' := by
    have h : Pos a := zero_lt_iff_pos a ▸ h
    have h' : Pos b := zero_lt_iff_pos b ▸ h'
    exact (zero_lt_iff_pos (a * b)).symm ▸ pos_mul' h h'

/-- Evaluation at a square root `r` of `5`. -/
def ev {K : Type u} [CRing K] (r : K) (x : ZSqrt5) : K := zc x.a + zc x.b * r
theorem ev_hom {K : Type u} [CRing K] {r : K} (hr : r * r = 5) : IsHom (ev r) where
  add x y := by
    dsimp only [ev, add_a, add_b]; rw [zc_add, zc_add]
    exact ring_eq [zc x.a, zc x.b, zc y.a, zc y.b, r]
  mul x y := by
    dsimp only [ev, mul_a, mul_b]; rw [zc_add, zc_add, zc_mul, zc_mul, zc_mul, zc_mul, zc_mul,
      show (zc 5 : K) = 5 from rfl]
    exact lc1 [zc x.a, zc x.b, zc y.a, zc y.b, r] (-(zc x.b * zc y.b)) hr
  neg x := by
    dsimp only [ev, neg_a, neg_b]; rw [zc_neg, zc_neg]; exact ring_eq [zc x.a, zc x.b, r]
  sub x y := by
    dsimp only [ev, sub_a, sub_b]; rw [zc_sub, zc_sub]
    exact ring_eq [zc x.a, zc x.b, zc y.a, zc y.b, r]
  nat n := show CSemi.nat n + CSemi.nat 0 * r = CSemi.nat n by
    generalize (CSemi.nat n : K) = x; exact ring_eq [x, r]

/-- The integer sign test is sound in every ordered ring containing `√5 > 0`. -/
theorem ev_pos {K : Type u} [ORing K] {r : K} (hr : r * r = 5) (h0 : 0 < r) {x : ZSqrt5}
    (h : 0 < x) : 0 < ev r x := by
  have h : Pos x := zero_lt_iff_pos x ▸ h
  cases h with
  | inl h =>
    have k := zc_pos (K := K) (sub_pos h.2)
    rw [zc_sub, zc_mul, zc_mul, zc_mul, show (zc 5 : K) = 5 from rfl] at k
    exact (sq_lt_sq_or (zc_pos h.1) (lt_of_diff k
      (lc1 [zc x.a, zc x.b, r] (-(zc x.b * zc x.b)) hr))).1
  | inr h =>
    have k := zc_pos (K := K) (sub_pos h.2)
    rw [zc_sub, zc_mul, zc_mul, zc_mul, show (zc 5 : K) = 5 from rfl] at k
    exact pos_of_eq (sq_lt_sq_or (pos_mul (zc_pos h.1) h0) (lt_of_diff k
      (lc1 [zc x.a, zc x.b, r] (zc x.b * zc x.b) hr))).1 (CSemi.add_comm _ _)
end ZSqrt5

/-! ### `ZPhi` -/

/-- `a + b φ` with `φ² = φ + 1`. -/
structure ZPhi where
  a : Int
  b : Int

namespace ZPhi
theorem ext' : ∀ {x y : ZPhi}, x.a = y.a → x.b = y.b → x = y
  | ⟨_, _⟩, ⟨_, _⟩, rfl, rfl => rfl
instance : DecidableEq ZPhi := fun x y =>
  match (inferInstance : Decidable (x.a = y.a)), (inferInstance : Decidable (x.b = y.b)) with
  | isTrue h0, isTrue h1 => isTrue (ext' h0 h1)
  | isFalse h, _ => isFalse fun e => h (congrArg a e)
  | _, isFalse h => isFalse fun e => h (congrArg b e)
instance : Add ZPhi := ⟨fun x y => ⟨x.a + y.a, x.b + y.b⟩⟩
instance : Mul ZPhi := ⟨fun x y => ⟨x.a * y.a + x.b * y.b,
  x.a * y.b + x.b * y.a + x.b * y.b⟩⟩
instance : Neg ZPhi := ⟨fun x => ⟨-x.a, -x.b⟩⟩
instance : Sub ZPhi := ⟨fun x y => ⟨x.a - y.a, x.b - y.b⟩⟩
/-- Numerals. -/
def ofN (n : Nat) : ZPhi := ⟨CSemi.nat n, CSemi.nat 0⟩
theorem add_a (x y : ZPhi) : (x + y).a = x.a + y.a := rfl
theorem add_b (x y : ZPhi) : (x + y).b = x.b + y.b := rfl
theorem mul_a (x y : ZPhi) : (x * y).a = x.a * y.a + x.b * y.b := rfl
theorem mul_b (x y : ZPhi) : (x * y).b = x.a * y.b + x.b * y.a + x.b * y.b := rfl
theorem neg_a (x : ZPhi) : (-x).a = -x.a := rfl
theorem neg_b (x : ZPhi) : (-x).b = -x.b := rfl
theorem sub_a (x y : ZPhi) : (x - y).a = x.a - y.a := rfl
theorem sub_b (x y : ZPhi) : (x - y).b = x.b - y.b := rfl
theorem ofN_a (n : Nat) : (ofN n).a = CSemi.nat n := rfl
theorem ofN_b (n : Nat) : (ofN n).b = CSemi.nat 0 := rfl
/-- Componentwise reduction to `Int`. -/
macro "zph" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine ZPhi.ext' ?_ ?_ <;> dsimp only [ZPhi.add_a, ZPhi.add_b, ZPhi.mul_a, ZPhi.mul_b, ZPhi.neg_a, ZPhi.neg_b, ZPhi.sub_a, ZPhi.sub_b, ZPhi.ofN_a, ZPhi.ofN_b] <;> exact ring_eq [$ls,*]))
instance instCRing : CRing ZPhi where
  nat := ofN
  add_assoc x y z := by zph [x.a, x.b, y.a, y.b, z.a, z.b]
  add_comm x y := by zph [x.a, x.b, y.a, y.b]
  mul_assoc x y z := by zph [x.a, x.b, y.a, y.b, z.a, z.b]
  mul_comm x y := by zph [x.a, x.b, y.a, y.b]
  mul_add x y z := by zph [x.a, x.b, y.a, y.b, z.a, z.b]
  zero_add x := by zph [x.a, x.b]
  zero_mul x := by zph [x.a, x.b]
  one_mul x := by zph [x.a, x.b]
  nat_succ _ := rfl
  add_neg x := by zph [x.a, x.b]
  sub_eq x y := by zph [x.a, x.b, y.a, y.b]

/-- The golden ratio. -/
def phi : ZPhi := ⟨0, 1⟩
theorem phi_sq : phi * phi = phi + 1 := by decide +kernel
/-- Galois conjugation `φ ↦ 1 - φ`. -/
def conj (x : ZPhi) : ZPhi := ⟨x.a + x.b, -x.b⟩
theorem conj_phi : conj phi = 1 - phi := by decide +kernel
theorem conj_hom : IsHom conj where
  add x y := by dsimp only [conj]; zph [x.a, x.b, y.a, y.b]
  mul x y := by dsimp only [conj]; zph [x.a, x.b, y.a, y.b]
  neg x := by dsimp only [conj]; zph [x.a, x.b]
  sub x y := by dsimp only [conj]; zph [x.a, x.b, y.a, y.b]
  nat n := by
    show (⟨CSemi.nat n + CSemi.nat 0, -CSemi.nat 0⟩ : ZPhi) = ⟨CSemi.nat n, CSemi.nat 0⟩
    refine ext' ?_ rfl
    show (CSemi.nat n + CSemi.nat 0 : Int) = CSemi.nat n
    generalize (CSemi.nat n : Int) = x; exact ring_eq [x]
theorem conj_conj (x : ZPhi) : conj (conj x) = x := by dsimp only [conj]; zph [x.a, x.b]

/-- `2 (a + b φ) = (2a + b) + b √5`. -/
def dbl (x : ZPhi) : ZSqrt5 := ⟨2 * x.a + x.b, x.b⟩
theorem dbl_add (x y : ZPhi) : dbl (x + y) = dbl x + dbl y := by
  dsimp only [dbl]; refine ZSqrt5.ext' ?_ rfl
  dsimp only [ZSqrt5.add_a, add_a, add_b]; exact ring_eq [x.a, x.b, y.a, y.b]
theorem dbl_neg (x : ZPhi) : dbl (-x) = -dbl x := by
  dsimp only [dbl]; refine ZSqrt5.ext' ?_ rfl
  dsimp only [ZSqrt5.neg_a, neg_a, neg_b]; exact ring_eq [x.a, x.b]
theorem dbl_sub (x y : ZPhi) : dbl (x - y) = dbl x - dbl y := by
  dsimp only [dbl]; refine ZSqrt5.ext' ?_ rfl
  dsimp only [ZSqrt5.sub_a, sub_a, sub_b]; exact ring_eq [x.a, x.b, y.a, y.b]
theorem dbl_mul (x y : ZPhi) : dbl x * dbl y = dbl (x * y) + dbl (x * y) := by
  dsimp only [dbl]
  refine ZSqrt5.ext' ?_ ?_ <;> dsimp only [ZSqrt5.mul_a, ZSqrt5.mul_b, ZSqrt5.add_a, ZSqrt5.add_b,
    mul_a, mul_b] <;> exact ring_eq [x.a, x.b, y.a, y.b]
theorem dbl_inj {x y : ZPhi} (h : dbl x = dbl y) : x = y := by
  have hb : x.b = y.b := congrArg ZSqrt5.b h
  have ha : 2 * x.a + x.b = 2 * y.a + y.b := congrArg ZSqrt5.a h
  exact ext' (cancel (ne_of_pos (lit_pos 2))
    (show 2 * x.a = 2 * y.a from lc2 [x.a, x.b, y.a, y.b] 1 ha (-1) hb)) hb

/-- Exact positivity of `a + b φ`, decided over `Int`. -/
def Pos (z : ZPhi) : Prop := ZSqrt5.Pos (dbl z)
instance (z : ZPhi) : Decidable (Pos z) := inferInstanceAs (Decidable (ZSqrt5.Pos (dbl z)))
/-- Boolean form of `Pos`. -/
def pos (z : ZPhi) : Bool := decide (Pos z)
instance : LT ZPhi := ⟨fun x y => Pos (y - x)⟩
instance (x y : ZPhi) : Decidable (x < y) := inferInstanceAs (Decidable (Pos (y - x)))
theorem lt_iff_dbl (x y : ZPhi) : (x < y) = (dbl x < dbl y) := congrArg ZSqrt5.Pos (dbl_sub y x)

/-- `Z[φ]` with its real order is an ordered ring. -/
instance instORing : ORing ZPhi where
  zero_lt_one := by decide +kernel
  lt_irrefl a h := ORing.lt_irrefl (dbl a) (lt_iff_dbl a a ▸ h)
  lt_trans a b c h h' := (lt_iff_dbl a c).symm ▸
    ORing.lt_trans _ _ _ (lt_iff_dbl a b ▸ h) (lt_iff_dbl b c ▸ h')
  lt_tri a b := by
    cases ORing.lt_tri (dbl a) (dbl b) with
    | inl h => exact .inl ((lt_iff_dbl a b).symm ▸ h)
    | inr h => cases h with
      | inl h => exact .inr (.inl (dbl_inj h))
      | inr h => exact .inr (.inr ((lt_iff_dbl b a).symm ▸ h))
  add_lt a b c h := by
    rw [lt_iff_dbl, dbl_add, dbl_add]; exact ORing.add_lt _ _ _ (lt_iff_dbl a b ▸ h)
  mul_pos a b h h' := by
    have h1 : 0 < dbl a := (lt_iff_dbl 0 a) ▸ h
    have h2 : 0 < dbl b := (lt_iff_dbl 0 b) ▸ h'
    have h3 := pos_mul h1 h2
    rw [dbl_mul] at h3
    have h4 : 0 < dbl (a * b) := pos_of_mul_pos (lit_pos 2) (pos_of_eq h3 (by
      generalize dbl (a * b) = x; exact ring_eq [x]))
    exact (lt_iff_dbl 0 (a * b)).symm ▸ h4

/-- Evaluation at an element `p` with `p² = p + 1`. -/
def ev {K : Type u} [CRing K] (p : K) (x : ZPhi) : K := zc x.a + zc x.b * p
theorem ev_hom {K : Type u} [CRing K] {p : K} (hp : p * p = p + 1) : IsHom (ev p) where
  add x y := by
    dsimp only [ev, add_a, add_b]; rw [zc_add, zc_add]
    exact ring_eq [zc x.a, zc x.b, zc y.a, zc y.b, p]
  mul x y := by
    dsimp only [ev, mul_a, mul_b]
    rw [zc_add, zc_add, zc_add, zc_mul, zc_mul, zc_mul, zc_mul]
    exact lc1 [zc x.a, zc x.b, zc y.a, zc y.b, p] (-(zc x.b * zc y.b)) hp
  neg x := by
    dsimp only [ev, neg_a, neg_b]; rw [zc_neg, zc_neg]; exact ring_eq [zc x.a, zc x.b, p]
  sub x y := by
    dsimp only [ev, sub_a, sub_b]; rw [zc_sub, zc_sub]
    exact ring_eq [zc x.a, zc x.b, zc y.a, zc y.b, p]
  nat n := show CSemi.nat n + CSemi.nat 0 * p = CSemi.nat n by
    generalize (CSemi.nat n : K) = x; exact ring_eq [x, p]
theorem ev_phi {K : Type u} [CRing K] (p : K) : ev p phi = p := by
  show CSemi.nat 0 + CSemi.nat 1 * p = p
  exact ring_eq [p]

/-- The integer sign test is sound in every ordered ring containing the golden ratio. -/
theorem ev_pos {K : Type u} [ORing K] {p : K} (hp : p * p = p + 1) (h0 : 0 < p) {x : ZPhi}
    (h : 0 < x) : 0 < ev p x := by
  have h1 : 0 < p * (p - 1) := pos_of_eq one_pos (lc1 [p] 1 hp)
  have h2 : 0 < 2 * p - 1 := pos_of_eq (add_pos h0 (pos_of_mul_pos h0 h1)) (ring_eq [p])
  have h3 := ZSqrt5.ev_pos (r := 2 * p - 1) (lc1 [p] 4 hp) h2
    (show 0 < dbl x from (lt_iff_dbl 0 x) ▸ h)
  refine pos_of_mul_pos (lit_pos 2) (pos_of_eq h3 ?_)
  dsimp only [ev, ZSqrt5.ev, dbl]
  rw [zc_add, zc_mul, show (zc 2 : K) = 2 from rfl]
  exact ring_eq [zc x.a, zc x.b, p]
/-- `Z[φ]` evaluated in itself is the identity, so the hypotheses of `ev_pos` are satisfiable. -/
theorem ev_self (x : ZPhi) : ev phi x = x := by
  have e : ∀ n : Int, (zc n : ZPhi) = ⟨n, 0⟩ := fun n => by cases n <;> rfl
  dsimp only [ev]; rw [e, e]
  refine ext' ?_ ?_
  · show x.a + (x.b * 0 + 0 * 1) = x.a
    exact ring_eq [x.a, x.b]
  · show 0 + (x.b * 1 + 0 * 0 + 0 * 1) = x.b
    exact ring_eq [x.a, x.b]
theorem phi_pos : (0 : ZPhi) < phi := by decide +kernel
end ZPhi

/-! ### `Quartic` -/

/-- `c0 + c1 s + c2 s² + c3 s³` with `s⁴ = 4 s² - 2`; `s = 2 cos (π/8)`. -/
structure Quartic where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int

namespace Quartic
theorem ext' : ∀ {x y : Quartic}, x.c0 = y.c0 → x.c1 = y.c1 → x.c2 = y.c2 → x.c3 = y.c3 → x = y
  | ⟨_, _, _, _⟩, ⟨_, _, _, _⟩, rfl, rfl, rfl, rfl => rfl
instance : DecidableEq Quartic := fun x y =>
  match (inferInstance : Decidable (x.c0 = y.c0)), (inferInstance : Decidable (x.c1 = y.c1)), (inferInstance : Decidable (x.c2 = y.c2)), (inferInstance : Decidable (x.c3 = y.c3)) with
  | isTrue h0, isTrue h1, isTrue h2, isTrue h3 => isTrue (ext' h0 h1 h2 h3)
  | isFalse h, _, _, _ => isFalse fun e => h (congrArg c0 e)
  | _, isFalse h, _, _ => isFalse fun e => h (congrArg c1 e)
  | _, _, isFalse h, _ => isFalse fun e => h (congrArg c2 e)
  | _, _, _, isFalse h => isFalse fun e => h (congrArg c3 e)
instance : Add Quartic := ⟨fun x y => ⟨x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c3 + y.c3⟩⟩
instance : Mul Quartic := ⟨fun x y => ⟨x.c0 * y.c0 - 2 * (x.c1 * y.c3 + x.c2 * y.c2 + x.c3 * y.c1) - 8 * (x.c3 * y.c3),
  x.c0 * y.c1 + x.c1 * y.c0 - 2 * (x.c2 * y.c3 + x.c3 * y.c2),
  x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0 + 4 * (x.c1 * y.c3 + x.c2 * y.c2 + x.c3 * y.c1) + 14 * (x.c3 * y.c3),
  x.c0 * y.c3 + x.c1 * y.c2 + x.c2 * y.c1 + x.c3 * y.c0 + 4 * (x.c2 * y.c3 + x.c3 * y.c2)⟩⟩
instance : Neg Quartic := ⟨fun x => ⟨-x.c0, -x.c1, -x.c2, -x.c3⟩⟩
instance : Sub Quartic := ⟨fun x y => ⟨x.c0 - y.c0, x.c1 - y.c1, x.c2 - y.c2, x.c3 - y.c3⟩⟩
/-- Numerals. -/
def ofN (n : Nat) : Quartic := ⟨CSemi.nat n, CSemi.nat 0, CSemi.nat 0, CSemi.nat 0⟩
theorem add_c0 (x y : Quartic) : (x + y).c0 = x.c0 + y.c0 := rfl
theorem add_c1 (x y : Quartic) : (x + y).c1 = x.c1 + y.c1 := rfl
theorem add_c2 (x y : Quartic) : (x + y).c2 = x.c2 + y.c2 := rfl
theorem add_c3 (x y : Quartic) : (x + y).c3 = x.c3 + y.c3 := rfl
theorem mul_c0 (x y : Quartic) : (x * y).c0 = x.c0 * y.c0 - 2 * (x.c1 * y.c3 + x.c2 * y.c2 + x.c3 * y.c1) - 8 * (x.c3 * y.c3) := rfl
theorem mul_c1 (x y : Quartic) : (x * y).c1 = x.c0 * y.c1 + x.c1 * y.c0 - 2 * (x.c2 * y.c3 + x.c3 * y.c2) := rfl
theorem mul_c2 (x y : Quartic) : (x * y).c2 = x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0 + 4 * (x.c1 * y.c3 + x.c2 * y.c2 + x.c3 * y.c1) + 14 * (x.c3 * y.c3) := rfl
theorem mul_c3 (x y : Quartic) : (x * y).c3 = x.c0 * y.c3 + x.c1 * y.c2 + x.c2 * y.c1 + x.c3 * y.c0 + 4 * (x.c2 * y.c3 + x.c3 * y.c2) := rfl
theorem neg_c0 (x : Quartic) : (-x).c0 = -x.c0 := rfl
theorem neg_c1 (x : Quartic) : (-x).c1 = -x.c1 := rfl
theorem neg_c2 (x : Quartic) : (-x).c2 = -x.c2 := rfl
theorem neg_c3 (x : Quartic) : (-x).c3 = -x.c3 := rfl
theorem sub_c0 (x y : Quartic) : (x - y).c0 = x.c0 - y.c0 := rfl
theorem sub_c1 (x y : Quartic) : (x - y).c1 = x.c1 - y.c1 := rfl
theorem sub_c2 (x y : Quartic) : (x - y).c2 = x.c2 - y.c2 := rfl
theorem sub_c3 (x y : Quartic) : (x - y).c3 = x.c3 - y.c3 := rfl
theorem ofN_c0 (n : Nat) : (ofN n).c0 = CSemi.nat n := rfl
theorem ofN_c1 (n : Nat) : (ofN n).c1 = CSemi.nat 0 := rfl
theorem ofN_c2 (n : Nat) : (ofN n).c2 = CSemi.nat 0 := rfl
theorem ofN_c3 (n : Nat) : (ofN n).c3 = CSemi.nat 0 := rfl
/-- Componentwise reduction to `Int`. -/
macro "qtc" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine Quartic.ext' ?_ ?_ ?_ ?_ <;> dsimp only [Quartic.add_c0, Quartic.add_c1, Quartic.add_c2, Quartic.add_c3, Quartic.mul_c0, Quartic.mul_c1, Quartic.mul_c2, Quartic.mul_c3, Quartic.neg_c0, Quartic.neg_c1, Quartic.neg_c2, Quartic.neg_c3, Quartic.sub_c0, Quartic.sub_c1, Quartic.sub_c2, Quartic.sub_c3, Quartic.ofN_c0, Quartic.ofN_c1, Quartic.ofN_c2, Quartic.ofN_c3] <;> exact ring_eq [$ls,*]))
instance instCRing : CRing Quartic where
  nat := ofN
  add_assoc x y z := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3, z.c0, z.c1, z.c2, z.c3]
  add_comm x y := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3]
  mul_assoc x y z := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3, z.c0, z.c1, z.c2, z.c3]
  mul_comm x y := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3]
  mul_add x y z := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3, z.c0, z.c1, z.c2, z.c3]
  zero_add x := by qtc [x.c0, x.c1, x.c2, x.c3]
  zero_mul x := by qtc [x.c0, x.c1, x.c2, x.c3]
  one_mul x := by qtc [x.c0, x.c1, x.c2, x.c3]
  nat_succ _ := rfl
  add_neg x := by qtc [x.c0, x.c1, x.c2, x.c3]
  sub_eq x y := by qtc [x.c0, x.c1, x.c2, x.c3, y.c0, y.c1, y.c2, y.c3]

/-- The generator `s = 2 cos (π/8) = √(2 + √2)`. -/
def s : Quartic := ⟨0, 1, 0, 0⟩
/-- `t = s³ - 3 s = 2 sin (π/8) = √(2 - √2)`. -/
def t : Quartic := ⟨0, -3, 0, 1⟩
theorem s_minpoly : s * s * s * s - 4 * (s * s) + 2 = 0 := by decide +kernel
theorem t_eq : t = s * s * s - 3 * s := by decide +kernel
/-- `√2 = s² - 2`. -/
theorem sqrt2_sq : (s * s - 2) * (s * s - 2) = 2 := by decide +kernel
theorem t_sq : t * t = 2 - (s * s - 2) := by decide +kernel
theorem s_sq_add_t_sq : s * s + t * t = 4 := by decide +kernel
/-- Evaluation at a root `z` of `X⁴ - 4X² + 2`. -/
def ev {K : Type u} [CRing K] (z : K) (x : Quartic) : K :=
  zc x.c0 + zc x.c1 * z + zc x.c2 * (z * z) + zc x.c3 * (z * z * z)
end Quartic

/-! ### `Tow` -/

/-- `(a + b √5) + (c + d √5) σ` with `σ² = 10 - 2 √5`; `σ = 4 sin 36°`. -/
structure Tow where
  a : Int
  b : Int
  c : Int
  d : Int

namespace Tow
theorem ext' : ∀ {x y : Tow}, x.a = y.a → x.b = y.b → x.c = y.c → x.d = y.d → x = y
  | ⟨_, _, _, _⟩, ⟨_, _, _, _⟩, rfl, rfl, rfl, rfl => rfl
instance : DecidableEq Tow := fun x y =>
  match (inferInstance : Decidable (x.a = y.a)), (inferInstance : Decidable (x.b = y.b)), (inferInstance : Decidable (x.c = y.c)), (inferInstance : Decidable (x.d = y.d)) with
  | isTrue h0, isTrue h1, isTrue h2, isTrue h3 => isTrue (ext' h0 h1 h2 h3)
  | isFalse h, _, _, _ => isFalse fun e => h (congrArg a e)
  | _, isFalse h, _, _ => isFalse fun e => h (congrArg b e)
  | _, _, isFalse h, _ => isFalse fun e => h (congrArg c e)
  | _, _, _, isFalse h => isFalse fun e => h (congrArg d e)
instance : Add Tow := ⟨fun x y => ⟨x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d⟩⟩
instance : Mul Tow := ⟨fun x y => ⟨x.a * y.a + 5 * (x.b * y.b) + 10 * (x.c * y.c + 5 * (x.d * y.d)) - 10 * (x.c * y.d + x.d * y.c),
  x.a * y.b + x.b * y.a + 10 * (x.c * y.d + x.d * y.c) - 2 * (x.c * y.c + 5 * (x.d * y.d)),
  x.a * y.c + 5 * (x.b * y.d) + (x.c * y.a + 5 * (x.d * y.b)),
  x.a * y.d + x.b * y.c + (x.c * y.b + x.d * y.a)⟩⟩
instance : Neg Tow := ⟨fun x => ⟨-x.a, -x.b, -x.c, -x.d⟩⟩
instance : Sub Tow := ⟨fun x y => ⟨x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d⟩⟩
/-- Numerals. -/
def ofN (n : Nat) : Tow := ⟨CSemi.nat n, CSemi.nat 0, CSemi.nat 0, CSemi.nat 0⟩
theorem add_a (x y : Tow) : (x + y).a = x.a + y.a := rfl
theorem add_b (x y : Tow) : (x + y).b = x.b + y.b := rfl
theorem add_c (x y : Tow) : (x + y).c = x.c + y.c := rfl
theorem add_d (x y : Tow) : (x + y).d = x.d + y.d := rfl
theorem mul_a (x y : Tow) : (x * y).a = x.a * y.a + 5 * (x.b * y.b) + 10 * (x.c * y.c + 5 * (x.d * y.d)) - 10 * (x.c * y.d + x.d * y.c) := rfl
theorem mul_b (x y : Tow) : (x * y).b = x.a * y.b + x.b * y.a + 10 * (x.c * y.d + x.d * y.c) - 2 * (x.c * y.c + 5 * (x.d * y.d)) := rfl
theorem mul_c (x y : Tow) : (x * y).c = x.a * y.c + 5 * (x.b * y.d) + (x.c * y.a + 5 * (x.d * y.b)) := rfl
theorem mul_d (x y : Tow) : (x * y).d = x.a * y.d + x.b * y.c + (x.c * y.b + x.d * y.a) := rfl
theorem neg_a (x : Tow) : (-x).a = -x.a := rfl
theorem neg_b (x : Tow) : (-x).b = -x.b := rfl
theorem neg_c (x : Tow) : (-x).c = -x.c := rfl
theorem neg_d (x : Tow) : (-x).d = -x.d := rfl
theorem sub_a (x y : Tow) : (x - y).a = x.a - y.a := rfl
theorem sub_b (x y : Tow) : (x - y).b = x.b - y.b := rfl
theorem sub_c (x y : Tow) : (x - y).c = x.c - y.c := rfl
theorem sub_d (x y : Tow) : (x - y).d = x.d - y.d := rfl
theorem ofN_a (n : Nat) : (ofN n).a = CSemi.nat n := rfl
theorem ofN_b (n : Nat) : (ofN n).b = CSemi.nat 0 := rfl
theorem ofN_c (n : Nat) : (ofN n).c = CSemi.nat 0 := rfl
theorem ofN_d (n : Nat) : (ofN n).d = CSemi.nat 0 := rfl
/-- Componentwise reduction to `Int`. -/
macro "twr" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine Tow.ext' ?_ ?_ ?_ ?_ <;> dsimp only [Tow.add_a, Tow.add_b, Tow.add_c, Tow.add_d, Tow.mul_a, Tow.mul_b, Tow.mul_c, Tow.mul_d, Tow.neg_a, Tow.neg_b, Tow.neg_c, Tow.neg_d, Tow.sub_a, Tow.sub_b, Tow.sub_c, Tow.sub_d, Tow.ofN_a, Tow.ofN_b, Tow.ofN_c, Tow.ofN_d] <;> exact ring_eq [$ls,*]))
instance instCRing : CRing Tow where
  nat := ofN
  add_assoc x y z := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d, z.a, z.b, z.c, z.d]
  add_comm x y := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d]
  mul_assoc x y z := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d, z.a, z.b, z.c, z.d]
  mul_comm x y := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d]
  mul_add x y z := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d, z.a, z.b, z.c, z.d]
  zero_add x := by twr [x.a, x.b, x.c, x.d]
  zero_mul x := by twr [x.a, x.b, x.c, x.d]
  one_mul x := by twr [x.a, x.b, x.c, x.d]
  nat_succ _ := rfl
  add_neg x := by twr [x.a, x.b, x.c, x.d]
  sub_eq x y := by twr [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d]

/-- The two `Z[√5]` coordinates. -/
def re (x : Tow) : ZSqrt5 := ⟨x.a, x.b⟩
/-- Coefficient of `σ`. -/
def im (x : Tow) : ZSqrt5 := ⟨x.c, x.d⟩
/-- `σ² = 10 - 2 √5` in `Z[√5]`. -/
def sig2 : ZSqrt5 := ⟨10, -2⟩
/-- Exact positivity of `x + y σ`, decided by comparing squares in `Z[√5]`. -/
def Pos (z : Tow) : Prop :=
  (0 < z.re ∧ z.im * z.im * sig2 < z.re * z.re) ∨ (0 < z.im ∧ z.re * z.re < z.im * z.im * sig2)
instance (z : Tow) : Decidable (Pos z) :=
  inferInstanceAs (Decidable ((0 < z.re ∧ z.im * z.im * sig2 < z.re * z.re) ∨
    (0 < z.im ∧ z.re * z.re < z.im * z.im * sig2)))
/-- Evaluation at `r = √5`, `w = σ`. -/
def ev {K : Type u} [CRing K] (r w : K) (x : Tow) : K := ZSqrt5.ev r x.re + ZSqrt5.ev r x.im * w
theorem ev_sig2 {K : Type u} [CRing K] (r : K) : ZSqrt5.ev r sig2 = 10 - 2 * r := by
  show CSemi.nat 10 + -CSemi.nat 2 * r = 10 - 2 * r
  exact ring_eq [r]
theorem mul_re (x y : Tow) : (x * y).re = x.re * y.re + x.im * y.im * sig2 := by
  refine ZSqrt5.ext' ?_ ?_ <;> dsimp only [re, im, sig2, ZSqrt5.mul_a, ZSqrt5.mul_b, ZSqrt5.add_a,
    ZSqrt5.add_b, mul_a, mul_b] <;>
    exact ring_eq [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d]
theorem mul_im (x y : Tow) : (x * y).im = x.re * y.im + x.im * y.re := by
  refine ZSqrt5.ext' ?_ ?_ <;> dsimp only [re, im, ZSqrt5.mul_a, ZSqrt5.mul_b, ZSqrt5.add_a,
    ZSqrt5.add_b, mul_c, mul_d] <;>
    exact ring_eq [x.a, x.b, x.c, x.d, y.a, y.b, y.c, y.d]
theorem ev_hom {K : Type u} [CRing K] {r w : K} (hr : r * r = 5) (hw : w * w = 10 - 2 * r) :
    IsHom (ev r w) := by
  have H := ZSqrt5.ev_hom hr
  refine ⟨fun x y => ?_, fun x y => ?_, fun x => ?_, fun x y => ?_, fun n => ?_⟩
  · show ZSqrt5.ev r (x.re + y.re) + ZSqrt5.ev r (x.im + y.im) * w = _
    rw [H.add, H.add]; dsimp only [ev]
    exact ring_eq [ZSqrt5.ev r x.re, ZSqrt5.ev r x.im, ZSqrt5.ev r y.re, ZSqrt5.ev r y.im, w]
  · dsimp only [ev]
    rw [mul_re, mul_im, H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, ev_sig2]
    exact lc1 [ZSqrt5.ev r x.re, ZSqrt5.ev r x.im, ZSqrt5.ev r y.re, ZSqrt5.ev r y.im, w, r]
      (-(ZSqrt5.ev r x.im * ZSqrt5.ev r y.im)) hw
  · show ZSqrt5.ev r (-x.re) + ZSqrt5.ev r (-x.im) * w = _
    rw [H.neg, H.neg]; dsimp only [ev]
    exact ring_eq [ZSqrt5.ev r x.re, ZSqrt5.ev r x.im, w]
  · show ZSqrt5.ev r (x.re - y.re) + ZSqrt5.ev r (x.im - y.im) * w = _
    rw [H.sub, H.sub]; dsimp only [ev]
    exact ring_eq [ZSqrt5.ev r x.re, ZSqrt5.ev r x.im, ZSqrt5.ev r y.re, ZSqrt5.ev r y.im, w]
  · show ZSqrt5.ev r (CSemi.nat n) + ZSqrt5.ev r (CSemi.nat 0) * w = _
    rw [H.nat, H.nat]; generalize (CSemi.nat n : K) = x; exact ring_eq [x, w]

/-- The sign test is sound in every ordered ring containing `√5 > 0` and `σ > 0`. -/
theorem ev_pos {K : Type u} [ORing K] {r w : K} (hr : r * r = 5) (h0 : 0 < r)
    (hw : w * w = 10 - 2 * r) (hw0 : 0 < w) {z : Tow} (h : Pos z) : 0 < ev r w z := by
  have H := ZSqrt5.ev_hom hr
  cases h with
  | inl h =>
    have k := ZSqrt5.ev_pos hr h0 (sub_pos h.2)
    rw [H.sub, H.mul, H.mul, H.mul, ev_sig2] at k
    exact (sq_lt_sq_or (ZSqrt5.ev_pos hr h0 h.1) (lt_of_diff k
      (lc1 [ZSqrt5.ev r z.re, ZSqrt5.ev r z.im, w, r]
        (-(ZSqrt5.ev r z.im * ZSqrt5.ev r z.im)) hw))).1
  | inr h =>
    have k := ZSqrt5.ev_pos hr h0 (sub_pos h.2)
    rw [H.sub, H.mul, H.mul, H.mul, ev_sig2] at k
    exact pos_of_eq (sq_lt_sq_or (pos_mul (ZSqrt5.ev_pos hr h0 h.1) hw0) (lt_of_diff k
      (lc1 [ZSqrt5.ev r z.re, ZSqrt5.ev r z.im, w, r]
        (ZSqrt5.ev r z.im * ZSqrt5.ev r z.im) hw))).1 (CSemi.add_comm _ _)
end Tow

/-! ## 5. Vectors, `3 × 3` matrices and quaternions over a commutative ring -/

/-- Vectors of length three. -/
structure V3 (K : Type u) where
  x : K
  y : K
  z : K
/-- `3 × 3` matrices. -/
structure Mat3 (K : Type u) where
  a11 : K
  a12 : K
  a13 : K
  a21 : K
  a22 : K
  a23 : K
  a31 : K
  a32 : K
  a33 : K
/-- Quaternions `w + x i + y j + z k`. -/
structure Quat (K : Type u) where
  w : K
  x : K
  y : K
  z : K

namespace V3
variable {K : Type u}
theorem ext' : ∀ {u v : V3 K}, u.x = v.x → u.y = v.y → u.z = v.z → u = v
  | ⟨_, _, _⟩, ⟨_, _, _⟩, rfl, rfl, rfl => rfl
instance [DecidableEq K] : DecidableEq (V3 K) := fun u v =>
  match (inferInstance : Decidable (u.x = v.x)), (inferInstance : Decidable (u.y = v.y)),
    (inferInstance : Decidable (u.z = v.z)) with
  | isTrue h, isTrue h', isTrue h'' => isTrue (ext' h h' h'')
  | isFalse h, _, _ => isFalse fun e => h (congrArg x e)
  | _, isFalse h, _ => isFalse fun e => h (congrArg y e)
  | _, _, isFalse h => isFalse fun e => h (congrArg z e)
variable [CRing K]
/-- Zero vector. -/
def zero : V3 K := ⟨0, 0, 0⟩
/-- Sum. -/
def add (u v : V3 K) : V3 K := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
/-- Difference. -/
def sub (u v : V3 K) : V3 K := ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩
/-- Negation. -/
def neg (u : V3 K) : V3 K := ⟨-u.x, -u.y, -u.z⟩
/-- Scalar multiple. -/
def smul (c : K) (u : V3 K) : V3 K := ⟨c * u.x, c * u.y, c * u.z⟩
/-- Dot product. -/
def dot (u v : V3 K) : K := u.x * v.x + u.y * v.y + u.z * v.z
/-- Squared Euclidean length. -/
def nsq (u : V3 K) : K := dot u u
/-- Cross product. -/
def cross (u v : V3 K) : V3 K :=
  ⟨u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x⟩
end V3

namespace Mat3
variable {K : Type u}
theorem ext' : ∀ {A B : Mat3 K}, A.a11 = B.a11 → A.a12 = B.a12 → A.a13 = B.a13 →
    A.a21 = B.a21 → A.a22 = B.a22 → A.a23 = B.a23 → A.a31 = B.a31 → A.a32 = B.a32 →
    A.a33 = B.a33 → A = B
  | ⟨_, _, _, _, _, _, _, _, _⟩, ⟨_, _, _, _, _, _, _, _, _⟩,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl => rfl
/-- First row. -/
def row1 (A : Mat3 K) : V3 K := ⟨A.a11, A.a12, A.a13⟩
/-- Second row. -/
def row2 (A : Mat3 K) : V3 K := ⟨A.a21, A.a22, A.a23⟩
/-- Third row. -/
def row3 (A : Mat3 K) : V3 K := ⟨A.a31, A.a32, A.a33⟩
/-- First column. -/
def col1 (A : Mat3 K) : V3 K := ⟨A.a11, A.a21, A.a31⟩
/-- Second column. -/
def col2 (A : Mat3 K) : V3 K := ⟨A.a12, A.a22, A.a32⟩
/-- Third column. -/
def col3 (A : Mat3 K) : V3 K := ⟨A.a13, A.a23, A.a33⟩
theorem ext_rows {A B : Mat3 K} (h1 : A.row1 = B.row1) (h2 : A.row2 = B.row2)
    (h3 : A.row3 = B.row3) : A = B :=
  ext' (congrArg V3.x h1) (congrArg V3.y h1) (congrArg V3.z h1) (congrArg V3.x h2)
    (congrArg V3.y h2) (congrArg V3.z h2) (congrArg V3.x h3) (congrArg V3.y h3) (congrArg V3.z h3)
instance [DecidableEq K] : DecidableEq (Mat3 K) := fun A B =>
  match (inferInstance : Decidable (A.row1 = B.row1)), (inferInstance : Decidable (A.row2 = B.row2)),
    (inferInstance : Decidable (A.row3 = B.row3)) with
  | isTrue h, isTrue h', isTrue h'' => isTrue (ext_rows h h' h'')
  | isFalse h, _, _ => isFalse fun e => h (congrArg row1 e)
  | _, isFalse h, _ => isFalse fun e => h (congrArg row2 e)
  | _, _, isFalse h => isFalse fun e => h (congrArg row3 e)
variable [CRing K]
/-- Zero matrix. -/
def zero : Mat3 K := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩
/-- Identity matrix. -/
def one : Mat3 K := ⟨1, 0, 0, 0, 1, 0, 0, 0, 1⟩
/-- Sum. -/
def add (A B : Mat3 K) : Mat3 K :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a13 + B.a13, A.a21 + B.a21, A.a22 + B.a22, A.a23 + B.a23,
   A.a31 + B.a31, A.a32 + B.a32, A.a33 + B.a33⟩
/-- Difference. -/
def sub (A B : Mat3 K) : Mat3 K :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a13 - B.a13, A.a21 - B.a21, A.a22 - B.a22, A.a23 - B.a23,
   A.a31 - B.a31, A.a32 - B.a32, A.a33 - B.a33⟩
/-- Scalar multiple. -/
def smul (c : K) (A : Mat3 K) : Mat3 K :=
  ⟨c * A.a11, c * A.a12, c * A.a13, c * A.a21, c * A.a22, c * A.a23, c * A.a31, c * A.a32, c * A.a33⟩
/-- Product. -/
def mul (A B : Mat3 K) : Mat3 K :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21 + A.a13 * B.a31, A.a11 * B.a12 + A.a12 * B.a22 + A.a13 * B.a32,
   A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33,
   A.a21 * B.a11 + A.a22 * B.a21 + A.a23 * B.a31, A.a21 * B.a12 + A.a22 * B.a22 + A.a23 * B.a32,
   A.a21 * B.a13 + A.a22 * B.a23 + A.a23 * B.a33,
   A.a31 * B.a11 + A.a32 * B.a21 + A.a33 * B.a31, A.a31 * B.a12 + A.a32 * B.a22 + A.a33 * B.a32,
   A.a31 * B.a13 + A.a32 * B.a23 + A.a33 * B.a33⟩
/-- Transpose. -/
def T (A : Mat3 K) : Mat3 K :=
  ⟨A.a11, A.a21, A.a31, A.a12, A.a22, A.a32, A.a13, A.a23, A.a33⟩
/-- Matrix times column vector. -/
def mulVec (A : Mat3 K) (v : V3 K) : V3 K :=
  ⟨A.a11 * v.x + A.a12 * v.y + A.a13 * v.z, A.a21 * v.x + A.a22 * v.y + A.a23 * v.z,
   A.a31 * v.x + A.a32 * v.y + A.a33 * v.z⟩
/-- Adjugate. -/
def adj (A : Mat3 K) : Mat3 K :=
  ⟨A.a22 * A.a33 - A.a23 * A.a32, A.a13 * A.a32 - A.a12 * A.a33, A.a12 * A.a23 - A.a13 * A.a22,
   A.a23 * A.a31 - A.a21 * A.a33, A.a11 * A.a33 - A.a13 * A.a31, A.a13 * A.a21 - A.a11 * A.a23,
   A.a21 * A.a32 - A.a22 * A.a31, A.a12 * A.a31 - A.a11 * A.a32, A.a11 * A.a22 - A.a12 * A.a21⟩
/-- Every `2 × 2` minor vanishes. -/
def RankLeOne (A : Mat3 K) : Prop := A.adj = zero
/-- Trace. -/
def _root_.SpinorBarrington.tr3 (A : Mat3 K) : K := A.a11 + A.a22 + A.a33
/-- Second invariant: the trace of the cofactor matrix. -/
def _root_.SpinorBarrington.e2_3 (A : Mat3 K) : K := tr3 A.adj
/-- Determinant. -/
def _root_.SpinorBarrington.det3 (A : Mat3 K) : K :=
  A.a11 * (A.a22 * A.a33 - A.a23 * A.a32) - A.a12 * (A.a21 * A.a33 - A.a23 * A.a31) +
    A.a13 * (A.a21 * A.a32 - A.a22 * A.a31)
end Mat3

@[inherit_doc] infixl:70 " ⬝ " => Mat3.mul
@[inherit_doc] infixr:73 " ⬝ᵥ " => Mat3.mulVec

namespace Quat
variable {K : Type u}
theorem ext' : ∀ {p q : Quat K}, p.w = q.w → p.x = q.x → p.y = q.y → p.z = q.z → p = q
  | ⟨_, _, _, _⟩, ⟨_, _, _, _⟩, rfl, rfl, rfl, rfl => rfl
instance [DecidableEq K] : DecidableEq (Quat K) := fun p q =>
  match (inferInstance : Decidable (p.w = q.w)), (inferInstance : Decidable (p.x = q.x)),
    (inferInstance : Decidable (p.y = q.y)), (inferInstance : Decidable (p.z = q.z)) with
  | isTrue h, isTrue h', isTrue h'', isTrue h3 => isTrue (ext' h h' h'' h3)
  | isFalse h, _, _, _ => isFalse fun e => h (congrArg w e)
  | _, isFalse h, _, _ => isFalse fun e => h (congrArg x e)
  | _, _, isFalse h, _ => isFalse fun e => h (congrArg y e)
  | _, _, _, isFalse h => isFalse fun e => h (congrArg z e)
variable [CRing K]
/-- Hamilton product. -/
def mul (p q : Quat K) : Quat K :=
  ⟨p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z, p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
   p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x, p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w⟩
/-- Sum. -/
def add (p q : Quat K) : Quat K := ⟨p.w + q.w, p.x + q.x, p.y + q.y, p.z + q.z⟩
/-- Difference. -/
def sub (p q : Quat K) : Quat K := ⟨p.w - q.w, p.x - q.x, p.y - q.y, p.z - q.z⟩
/-- Negation. -/
def neg (p : Quat K) : Quat K := ⟨-p.w, -p.x, -p.y, -p.z⟩
/-- Scalar multiple. -/
def smul (c : K) (p : Quat K) : Quat K := ⟨c * p.w, c * p.x, c * p.y, c * p.z⟩
/-- Quaternion conjugate (the inverse of a unit quaternion). -/
def conj (p : Quat K) : Quat K := ⟨p.w, -p.x, -p.y, -p.z⟩
/-- Squared norm. -/
def nrm (p : Quat K) : K := p.w * p.w + p.x * p.x + p.y * p.y + p.z * p.z
/-- Vector part. -/
def vec (p : Quat K) : V3 K := ⟨p.x, p.y, p.z⟩
/-- The quaternion with real part `c` and vector part `v`. -/
def mk' (c : K) (v : V3 K) : Quat K := ⟨c, v.x, v.y, v.z⟩
/-- The commutator `a b a⁻¹ b⁻¹` (with conjugates for inverses). -/
def comm (a b : Quat K) : Quat K := mul (mul a b) (mul (conj a) (conj b))
/-- Conjugation `p g p⁻¹` (with the conjugate for the inverse). -/
def ad (p g : Quat K) : Quat K := mul (mul p g) (conj p)
/-- The adjoint action as a matrix; `nrm q` times a rotation, so a rotation for unit `q`. -/
def _root_.SpinorBarrington.adMat (q : Quat K) : Mat3 K :=
  ⟨q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z, 2 * (q.x * q.y - q.w * q.z),
   2 * (q.x * q.z + q.w * q.y),
   2 * (q.x * q.y + q.w * q.z), q.w * q.w - q.x * q.x + q.y * q.y - q.z * q.z,
   2 * (q.y * q.z - q.w * q.x),
   2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x),
   q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z⟩
end Quat

@[inherit_doc] infixl:70 " ⋆ " => Quat.mul

/-- Unfold vector, matrix and quaternion operations to coordinates. -/
macro "geo" : tactic => `(tactic| dsimp only [V3.zero, V3.add, V3.sub, V3.neg, V3.smul, V3.nsq,
  V3.dot, V3.cross, Mat3.row1, Mat3.row2, Mat3.row3, Mat3.col1, Mat3.col2, Mat3.col3, Mat3.zero,
  Mat3.one, Mat3.add, Mat3.sub, Mat3.smul, Mat3.mul, Mat3.T, Mat3.mulVec, Mat3.adj, tr3, e2_3, det3,
  Quat.mul, Quat.add, Quat.sub, Quat.neg, Quat.smul, Quat.conj, Quat.nrm, Quat.vec, Quat.mk',
  Quat.comm, Quat.ad, adMat])
/-- Prove a vector identity coordinatewise in the listed atoms. -/
macro "vring" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine V3.ext' ?_ ?_ ?_ <;> geo <;> exact ring_eq [$ls,*]))
/-- Prove a matrix identity coordinatewise in the listed atoms. -/
macro "mring" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> geo <;> exact ring_eq [$ls,*]))
/-- Prove a quaternion identity coordinatewise in the listed atoms. -/
macro "qring" "[" ls:term,* "]" : tactic =>
  `(tactic| (refine Quat.ext' ?_ ?_ ?_ ?_ <;> geo <;> exact ring_eq [$ls,*]))
/-- Prove a scalar identity after unfolding coordinates. -/
macro "sring" "[" ls:term,* "]" : tactic => `(tactic| (geo; exact ring_eq [$ls,*]))

section Geometry
variable {K : Type u} [CRing K]
open V3 Mat3

theorem quat_assoc (p q r : Quat K) : p ⋆ q ⋆ r = p ⋆ (q ⋆ r) := by
  qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z, r.w, r.x, r.y, r.z]
theorem quat_conj_mul (p q : Quat K) : (p ⋆ q).conj = q.conj ⋆ p.conj := by
  qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
theorem quat_mul_conj (p : Quat K) : p ⋆ p.conj = Quat.mk' p.nrm V3.zero := by
  qring [p.w, p.x, p.y, p.z]
theorem quat_conj_mul_self (p : Quat K) : p.conj ⋆ p = Quat.mk' p.nrm V3.zero := by
  qring [p.w, p.x, p.y, p.z]
theorem nrm_mul (p q : Quat K) : (p ⋆ q).nrm = p.nrm * q.nrm := by
  sring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
/-- `adMat q` is the matrix of `v ↦ q v q̄` on pure quaternions. -/
theorem adMat_spec (q : Quat K) (v : V3 K) :
    Quat.ad q (Quat.mk' 0 v) = Quat.mk' 0 (adMat q ⬝ᵥ v) := by
  qring [q.w, q.x, q.y, q.z, v.x, v.y, v.z]
/-- Conjugation fixes the real part up to the norm and rotates the vector part. -/
theorem ad_eq (q g : Quat K) : Quat.ad q g = Quat.mk' (q.nrm * g.w) (adMat q ⬝ᵥ g.vec) := by
  qring [q.w, q.x, q.y, q.z, g.w, g.x, g.y, g.z]
theorem adMat_mul (p q : Quat K) : adMat (p ⋆ q) = adMat p ⬝ adMat q := by
  mring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
theorem adMat_conj (q : Quat K) : adMat q.conj = (adMat q).T := by
  mring [q.w, q.x, q.y, q.z]
/-- Rodrigues' formula. -/
theorem adMat_mulVec (q : Quat K) (v : V3 K) : adMat q ⬝ᵥ v =
    ((v.smul (q.w * q.w - q.vec.nsq)).add (q.vec.smul (2 * dot q.vec v))).add
      ((cross q.vec v).smul (2 * q.w)) := by
  vring [q.w, q.x, q.y, q.z, v.x, v.y, v.z]
theorem adMat_orth (q : Quat K) : (adMat q).T ⬝ adMat q = Mat3.one.smul (q.nrm * q.nrm) := by
  mring [q.w, q.x, q.y, q.z]
theorem adMat_orth' (q : Quat K) : adMat q ⬝ (adMat q).T = Mat3.one.smul (q.nrm * q.nrm) := by
  mring [q.w, q.x, q.y, q.z]
theorem adMat_det (q : Quat K) : det3 (adMat q) = q.nrm * q.nrm * q.nrm := by
  sring [q.w, q.x, q.y, q.z]

theorem mulVec_mul (A B : Mat3 K) (v : V3 K) : (A ⬝ B) ⬝ᵥ v = A ⬝ᵥ (B ⬝ᵥ v) := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13,
    B.a21, B.a22, B.a23, B.a31, B.a32, B.a33, v.x, v.y, v.z]
theorem mul_assoc3 (A B C : Mat3 K) : A ⬝ B ⬝ C = A ⬝ (B ⬝ C) := by
  mring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13,
    B.a21, B.a22, B.a23, B.a31, B.a32, B.a33, C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31,
    C.a32, C.a33]
theorem T_mul (A B : Mat3 K) : (A ⬝ B).T = B.T ⬝ A.T := by
  mring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13,
    B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
omit [CRing K] in
theorem T_T (A : Mat3 K) : A.T.T = A := rfl
theorem one_mulVec (v : V3 K) : Mat3.one ⬝ᵥ v = v := by vring [v.x, v.y, v.z]
theorem mulVec_add (A : Mat3 K) (u v : V3 K) : A ⬝ᵥ (u.add v) = (A ⬝ᵥ u).add (A ⬝ᵥ v) := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, u.x, u.y, u.z, v.x, v.y, v.z]
theorem mulVec_sub (A : Mat3 K) (u v : V3 K) : A ⬝ᵥ (u.sub v) = (A ⬝ᵥ u).sub (A ⬝ᵥ v) := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, u.x, u.y, u.z, v.x, v.y, v.z]
theorem mulVec_smul (A : Mat3 K) (c : K) (v : V3 K) : A ⬝ᵥ (v.smul c) = (A ⬝ᵥ v).smul c := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, c, v.x, v.y, v.z]
theorem add_mulVec (A B : Mat3 K) (v : V3 K) : (A.add B) ⬝ᵥ v = (A ⬝ᵥ v).add (B ⬝ᵥ v) := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13,
    B.a21, B.a22, B.a23, B.a31, B.a32, B.a33, v.x, v.y, v.z]
theorem sub_mulVec (A B : Mat3 K) (v : V3 K) : (A.sub B) ⬝ᵥ v = (A ⬝ᵥ v).sub (B ⬝ᵥ v) := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12, B.a13,
    B.a21, B.a22, B.a23, B.a31, B.a32, B.a33, v.x, v.y, v.z]
theorem smul_mulVec (c : K) (A : Mat3 K) (v : V3 K) : (A.smul c) ⬝ᵥ v = (A ⬝ᵥ v).smul c := by
  vring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, c, v.x, v.y, v.z]
theorem dot_mulVec (A : Mat3 K) (u v : V3 K) : dot u (A ⬝ᵥ v) = dot (A.T ⬝ᵥ u) v := by
  sring [A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, u.x, u.y, u.z, v.x, v.y, v.z]
theorem dot_comm (u v : V3 K) : dot u v = dot v u := by sring [u.x, u.y, u.z, v.x, v.y, v.z]
/-- `(M u) × (M v) = cof(M) (u × v)`. -/
theorem cross_mulVec (M : Mat3 K) (u v : V3 K) :
    cross (M ⬝ᵥ u) (M ⬝ᵥ v) = M.adj.T ⬝ᵥ cross u v := by
  vring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, u.x, u.y, u.z, v.x, v.y, v.z]
theorem adj_T (M : Mat3 K) : M.T.adj = M.adj.T := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem mul_adj (M : Mat3 K) : M ⬝ M.adj = Mat3.one.smul (det3 M) := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem one_mul3 (M : Mat3 K) : Mat3.one ⬝ M = M := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem mul_one3 (M : Mat3 K) : M ⬝ Mat3.one = M := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem one_smul3 (M : Mat3 K) : M.smul 1 = M := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]

/-- The Cayley-Hamilton theorem: `M³ - T M² + E M - D = 0` with `T = tr3`, `E = e2_3`, `D = det3`,
so these three scalars are the coefficients of the characteristic polynomial. -/
theorem cayley_hamilton3 (M : Mat3 K) :
    ((M ⬝ M ⬝ M).sub ((M ⬝ M).smul (tr3 M))).add ((M.smul (e2_3 M)).sub
      (Mat3.one.smul (det3 M))) = Mat3.zero := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
/-- `det (X - M) = X³ - T X² + E X - D`. -/
theorem charpoly3 (M : Mat3 K) (X : K) : det3 ((Mat3.one.smul X).sub M) =
    X * X * X - tr3 M * (X * X) + e2_3 M * X - det3 M := by
  sring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, X]

/-- Rotation matrices: `Mᵀ M = 1` and `det M = 1`. -/
structure IsRot (M : Mat3 K) : Prop where
  orth : M.T ⬝ M = Mat3.one
  det : det3 M = 1

theorem IsRot.adj_eq {M : Mat3 K} (h : IsRot M) : M.adj = M.T := by
  have e : M.T ⬝ (M ⬝ M.adj) = M.adj := by rw [← mul_assoc3, h.orth, one_mul3]
  rw [mul_adj, h.det, one_smul3, mul_one3] at e; exact e.symm
theorem IsRot.orth' {M : Mat3 K} (h : IsRot M) : M ⬝ M.T = Mat3.one := by
  have e := mul_adj M
  rw [h.adj_eq, h.det, one_smul3] at e; exact e
theorem IsRot.transpose {M : Mat3 K} (h : IsRot M) : IsRot M.T := by
  refine ⟨h.orth', ?_⟩
  have e : det3 M.T = det3 M := by
    sring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
  rw [e, h.det]
theorem IsRot.dot_T {M : Mat3 K} (h : IsRot M) (u v : V3 K) :
    dot (M.T ⬝ᵥ u) (M.T ⬝ᵥ v) = dot u v := by
  rw [dot_mulVec, T_T, ← mulVec_mul, h.orth', one_mulVec]
theorem IsRot.cross_T {M : Mat3 K} (h : IsRot M) (u v : V3 K) :
    cross (M.T ⬝ᵥ u) (M.T ⬝ᵥ v) = M.T ⬝ᵥ cross u v := by
  rw [cross_mulVec, adj_T, T_T, h.adj_eq]
/-- Unit quaternions act by rotations. -/
theorem adMat_isRot {q : Quat K} (h : q.nrm = 1) : IsRot (adMat q) := by
  refine ⟨?_, ?_⟩
  · rw [adMat_orth, h, show (1 : K) * 1 = 1 from ring_eq [], one_smul3]
  · rw [adMat_det, h]; exact ring_eq []

/-! ### The commutator gate and its linearisation -/

/-- `U = R_{ba} (R_b⁻¹ - 1) R_P`, written homogeneously (no division) in `a` and `b`. For unit
quaternions `a, b` this is the partial derivative of the gate in its first input. -/
def gateU (a b : Quat K) (P : Mat3 K) : Mat3 K :=
  adMat (b ⋆ a) ⬝ (adMat b.conj).sub (Mat3.one.smul b.nrm) ⬝ P
/-- `V = R_b (R_a - 1) R_Q`, written homogeneously. The factor `nrm a` (which is `1` for unit `a`)
makes `U` and `V` scale alike. -/
def gateV (a b : Quat K) (Q : Mat3 K) : Mat3 K :=
  (adMat b ⬝ (adMat a).sub (Mat3.one.smul a.nrm) ⬝ Q).smul a.nrm
/-- The diagonal Jacobian `S = U + V`. -/
def gateS (a b : Quat K) (P Q : Mat3 K) : Mat3 K := (gateU a b P).add (gateV a b Q)
end Geometry

theorem quat_mk_mul_aux {K : Type u} [CRing K] (n : K) (p : Quat K) :
    p ⋆ Quat.mk' n V3.zero = p.smul n := by qring [n, p.w, p.x, p.y, p.z]

/-- **The matrices `U`, `V` are the first-order part of the gate.** Substituting
`a ↦ a (1 + ε x)`, `b ↦ b (1 + ε y)` (with inverses `(1 - ε x) ā`, `(1 - ε y) b̄`) into `a b ā b̄`,
the coefficient of `ε` is `[a, b] · (U₀ x + V₀ y)`, where `U₀`, `V₀` are the gates with trivial
gauge. Here `a, b` are unit quaternions and `x, y` pure. -/
theorem gate_linearization {K : Type u} [CRing K] {a b : Quat K} (ha : a.nrm = 1) (hb : b.nrm = 1)
    (x y : V3 K) :
    ((((a ⋆ Quat.mk' 0 x) ⋆ b ⋆ (a.conj ⋆ b.conj)).sub (a ⋆ b ⋆ ((Quat.mk' 0 x ⋆ a.conj) ⋆ b.conj))).add
      ((a ⋆ (b ⋆ Quat.mk' 0 y) ⋆ (a.conj ⋆ b.conj)).sub (a ⋆ b ⋆ (a.conj ⋆ (Quat.mk' 0 y ⋆ b.conj)))))
    = Quat.comm a b ⋆ Quat.mk' 0 ((gateU a b Mat3.one ⬝ᵥ x).add (gateV a b Mat3.one ⬝ᵥ y)) := by
  have one_l : ∀ p : Quat K, Quat.mk' 1 V3.zero ⋆ p = p := fun p => by qring [p.w, p.x, p.y, p.z]
  have aa : a.conj ⋆ a = Quat.mk' 1 V3.zero := by rw [quat_conj_mul_self, ha]
  have bb : b.conj ⋆ b = Quat.mk' 1 V3.zero := by rw [quat_conj_mul_self, hb]
  have bb' : b ⋆ b.conj = Quat.mk' 1 V3.zero := by rw [quat_mul_conj, hb]
  have mk_add : ∀ u v : V3 K, Quat.mk' 0 (u.add v) = (Quat.mk' 0 u).add (Quat.mk' 0 v) :=
    fun u v => by qring [u.x, u.y, u.z, v.x, v.y, v.z]
  have mk_sub : ∀ u v : V3 K, Quat.mk' 0 (u.sub v) = (Quat.mk' 0 u).sub (Quat.mk' 0 v) :=
    fun u v => by qring [u.x, u.y, u.z, v.x, v.y, v.z]
  have l_add : ∀ p q r : Quat K, p ⋆ (q.add r) = (p ⋆ q).add (p ⋆ r) := fun p q r => by
    qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z, r.w, r.x, r.y, r.z]
  have l_sub : ∀ p q r : Quat K, p ⋆ (q.sub r) = (p ⋆ q).sub (p ⋆ r) := fun p q r => by
    qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z, r.w, r.x, r.y, r.z]
  have r_sub : ∀ p q r : Quat K, (p.sub q) ⋆ r = (p ⋆ r).sub (q ⋆ r) := fun p q r => by
    qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z, r.w, r.x, r.y, r.z]
  have os : ∀ v : V3 K, v.smul 1 = v := fun v => by vring [v.x, v.y, v.z]
  have cc : a.conj.conj = a := by qring [a.w, a.x, a.y, a.z]
  have cc' : b.conj.conj = b := by qring [b.w, b.x, b.y, b.z]
  have hU : Quat.mk' 0 (gateU a b Mat3.one ⬝ᵥ x) = Quat.ad (b ⋆ a)
      ((Quat.ad b.conj (Quat.mk' 0 x)).sub (Quat.mk' 0 x)) := by
    rw [adMat_spec, ← mk_sub, adMat_spec]
    unfold gateU
    rw [mul_one3, mulVec_mul, sub_mulVec, hb, one_smul3, one_mulVec]
  have hV : Quat.mk' 0 (gateV a b Mat3.one ⬝ᵥ y) = Quat.ad b
      ((Quat.ad a (Quat.mk' 0 y)).sub (Quat.mk' 0 y)) := by
    rw [adMat_spec, ← mk_sub, adMat_spec]
    unfold gateV
    rw [smul_mulVec, ha, os, mul_one3, mulVec_mul, sub_mulVec, one_smul3, one_mulVec]
  rw [mk_add, l_add, hU, hV]
  generalize Quat.mk' 0 x = X
  generalize Quat.mk' 0 y = Y
  unfold Quat.comm Quat.ad
  have ka : ∀ p : Quat K, a.conj ⋆ (a ⋆ p) = p := fun p => by rw [← quat_assoc, aa, one_l]
  have kb : ∀ p : Quat K, b.conj ⋆ (b ⋆ p) = p := fun p => by rw [← quat_assoc, bb, one_l]
  have kb' : ∀ p : Quat K, b ⋆ (b.conj ⋆ p) = p := fun p => by rw [← quat_assoc, bb', one_l]
  congr 1
  · rw [l_sub, r_sub, l_sub, cc', quat_conj_mul]
    congr 1 <;> (repeat rw [quat_assoc]) <;> (repeat first | rw [ka] | rw [kb] | rw [kb'])
  · rw [l_sub, r_sub, l_sub]
    congr 1 <;> (repeat rw [quat_assoc]) <;> (repeat first | rw [ka] | rw [kb])

/-! ### Transport along ring homomorphisms -/

/-- Entrywise map. -/
def V3.map {R : Type u} {K : Type v} (f : R → K) (u : V3 R) : V3 K := ⟨f u.x, f u.y, f u.z⟩
/-- Entrywise map. -/
def Mat3.map {R : Type u} {K : Type v} (f : R → K) (A : Mat3 R) : Mat3 K :=
  ⟨f A.a11, f A.a12, f A.a13, f A.a21, f A.a22, f A.a23, f A.a31, f A.a32, f A.a33⟩
/-- Entrywise map. -/
def Quat.map {R : Type u} {K : Type v} (f : R → K) (q : Quat R) : Quat K :=
  ⟨f q.w, f q.x, f q.y, f q.z⟩

section Map
variable {R : Type u} {K : Type v} [CRing R] [CRing K] {f : R → K} (H : IsHom f)
include H
theorem map_lit (n : Nat) : f (OfNat.ofNat n) = OfNat.ofNat n := H.nat n
theorem map_mul3 (A B : Mat3 R) : (A ⬝ B).map f = A.map f ⬝ B.map f := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> dsimp only [Mat3.map, Mat3.mul] <;>
    rw [H.add, H.add, H.mul, H.mul, H.mul]
theorem map_add3 (A B : Mat3 R) : (A.add B).map f = (A.map f).add (B.map f) := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.add _ _
theorem map_sub3 (A B : Mat3 R) : (A.sub B).map f = (A.map f).sub (B.map f) := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.sub _ _
theorem map_smul3 (c : R) (A : Mat3 R) : (A.smul c).map f = (A.map f).smul (f c) := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.mul _ _
omit [CRing R] [CRing K] H in
theorem map_T3 (A : Mat3 R) : A.T.map f = (A.map f).T := rfl
theorem map_one3 : (Mat3.one : Mat3 R).map f = Mat3.one := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.nat _
theorem map_zero3 : (Mat3.zero : Mat3 R).map f = Mat3.zero := by
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.nat _
theorem map_mulVec3 (A : Mat3 R) (v : V3 R) : (A ⬝ᵥ v).map f = A.map f ⬝ᵥ v.map f := by
  refine V3.ext' ?_ ?_ ?_ <;> dsimp only [Mat3.map, V3.map, Mat3.mulVec] <;>
    rw [H.add, H.add, H.mul, H.mul, H.mul]
theorem map_tr3 (A : Mat3 R) : f (tr3 A) = tr3 (A.map f) := by
  dsimp only [tr3, Mat3.map]; rw [H.add, H.add]
theorem map_e2_3 (A : Mat3 R) : f (e2_3 A) = e2_3 (A.map f) := by
  dsimp only [e2_3, tr3, Mat3.adj, Mat3.map]
  rw [H.add, H.add, H.sub, H.sub, H.sub, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul]
theorem map_det3 (A : Mat3 R) : f (det3 A) = det3 (A.map f) := by
  dsimp only [det3, Mat3.map]
  rw [H.add, H.sub, H.mul, H.mul, H.mul, H.sub, H.sub, H.sub, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul]
theorem map_qmul (p q : Quat R) : (p ⋆ q).map f = p.map f ⋆ q.map f := by
  refine Quat.ext' ?_ ?_ ?_ ?_ <;> dsimp only [Quat.map, Quat.mul]
  · rw [H.sub, H.sub, H.sub, H.mul, H.mul, H.mul, H.mul]
  · rw [H.sub, H.add, H.add, H.mul, H.mul, H.mul, H.mul]
  · rw [H.add, H.add, H.sub, H.mul, H.mul, H.mul, H.mul]
  · rw [H.add, H.sub, H.add, H.mul, H.mul, H.mul, H.mul]
theorem map_qconj (p : Quat R) : p.conj.map f = (p.map f).conj := by
  refine Quat.ext' rfl ?_ ?_ ?_ <;> exact H.neg _
theorem map_qnrm (p : Quat R) : f p.nrm = (p.map f).nrm := by
  dsimp only [Quat.nrm, Quat.map]; rw [H.add, H.add, H.add, H.mul, H.mul, H.mul, H.mul]
theorem map_comm (p q : Quat R) : (Quat.comm p q).map f = Quat.comm (p.map f) (q.map f) := by
  unfold Quat.comm; rw [map_qmul H, map_qmul H, map_qmul H, map_qconj H, map_qconj H]
theorem map_ad (p q : Quat R) : (Quat.ad p q).map f = Quat.ad (p.map f) (q.map f) := by
  unfold Quat.ad; rw [map_qmul H, map_qmul H, map_qconj H]
theorem map_adMat (q : Quat R) : (adMat q).map f = adMat (q.map f) := by
  have h2 : f 2 = 2 := H.nat 2
  refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> dsimp only [Mat3.map, adMat, Quat.map]
  · rw [H.sub, H.sub, H.add, H.mul, H.mul, H.mul, H.mul]
  · rw [H.mul, H.sub, H.mul, H.mul, h2]
  · rw [H.mul, H.add, H.mul, H.mul, h2]
  · rw [H.mul, H.add, H.mul, H.mul, h2]
  · rw [H.sub, H.add, H.sub, H.mul, H.mul, H.mul, H.mul]
  · rw [H.mul, H.sub, H.mul, H.mul, h2]
  · rw [H.mul, H.sub, H.mul, H.mul, h2]
  · rw [H.mul, H.add, H.mul, H.mul, h2]
  · rw [H.add, H.sub, H.sub, H.mul, H.mul, H.mul, H.mul]
theorem map_gateU (a b : Quat R) (P : Mat3 R) :
    (gateU a b P).map f = gateU (a.map f) (b.map f) (P.map f) := by
  unfold gateU
  rw [map_mul3 H, map_mul3 H, map_sub3 H, map_smul3 H, map_one3 H, map_adMat H, map_adMat H,
    map_qmul H, map_qconj H, map_qnrm H]
theorem map_gateV (a b : Quat R) (Q : Mat3 R) :
    (gateV a b Q).map f = gateV (a.map f) (b.map f) (Q.map f) := by
  unfold gateV
  rw [map_smul3 H, map_mul3 H, map_mul3 H, map_sub3 H, map_smul3 H, map_one3 H, map_adMat H,
    map_adMat H, map_qnrm H]
theorem map_gateS (a b : Quat R) (P Q : Mat3 R) :
    (gateS a b P Q).map f = gateS (a.map f) (b.map f) (P.map f) (Q.map f) := by
  unfold gateS; rw [map_add3 H, map_gateU H, map_gateV H]
end Map

/-! ## 6. The Schur-Cohn inequalities -/

/-- The closed Schur-Cohn inequalities for `X³ - T X² + E X - D`:
`|D| ≤ 1`, `|T + D| ≤ 1 + E`, `E + D² - T D ≤ 1`. They are *necessary* for all roots to lie in the
closed unit disk (`IntervalSchur.lean`), but not sufficient on the boundary
(`schurStable3_not_sufficient`). -/
def schurStable3 {K : Type u} [ORing K] (T E D : K) : Prop :=
  (-1 ≤ D ∧ D ≤ 1) ∧ (-(1 + E) ≤ T + D ∧ T + D ≤ 1 + E) ∧ E + D * D - T * D ≤ 1

/-- Rank-two form (`D = 0`): `|E| ≤ 1` and `|T| ≤ 1 + E`. -/
def schurStable2 {K : Type u} [ORing K] (T E : K) : Prop :=
  (-1 ≤ E ∧ E ≤ 1) ∧ (-(1 + E) ≤ T ∧ T ≤ 1 + E)

/-- For `D = 0` the cubic inequalities reduce exactly to the quadratic ones. -/
theorem schurStable3_rank2 {K : Type u} [ORing K] (T E : K) :
    schurStable3 T E 0 ↔ schurStable2 T E := by
  have e1 : T + 0 = T := ring_eq [T]
  have e2 : E + 0 * 0 - T * 0 = E := ring_eq [T, E]
  unfold schurStable3 schurStable2
  rw [e1, e2]
  constructor
  · intro ⟨_, ⟨h1, h2⟩, h3⟩
    refine ⟨⟨?_, h3⟩, h1, h2⟩
    have h := nn_add (sub_nonneg h1) (sub_nonneg h2)
    exact le_of_sub_nonneg (nn_of_mul_nn (lit_pos 2) (nn_of_eq h (ring_eq [T, E])))
  · intro ⟨⟨_, h3⟩, h1, h2⟩
    refine ⟨⟨?_, .inl one_pos⟩, ⟨h1, h2⟩, h3⟩
    exact .inl (lt_of_diff one_pos (ring_eq []))

end SpinorBarrington
