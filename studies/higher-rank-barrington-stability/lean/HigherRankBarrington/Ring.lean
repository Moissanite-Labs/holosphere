/-
Commutative ring normalisation by kernel reflection, with an empty dependency footprint.

Core tactics (`omega`, `simp`, `grind`) bring in `propext`, `Quot.sound` or choice. This file is
rebuilt from structural recursion so that ring identities depend on none of them. The design
follows the normaliser of the sibling `BlochSupercell` development.
-/
universe u

namespace HigherRankBarrington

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

/-- Comparison of monomials, stored as sorted index lists. Higher powers of earlier atoms come first,
so multiplication by a monomial keeps polynomials sorted. -/
def cmpM : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .gt
  | _ :: _, [] => .lt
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

/-- The product `c * m * q`. -/
def scaleP (c : Nat) (m : List Nat) : List (Nat × List Nat) → List (Nat × List Nat)
  | [] => []
  | (c', m') :: q => (c * c', merge m m') :: scaleP c m q

/-- Polynomial product, one term at a time. -/
def mulS : List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | [], _ => []
  | (c, m) :: p, q => addP (scaleP c m q) (mulS p q)

/-- Every second term, starting with the first (`true`) or the second (`false`). -/
def altP : Bool → List (Nat × List Nat) → List (Nat × List Nat)
  | _, [] => []
  | true, t :: p => t :: altP false p
  | false, _ :: p => altP true p

/-- Polynomial product by halving the first factor `n` times. -/
def mulGo : Nat → List (Nat × List Nat) → List (Nat × List Nat) → List (Nat × List Nat)
  | 0, p, q => mulS p q
  | n + 1, p, q => match p with
    | [] => []
    | [(c, m)] => scaleP c m q
    | t :: t' :: p => addP (mulGo n (altP true (t :: t' :: p)) q) (mulGo n (altP false (t :: t' :: p)) q)

/-- Polynomial product. -/
def mulP (p q : List (Nat × List Nat)) : List (Nat × List Nat) := mulGo 12 p q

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
    show nat (c * c') * evM l (merge m m') + evP l (scaleP c m q)
      = _ * (nat c' * evM l m' + evP l q)
    rw [evP_scaleP c m q, mul_add, nat_mul, evM_merge, mul_mul_comm']

theorem evP_mulS : ∀ p q, evP l (mulS p q) = evP l p * evP l q
  | [], _ => (zero_mul _).symm
  | (c, m) :: p, q => by
    show evP l (addP (scaleP c m q) (mulS p q)) = (nat c * evM l m + evP l p) * evP l q
    rw [evP_addP, evP_scaleP, evP_mulS p q, add_mul']

theorem evP_altP : ∀ p, evP l (altP true p) + evP l (altP false p) = evP l p
  | [] => zero_add _
  | (c, m) :: p => by
    show nat c * evM l m + evP l (altP false p) + evP l (altP true p) = nat c * evM l m + evP l p
    rw [add_assoc, add_comm (evP l (altP false p)), evP_altP p]

theorem evP_mulGo : ∀ n p q, evP l (mulGo n p q) = evP l p * evP l q
  | 0, p, q => evP_mulS l p q
  | _ + 1, [], _ => (zero_mul _).symm
  | _ + 1, [(c, m)], q => by
    show evP l (scaleP c m q) = (nat c * evM l m + nat 0) * evP l q
    rw [evP_scaleP, add_zero']
  | n + 1, t :: t' :: p, q => by
    show evP l (addP (mulGo n (altP true (t :: t' :: p)) q) (mulGo n (altP false (t :: t' :: p)) q))
      = _
    rw [evP_addP, evP_mulGo n, evP_mulGo n, ← add_mul', evP_altP]

theorem evP_mulP (p q : List (Nat × List Nat)) : evP l (mulP p q) = evP l p * evP l q :=
  evP_mulGo l 12 p q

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

/-- Prepend a term unless its coefficient is zero. -/
def consP (c : Nat) (m : List Nat) (p : List (Nat × List Nat)) : List (Nat × List Nat) :=
  match c with
  | 0 => p
  | c + 1 => (c + 1, m) :: p

/-- Inner loop of `canc`. -/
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

/-- Cancel common terms of the positive and negative parts. -/
def canc : List (Nat × List Nat) → List (Nat × List Nat) →
    List (Nat × List Nat) × List (Nat × List Nat)
  | [], q => ([], q)
  | (c, m) :: p, q => cancAux c m p (canc p) q

section Cancel
variable {K : Type u} [CSemi K] (l : List K)
open CSemi

theorem evP_consP (c : Nat) (m : List Nat) (p : List (Nat × List Nat)) :
    evP l (consP c m p) = nat c * evM l m + evP l p := by
  cases c with
  | zero => show evP l p = nat 0 * _ + _; rw [zero_mul, zero_add]
  | succ c => rfl

theorem sub_balance : ∀ c d : Nat, c + (d - c) = c - d + d
  | 0, d => by rw [Nat.zero_sub, Nat.zero_add, Nat.zero_add]; rfl
  | c + 1, 0 => congrArg (c + 1 + ·) (Nat.zero_sub (c + 1))
  | c + 1, d + 1 => by
    rw [Nat.succ_sub_succ, Nat.succ_sub_succ, Nat.add_right_comm, sub_balance c d]; rfl

theorem evP_cancAux (c : Nat) (m : List Nat) (p : List (Nat × List Nat))
    (r : List (Nat × List Nat) → List (Nat × List Nat) × List (Nat × List Nat))
    (hr : ∀ q, evP l p + evP l (r q).2 = evP l (r q).1 + evP l q) :
    ∀ q, nat c * evM l m + evP l p + evP l (cancAux c m p r q).2
      = evP l (cancAux c m p r q).1 + evP l q
  | [] => rfl
  | (c', m') :: q => by
    unfold cancAux
    cases h : cmpM m m' with
    | lt =>
      show nat c * evM l m + evP l p + evP l (r ((c', m') :: q)).2
        = nat c * evM l m + evP l (r ((c', m') :: q)).1 + _
      rw [add_assoc, hr, add_assoc]
    | eq =>
      show nat c * evM l m + evP l p + evP l (consP (c' - c) m (r q).2)
        = evP l (consP (c - c') m (r q).1) + (nat c' * evM l m' + evP l q)
      rw [evP_consP, evP_consP, add_add_comm' (nat c * evM l m),
        add_add_comm' (nat (c - c') * evM l m), hr, ← add_mul', ← nat_add,
        sub_balance, nat_add, add_mul', ← cmpM_eq h]
    | gt =>
      show nat c * evM l m + evP l p + (nat c' * evM l m' + evP l (cancAux c m p r q).2)
        = evP l (cancAux c m p r q).1 + (nat c' * evM l m' + evP l q)
      rw [add_left_comm', evP_cancAux c m p r hr q, add_left_comm']

theorem evP_canc : ∀ p q, evP l p + evP l (canc p q).2 = evP l (canc p q).1 + evP l q
  | [], _ => rfl
  | (c, m) :: p, q => evP_cancAux l c m p (canc p) (evP_canc p) q
end Cancel

/-- Reified ring expressions. -/
inductive Ex where
  | num (n : Nat)
  | var (i : Nat)
  | add (a b : Ex)
  | mul (a b : Ex)
  | neg (a : Ex)
  | sub (a b : Ex)
  | pow (a : Ex) (n : Nat)

instance instAddEx : Add Ex := ⟨Ex.add⟩
instance instMulEx : Mul Ex := ⟨Ex.mul⟩
instance instSubEx : Sub Ex := ⟨Ex.sub⟩
instance instNegEx : Neg Ex := ⟨Ex.neg⟩
instance instOfNatEx (n : Nat) : OfNat Ex n := ⟨Ex.num n⟩

/-- Constant polynomial (empty for zero). -/
def numP : Nat → List (Nat × List Nat)
  | 0 => []
  | n + 1 => [(n + 1, [])]

/-- Positive and negative parts of the normal form. -/
def Ex.nf : Ex → List (Nat × List Nat) × List (Nat × List Nat)
  | .num n => (numP n, [])
  | .var i => ([(1, [i])], [])
  | .add a b => match a.nf, b.nf with
    | (p, n), (p', n') => canc (addP p p') (addP n n')
  | .mul a b => match a.nf, b.nf with
    | (p, n), (p', n') => canc (addP (mulP p p') (mulP n n')) (addP (mulP p n') (mulP n p'))
  | .neg a => match a.nf with
    | (p, n) => (n, p)
  | .sub a b => match a.nf, b.nf with
    | (p, n), (p', n') => canc (addP p n') (addP n p')
  | .pow a k => go a.nf k
where
  /-- Power loop on signed pairs. -/
  go (a : List (Nat × List Nat) × List (Nat × List Nat)) :
      Nat → List (Nat × List Nat) × List (Nat × List Nat)
    | 0 => ([(1, [])], [])
    | k + 1 => match go a k, a with
      | (p, n), (p', n') => canc (addP (mulP p p') (mulP n n')) (addP (mulP p n') (mulP n p'))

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

theorem Rp.canc {l : List K} {x : K} {p n} (h : Rp l x (p, n)) : Rp l x (canc p n) := by
  show x + evP l (HigherRankBarrington.canc p n).2 = evP l (HigherRankBarrington.canc p n).1
  have h : x + evP l n = evP l p := h
  apply add_right_cancel' (c := evP l n)
  rw [← evP_canc l p n, ← h, add_assoc, add_assoc, add_comm (evP l _) (evP l n)]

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
  | k + 1 => (Rp.mul (Rp.powGo h k) h).canc

theorem nf_sound (l : List K) : ∀ e : Ex, Rp l (e.ev l) e.nf
  | .num 0 => add_zero' _
  | .num (n + 1) => by
    show nat (n + 1) + nat 0 = nat (n + 1) * nat 1 + nat 0
    rw [mul_one']
  | .var i => by
    show lk l i + nat 0 = nat 1 * (lk l i * nat 1) + nat 0
    rw [mul_one', one_mul]
  | .add a b => ((nf_sound l a).add (nf_sound l b)).canc
  | .mul a b => ((nf_sound l a).mul (nf_sound l b)).canc
  | .neg a => (nf_sound l a).neg
  | .sub a b => by
    show Rp l (a.ev l - b.ev l) _
    rw [sub_eq]
    exact ((nf_sound l a).add (nf_sound l b).neg).canc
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

instance (priority := high) lk0 (x : K) (l : List K) : Lk (x :: l) 0 x := ⟨rfl⟩
instance (priority := high) lk1 (x : K) (l : List K) (y0 : K) : Lk (y0 :: x :: l) 1 x := ⟨rfl⟩
instance (priority := high) lk2 (x : K) (l : List K) (y0 y1 : K) : Lk (y0 :: y1 :: x :: l) 2 x := ⟨rfl⟩
instance (priority := high) lk3 (x : K) (l : List K) (y0 y1 y2 : K) : Lk (y0 :: y1 :: y2 :: x :: l) 3 x := ⟨rfl⟩
instance (priority := high) lk4 (x : K) (l : List K) (y0 y1 y2 y3 : K) : Lk (y0 :: y1 :: y2 :: y3 :: x :: l) 4 x := ⟨rfl⟩
instance (priority := high) lk5 (x : K) (l : List K) (y0 y1 y2 y3 y4 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: x :: l) 5 x := ⟨rfl⟩
instance (priority := high) lk6 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: x :: l) 6 x := ⟨rfl⟩
instance (priority := high) lk7 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: x :: l) 7 x := ⟨rfl⟩
instance (priority := high) lk8 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: x :: l) 8 x := ⟨rfl⟩
instance (priority := high) lk9 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: x :: l) 9 x := ⟨rfl⟩
instance (priority := high) lk10 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: x :: l) 10 x := ⟨rfl⟩
instance (priority := high) lk11 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 : K) : Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: x :: l) 11 x := ⟨rfl⟩
instance (priority := high) lk12 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: x :: l) 12 x := ⟨rfl⟩
instance (priority := high) lk13 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: x :: l) 13 x := ⟨rfl⟩
instance (priority := high) lk14 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: x :: l) 14 x := ⟨rfl⟩
instance (priority := high) lk15 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 y14 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: y14 :: x :: l) 15 x := ⟨rfl⟩
instance (priority := high) lk16 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 y14 y15 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: y14 :: y15 :: x :: l) 16 x := ⟨rfl⟩
instance (priority := high) lk17 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 y14 y15 y16 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: y14 :: y15 :: y16 :: x :: l) 17 x := ⟨rfl⟩
instance (priority := high) lk18 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 y14 y15 y16 y17 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: y14 :: y15 :: y16 :: y17 :: x :: l) 18 x := ⟨rfl⟩
instance (priority := high) lk19 (x : K) (l : List K) (y0 y1 y2 y3 y4 y5 y6 y7 y8 y9 y10 y11 y12 y13 y14 y15 y16 y17 y18 : K) :
    Lk (y0 :: y1 :: y2 :: y3 :: y4 :: y5 :: y6 :: y7 :: y8 :: y9 :: y10 :: y11 :: y12 :: y13 :: y14 :: y15 :: y16 :: y17 :: y18 :: x :: l) 19 x := ⟨rfl⟩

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
instance rfNum (l : List K) (n : Nat) : Rf l (.num n) (no_index (OfNat.ofNat n) : K) := ⟨rfl⟩
instance rfNat (l : List K) (n : Nat) : Rf l (.num n) (nat n : K) := ⟨rfl⟩
instance (priority := high) rfVar (l : List K) (x : K) (i : Nat) [h : Lk l i x] :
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
/-- One-relation certificate with an explicitly reified cofactor. -/
theorem lcx1 (l : List K) (c : Ex) {p q a b : K} {x y P Q : Ex} (e : p = q)
    [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    (h : chk (.add x (.mul c Q)) (.add y (.mul c P)) = true := by decide +kernel) : a = b := by
  have h : x.ev l + c.ev l * Q.ev l = y.ev l + c.ev l * P.ev l := chk_sound l h
  rw [ha.eq, hb.eq, hp.eq, hq.eq, e] at h; exact add_right_cancel' h

/-- Two-relation certificate with explicitly reified cofactors. -/
theorem lcx2 (l : List K) (c c' : Ex) {p q p' q' a b : K} {x y P Q P' Q' : Ex} (e : p = q)
    (e' : p' = q') [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    [hp' : Rf l P' p'] [hq' : Rf l Q' q']
    (h : chk (.add x (.add (.mul c Q) (.mul c' Q'))) (.add y (.add (.mul c P) (.mul c' P'))) = true
      := by decide +kernel) : a = b := by
  have h : x.ev l + (c.ev l * Q.ev l + c'.ev l * Q'.ev l)
    = y.ev l + (c.ev l * P.ev l + c'.ev l * P'.ev l) := chk_sound l h
  rw [ha.eq, hb.eq, hp.eq, hq.eq, hp'.eq, hq'.eq, e, e'] at h; exact add_right_cancel' h

/-- Three-relation certificate with explicitly reified cofactors. -/
theorem lcx3 (l : List K) (c c' c'' : Ex) {p q p' q' p'' q'' a b : K}
    {x y P Q P' Q' P'' Q'' : Ex} (e : p = q) (e' : p' = q') (e'' : p'' = q'')
    [ha : Rf l x a] [hb : Rf l y b] [hp : Rf l P p] [hq : Rf l Q q]
    [hp' : Rf l P' p'] [hq' : Rf l Q' q'] [hp'' : Rf l P'' p''] [hq'' : Rf l Q'' q'']
    (h : chk (.add x (.add (.add (.mul c Q) (.mul c' Q')) (.mul c'' Q'')))
      (.add y (.add (.add (.mul c P) (.mul c' P')) (.mul c'' P''))) = true
      := by decide +kernel) : a = b := by
  have h : x.ev l + (c.ev l * Q.ev l + c'.ev l * Q'.ev l + c''.ev l * Q''.ev l)
    = y.ev l + (c.ev l * P.ev l + c'.ev l * P'.ev l + c''.ev l * P''.ev l) := chk_sound l h
  rw [ha.eq, hb.eq, hp.eq, hq.eq, hp'.eq, hq'.eq, hp''.eq, hq''.eq, e, e', e''] at h
  exact add_right_cancel' h

/-- Four-relation certificate with explicitly reified cofactors. -/
theorem lcx4 (l : List K) (c1 c2 c3 c4 : Ex) {p1 q1 p2 q2 p3 q3 p4 q4 a b : K}
    {x y P1 Q1 P2 Q2 P3 Q3 P4 Q4 : Ex} (e1 : p1 = q1) (e2 : p2 = q2) (e3 : p3 = q3) (e4 : p4 = q4)
    [ha : Rf l x a] [hb : Rf l y b] [hp1 : Rf l P1 p1] [hq1 : Rf l Q1 q1]
    [hp2 : Rf l P2 p2] [hq2 : Rf l Q2 q2] [hp3 : Rf l P3 p3] [hq3 : Rf l Q3 q3]
    [hp4 : Rf l P4 p4] [hq4 : Rf l Q4 q4]
    (h : chk (.add x (.add (.add (.mul c1 Q1) (.mul c2 Q2)) (.add (.mul c3 Q3) (.mul c4 Q4))))
      (.add y (.add (.add (.mul c1 P1) (.mul c2 P2)) (.add (.mul c3 P3) (.mul c4 P4)))) = true
      := by decide +kernel) : a = b := by
  have h : x.ev l + (c1.ev l * Q1.ev l + c2.ev l * Q2.ev l + (c3.ev l * Q3.ev l + c4.ev l * Q4.ev l))
    = y.ev l + (c1.ev l * P1.ev l + c2.ev l * P2.ev l + (c3.ev l * P3.ev l + c4.ev l * P4.ev l)) :=
    chk_sound l h
  rw [ha.eq, hb.eq, hp1.eq, hq1.eq, hp2.eq, hq2.eq, hp3.eq, hq3.eq, hp4.eq, hq4.eq, e1, e2, e3, e4] at h
  exact add_right_cancel' h

/-- Shorthand for reified atoms. -/
abbrev X (i : Nat) : Ex := .var i
instance instPowEx : HPow Ex Nat Ex := ⟨Ex.pow⟩

/-- Product of powers read from the hexadecimal digits of `t`: digit `i` is the exponent of atom `i`. -/
def monEx : Nat → Nat → Nat → Ex
  | 0, _, _ => .num 1
  | k + 1, i, t => cond (Nat.beq (t % 16) 0) (monEx k (i + 1) (t / 16))
      (.mul (.pow (.var i) (t % 16)) (monEx k (i + 1) (t / 16)))

/-- One packed term in `m` atoms: the `m` low digits are exponents, the rest is `2 |c|`, plus one for a
negative coefficient `c`. -/
def termEx (m t : Nat) : Ex :=
  let h := t / 16 ^ m
  cond (Nat.beq (h % 2) 0) (.mul (.num (h / 2)) (monEx m 0 t)) (.neg (.mul (.num (h / 2)) (monEx m 0 t)))

/-- Every second entry, starting with the first (`true`) or the second (`false`). -/
def alt : Bool → List Nat → List Nat
  | _, [] => []
  | true, t :: ts => t :: alt false ts
  | false, _ :: ts => alt true ts

/-- Balanced sum of packed terms, halving the list `n` times. -/
def pkGo (m : Nat) : Nat → List Nat → Ex
  | 0, ts => ts.foldr (fun t e => .add (termEx m t) e) (.num 0)
  | _ + 1, [] => .num 0
  | n + 1, t :: ts => .add (pkGo m n (alt true (t :: ts))) (pkGo m n (alt false (t :: ts)))

/-- Cofactor polynomial given by packed terms. Its meaning is irrelevant to soundness. -/
def pk (m : Nat) (ts : List Nat) : Ex := pkGo m 8 ts

/-- Relations `p = q`, each with a cofactor `c`, stored as triples `(c, p, q)`. -/
def RelsHold (l : List K) : List (Ex × Ex × Ex) → Prop
  | [] => True
  | r :: rs => r.2.1.ev l = r.2.2.ev l ∧ RelsHold l rs

/-- `sum c * p`. -/
def relL : List (Ex × Ex × Ex) → Ex
  | [] => .num 0
  | r :: rs => .add (.mul r.1 r.2.1) (relL rs)

/-- `sum c * q`. -/
def relR : List (Ex × Ex × Ex) → Ex
  | [] => .num 0
  | r :: rs => .add (.mul r.1 r.2.2) (relR rs)

theorem rel_eq (l : List K) : ∀ rs, RelsHold l rs → (relL rs).ev l = (relR rs).ev l
  | [], _ => rfl
  | r :: rs, h => by
    show r.1.ev l * r.2.1.ev l + (relL rs).ev l = r.1.ev l * r.2.2.ev l + (relR rs).ev l
    rw [h.1, rel_eq l rs h.2]

/-- Ideal-membership certificate: `x = y` modulo the listed relations. -/
theorem cert (l : List K) (x y : Ex) (rs : List (Ex × Ex × Ex)) (hr : RelsHold l rs)
    (h : chk (.add x (relR rs)) (.add y (relL rs)) = true := by decide +kernel) :
    x.ev l = y.ev l := by
  have h : x.ev l + (relR rs).ev l = y.ev l + (relL rs).ev l := chk_sound l h
  rw [rel_eq l rs hr] at h; exact add_right_cancel' h
end Ring

end HigherRankBarrington
