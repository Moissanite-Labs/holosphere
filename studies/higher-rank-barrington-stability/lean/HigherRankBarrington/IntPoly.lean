import HigherRankBarrington.Scalars
/-
Integer polynomials evaluated in an arbitrary commutative ring, and a kernel-checked positivity
test on rational intervals.

For `p` of degree `n`, `x` in `[a/d, b/d]`, `u = d x - a`, `v = b - d x` and `w = b - a = u + v`,
the value `(d w)^n p(x)` is a binary form in `u, v` with integer coefficients. If all of them are
positive, then `p(x)` is positive.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

section
variable {K : Type u} [CRing K]

/-- The ring map from the integers. -/
def ic : Int → K
  | .ofNat n => nat n
  | .negSucc n => -nat (n + 1)

theorem ic_subNatNat (m n : Nat) : ic (K := K) (Int.subNatNat m n) = nat m - nat n := by
  unfold Int.subNatNat
  cases h : n - m with
  | zero =>
    have h1 : m - n + n = m := Nat.sub_add_cancel (Nat.le_of_sub_eq_zero h)
    show nat (m - n) = _
    have h2 : (nat (m - n) : K) + nat n = nat m := by rw [← nat_add, h1]
    generalize (nat (m - n) : K) = a at *
    exact lc1 [a, nat n, nat m] 1 h2
  | succ k =>
    have h1 : k + 1 + m = n := by
      rw [← h]; exact Nat.sub_add_cancel (Nat.le_of_lt (Nat.lt_of_sub_eq_succ h))
    show -nat (k + 1) = _
    have h2 : (nat (k + 1) : K) + nat m = nat n := by rw [← nat_add, h1]
    generalize (nat (k + 1) : K) = a at *
    exact lc1 [a, nat n, nat m] (-1) h2

theorem ic_neg : ∀ a : Int, ic (K := K) (-a) = -ic a
  | .ofNat 0 => ring_eq (a := (nat 0 : K)) (b := -nat 0) []
  | .ofNat (_ + 1) => rfl
  | .negSucc n => ring_eq (a := (nat (n + 1) : K)) (b := - -nat (n + 1)) [nat (n + 1)]

theorem ic_add : ∀ a b : Int, ic (K := K) (a + b) = ic a + ic b
  | .ofNat m, .ofNat n => nat_add m n
  | .ofNat m, .negSucc n => by
    show ic (Int.subNatNat m (n + 1)) = nat m + -nat (n + 1)
    rw [ic_subNatNat, sub_eq]
  | .negSucc m, .ofNat n => by
    show ic (Int.subNatNat n (m + 1)) = -nat (m + 1) + nat n
    rw [ic_subNatNat]; exact ring_eq [nat n, nat (m + 1)]
  | .negSucc m, .negSucc n => by
    show -nat (m + n + 1 + 1) = -nat (m + 1) + -nat (n + 1)
    have h : m + n + 1 + 1 = (m + 1) + (n + 1) := by
      rw [Nat.add_assoc m 1, Nat.add_comm 1, Nat.add_assoc, Nat.add_assoc]
    rw [h, nat_add]; exact ring_eq [nat (m + 1), nat (n + 1)]

theorem ic_mul : ∀ a b : Int, ic (K := K) (a * b) = ic a * ic b
  | .ofNat m, .ofNat n => nat_mul m n
  | .ofNat m, .negSucc n => by
    show ic (-(Int.ofNat (m * (n + 1)))) = nat m * -nat (n + 1)
    rw [ic_neg]
    show -nat (m * (n + 1)) = _
    rw [nat_mul]; exact ring_eq [nat m, nat (n + 1)]
  | .negSucc m, .ofNat n => by
    show ic (-(Int.ofNat ((m + 1) * n))) = -nat (m + 1) * nat n
    rw [ic_neg]
    show -nat ((m + 1) * n) = _
    rw [nat_mul]; exact ring_eq [nat n, nat (m + 1)]
  | .negSucc m, .negSucc n => by
    show nat ((m + 1) * (n + 1)) = -nat (m + 1) * -nat (n + 1)
    rw [nat_mul]; exact ring_eq [nat (m + 1), nat (n + 1)]

/-- Horner value of an integer coefficient list, constant term first. -/
def peval : List Int → K → K
  | [], _ => 0
  | c :: cs, x => ic c + x * peval cs x

/-- Reified integer constant. -/
def icEx : Int → Ex
  | .ofNat n => .num n
  | .negSucc n => .neg (.num (n + 1))

/-- Reified Horner value. -/
def pevEx : List Int → Ex → Ex
  | [], _ => .num 0
  | c :: cs, x => .add (icEx c) (.mul x (pevEx cs x))

instance rfIc (l : List K) (a : Int) : Rf l (icEx a) (ic a) := ⟨by cases a <;> rfl⟩

theorem pevEx_ev (l : List K) (x : Ex) : ∀ p : List Int, (pevEx p x).ev l = peval p (x.ev l)
  | [] => rfl
  | c :: cs => by
    show (icEx c).ev l + x.ev l * (pevEx cs x).ev l = ic c + x.ev l * peval cs (x.ev l)
    rw [pevEx_ev l x cs, (rfIc l c).eq]

instance rfPeval (l : List K) (p : List Int) (a : K) (x : Ex) [h : Rf l x a] :
    Rf l (pevEx p x) (peval p a) := ⟨by rw [pevEx_ev, h.eq]⟩

/-- Coefficientwise sum. -/
def padd : List Int → List Int → List Int
  | [], q => q
  | a :: p, [] => a :: p
  | a :: p, b :: q => (a + b) :: padd p q

/-- Scalar multiple. -/
def psmul (k : Int) : List Int → List Int
  | [] => []
  | a :: p => k * a :: psmul k p

/-- Product of coefficient lists. -/
def pmul : List Int → List Int → List Int
  | [], _ => []
  | a :: p, q => padd (psmul a q) (0 :: pmul p q)

theorem peval_padd (x : K) : ∀ p q, peval (padd p q) x = peval p x + peval q x
  | [], q => (zero_add (peval q x)).symm
  | a :: p, [] => (add_zero' (peval (a :: p) x)).symm
  | a :: p, b :: q => by
    show ic (a + b) + x * peval (padd p q) x = (ic a + x * peval p x) + (ic b + x * peval q x)
    rw [ic_add, peval_padd x p q]; exact ring_eq [ic a, ic b, x, peval p x, peval q x]

theorem peval_psmul (k : Int) (x : K) : ∀ p, peval (psmul k p) x = ic k * peval p x
  | [] => (mul_zero' _).symm
  | a :: p => by
    show ic (k * a) + x * peval (psmul k p) x = ic k * (ic a + x * peval p x)
    rw [ic_mul, peval_psmul k x p]; exact ring_eq [ic a, ic k, x, peval p x]

theorem peval_pmul (x : K) : ∀ p q, peval (pmul p q) x = peval p x * peval q x
  | [], q => (zero_mul (peval q x)).symm
  | a :: p, q => by
    show peval (padd (psmul a q) (0 :: pmul p q)) x = (ic a + x * peval p x) * peval q x
    rw [peval_padd, peval_psmul]
    show _ + (nat 0 + x * peval (pmul p q) x) = _
    rw [peval_pmul x p q]; exact ring_eq [ic a, x, peval p x, peval q x]

/-- Binary form with coefficients `c_0 v^n + c_1 u v^(n-1) + ... + c_n u^n`. -/
def hev : List Int → K → K → K
  | [], _, _ => 0
  | c :: cs, y, z => ic c * npow z cs.length + y * hev cs y z

/-- Multiply a form by the linear form `p y + q z`. -/
def mulLin (p q : Int) (cs : List Int) : List Int :=
  padd (psmul q (cs ++ [0])) (psmul p (0 :: cs))

/-- The form `(d (y + z))^n`. -/
def dpow (d : Int) : Nat → List Int
  | 0 => [1]
  | n + 1 => mulLin d d (dpow d n)

/-- Numerator of `p` on `[a/d, b/d]` as a binary form in the two endpoint distances. -/
def bform (a b d : Int) : List Int → List Int
  | [] => []
  | c :: cs => padd (psmul c (dpow d cs.length)) (mulLin b a (bform a b d cs))

theorem length_psmul (k : Int) : ∀ p, (psmul k p).length = p.length
  | [] => rfl
  | _ :: p => congrArg Nat.succ (length_psmul k p)

theorem length_padd : ∀ p q, p.length = q.length → (padd p q).length = p.length
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], _ => rfl
  | _ :: p, _ :: q, h => congrArg Nat.succ (length_padd p q (Nat.succ.inj h))

theorem length_snoc : ∀ cs : List Int, (cs ++ [0]).length = cs.length + 1
  | [] => rfl
  | _ :: cs => congrArg Nat.succ (length_snoc cs)

theorem length_mulLin (p q : Int) (cs : List Int) : (mulLin p q cs).length = cs.length + 1 := by
  unfold mulLin
  rw [length_padd, length_psmul, length_snoc]
  rw [length_psmul, length_psmul, length_snoc]; rfl

theorem length_dpow (d : Int) : ∀ n, (dpow d n).length = n + 1
  | 0 => rfl
  | n + 1 => by
    show (mulLin d d (dpow d n)).length = _
    rw [length_mulLin, length_dpow d n]

theorem length_bform (a b d : Int) : ∀ p, (bform a b d p).length = p.length
  | [] => rfl
  | c :: cs => by
    show (padd (psmul c (dpow d cs.length)) (mulLin b a (bform a b d cs))).length = _
    have h1 := length_bform a b d cs
    rw [length_padd, length_psmul, length_dpow]; rfl
    rw [length_psmul, length_dpow, length_mulLin, h1]

variable (y z : K)

theorem hev_psmul (k : Int) : ∀ p, hev (psmul k p) y z = ic k * hev p y z
  | [] => (mul_zero' _).symm
  | c :: p => by
    show ic (k * c) * npow z (psmul k p).length + y * hev (psmul k p) y z
      = ic k * (ic c * npow z p.length + y * hev p y z)
    rw [length_psmul, ic_mul, hev_psmul k p]
    exact ring_eq [ic k, ic c, npow z p.length, y, hev p y z]

theorem hev_padd : ∀ p q, p.length = q.length → hev (padd p q) y z = hev p y z + hev q y z
  | [], [], _ => (zero_add _).symm
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | a :: p, b :: q, h => by
    have h := Nat.succ.inj h
    show ic (a + b) * npow z (padd p q).length + y * hev (padd p q) y z
      = (ic a * npow z p.length + y * hev p y z) + (ic b * npow z q.length + y * hev q y z)
    rw [length_padd p q h, ic_add, hev_padd p q h, ← h]
    exact ring_eq [ic a, ic b, npow z p.length, y, hev p y z, hev q y z]

theorem hev_snoc : ∀ cs, hev (cs ++ [0]) y z = z * hev cs y z
  | [] => ring_eq (a := (nat 0 : K) * nat 1 + y * nat 0) (b := z * nat 0) [y, z]
  | c :: cs => by
    show ic c * npow z (cs ++ [0]).length + y * hev (cs ++ [0]) y z
      = z * (ic c * npow z cs.length + y * hev cs y z)
    rw [length_snoc, hev_snoc cs]
    show ic c * (npow z cs.length * z) + _ = _
    exact ring_eq [ic c, npow z cs.length, y, z, hev cs y z]

theorem hev_mulLin (p q : Int) (cs : List Int) :
    hev (mulLin p q cs) y z = (ic p * y + ic q * z) * hev cs y z := by
  unfold mulLin
  rw [hev_padd, hev_psmul, hev_psmul, hev_snoc]
  · show _ + ic p * (nat 0 * npow z cs.length + y * hev cs y z) = _
    exact ring_eq [ic p, ic q, y, z, hev cs y z, npow z cs.length]
  · rw [length_psmul, length_psmul, length_snoc]; rfl

theorem hev_dpow (d : Int) : ∀ n, hev (dpow d n) y z = npow (ic d * (y + z)) n
  | 0 => ring_eq (a := (nat 1 : K) * nat 1 + y * nat 0) (b := nat 1) [y]
  | n + 1 => by
    show hev (mulLin d d (dpow d n)) y z = npow (ic d * (y + z)) n * (ic d * (y + z))
    rw [hev_mulLin, hev_dpow d n]
    exact ring_eq [ic d, y, z, npow (ic d * (y + z)) n]

theorem hev_bform (a b d : Int) (x : K) (h : ic b * y + ic a * z = ic d * (y + z) * x) :
    ∀ p, ic d * (y + z) * hev (bform a b d p) y z = npow (ic d * (y + z)) p.length * peval p x
  | [] => ring_eq (a := ic d * (y + z) * nat 0) (b := nat 1 * nat 0) [ic d, y, z]
  | c :: cs => by
    have ih := hev_bform a b d x h cs
    show _ * hev (padd (psmul c (dpow d cs.length)) (mulLin b a (bform a b d cs))) y z
      = npow (ic d * (y + z)) cs.length * (ic d * (y + z)) * (ic c + x * peval cs x)
    rw [hev_padd, hev_psmul, hev_mulLin, hev_dpow, h]
    · generalize ic d * (y + z) = D at *
      generalize npow D cs.length = N at *
      exact lc1 [ic c, x, D, N, hev (bform a b d cs) y z, peval cs x] (D * x) ih
    · rw [length_psmul, length_dpow, length_mulLin, length_bform]
end

/-- All coefficients are positive. -/
def allPos : List Int → Bool
  | [] => true
  | .ofNat (_ + 1) :: cs => allPos cs
  | _ => false

/-- Kernel test: `p` is positive on `[a/d, b/d]`. -/
def posOn (p : List Int) (a b d : Int) : Bool :=
  !p.isEmpty && decide (0 < d) && decide (a < b) && allPos (bform a b d p)

section
variable {K : Type u} [ORing K]

theorem npow_nonneg {z : K} (h : 0 ≤ z) : ∀ n, 0 ≤ npow z n
  | 0 => zero_le_one
  | n + 1 => mul_nonneg (npow_nonneg h n) h

theorem npow_pos {z : K} (h : 0 < z) : ∀ n, 0 < npow z n
  | 0 => zero_lt_one
  | n + 1 => mul_pos (npow_pos h n) h

theorem allPos_cons {c : Int} {cs : List Int} (h : allPos (c :: cs) = true) :
    (0 : K) < ic c ∧ allPos cs = true := by
  cases c with
  | ofNat n =>
    cases n with
    | zero => exact nomatch h
    | succ n => exact ⟨nat_pos n, h⟩
  | negSucc n => exact nomatch h

theorem hev_nonneg {y z : K} (hy : 0 ≤ y) (hz : 0 ≤ z) :
    ∀ cs, allPos cs = true → 0 ≤ hev cs y z
  | [], _ => le_refl _
  | _ :: cs, h =>
    add_nonneg (mul_nonneg (le_of_lt (allPos_cons h).1) (npow_nonneg hz _))
      (mul_nonneg hy (hev_nonneg hy hz cs (allPos_cons (K := K) h).2))

theorem hev_pos {y z : K} (hy : 0 ≤ y) (hz : 0 ≤ z) (h0 : 0 < y ∨ 0 < z) :
    ∀ cs, cs ≠ [] → allPos cs = true → 0 < hev cs y z
  | [], h, _ => absurd rfl h
  | [c], _, h => by
    have h1 := (allPos_cons (K := K) h).1
    show 0 < ic c * nat 1 + y * nat 0
    have e : ic c * nat 1 + y * nat 0 = ic c := ring_eq [ic c, y]
    rw [e]; exact h1
  | c :: c' :: cs, _, h => by
    have h1 := allPos_cons (K := K) h
    cases h0 with
    | inr h0 =>
      exact add_pos (mul_pos h1.1 (npow_pos h0 _)) (mul_nonneg hy (hev_nonneg hy hz _ h1.2))
    | inl h0 =>
      exact add_pos' (mul_nonneg (le_of_lt h1.1) (npow_nonneg hz _))
        (mul_pos h0 (hev_pos hy hz (.inl h0) (c' :: cs) (fun e => nomatch e) h1.2))

theorem ic_pos {a : Int} (h : 0 < a) : (0 : K) < ic a := by
  cases a with
  | ofNat n =>
    cases n with
    | zero => exact absurd h (Int.lt_irrefl _)
    | succ n => exact nat_pos n
  | negSucc n => exact absurd h (fun h => nomatch h)

theorem ic_lt {a b : Int} (h : a < b) : (ic a : K) < ic b := by
  have h1 : (0 : K) < ic (b + -a) := ic_pos (Int.sub_pos_of_lt h)
  rw [ic_add, ic_neg] at h1; exact lt_shift [ic a, ic b] h1

/-- Soundness of the positivity test. -/
theorem posOn_sound {p : List Int} {a b d : Int} (h : posOn p a b d = true) {x : K}
    (h1 : ic a ≤ ic d * x) (h2 : ic d * x ≤ ic b) : 0 < peval p x := by
  unfold posOn at h
  have h := Bool.and_eq_true_iff.1 h
  have k := Bool.and_eq_true_iff.1 h.1
  have k' := Bool.and_eq_true_iff.1 k.1
  have hd : (0 : K) < ic d := ic_pos (of_decide_eq_true k'.2)
  have hab : (ic a : K) < ic b := ic_lt (of_decide_eq_true k.2)
  have hy := sub_nonneg h1
  have hz := sub_nonneg h2
  have hs : 0 < (ic d * x - ic a) + (ic b - ic d * x) := lt_shift [ic a, ic b, ic d, x] hab
  have hD := mul_pos hd hs
  have e : ic b * (ic d * x - ic a) + ic a * (ic b - ic d * x)
    = ic d * ((ic d * x - ic a) + (ic b - ic d * x)) * x := ring_eq [ic a, ic b, ic d, x]
  have key := hev_bform (ic d * x - ic a) (ic b - ic d * x) a b d x e p
  have h0 : 0 < ic d * x - ic a ∨ 0 < ic b - ic d * x := by
    cases le_iff.1 hy with
    | inl h => exact .inl h
    | inr h => exact .inr (by rw [← h] at hs; exact lt_shift [ic b, ic d, x] hs)
  have hne : bform a b d p ≠ [] := by
    intro e
    have e2 := congrArg List.length e
    rw [length_bform] at e2
    cases p with
    | nil => exact nomatch k'.1
    | cons _ _ => exact nomatch e2
  have h3 := mul_pos hD (hev_pos hy hz h0 _ hne h.2)
  rw [key] at h3; exact pos_of_mul (npow_pos hD _) h3

/-- Positivity on a chain of adjacent intervals with common denominator `d`. -/
def posChain (p : List Int) (d a : Int) : List Int → Bool
  | [] => true
  | b :: bs => posOn p a b d && posChain p d b bs

/-- Last entry of a chain. -/
def lastOf (a : Int) : List Int → Int
  | [] => a
  | b :: bs => lastOf b bs

theorem posChain_sound {p : List Int} {d : Int} {x : K} : ∀ (bs : List Int) (a : Int), bs ≠ [] →
    posChain p d a bs = true → ic a ≤ ic d * x → ic d * x ≤ ic (lastOf a bs) → 0 < peval p x
  | [], _, h, _, _, _ => absurd rfl h
  | [b], a, _, h, h1, h2 => posOn_sound (Bool.and_eq_true_iff.1 h).1 h1 h2
  | b :: b' :: bs, a, _, h, h1, h2 => by
    have h := Bool.and_eq_true_iff.1 h
    cases lt_or_le (ic d * x) (ic b) with
    | inl h3 => exact posOn_sound h.1 h1 (le_of_lt h3)
    | inr h3 => exact posChain_sound (b' :: bs) b (fun e => nomatch e) h.2 h3 h2

theorem peval_neg_of {p : List Int} {x : K} (h : 0 < peval (psmul (-1) p) x) : peval p x < 0 := by
  rw [peval_psmul] at h
  have h : 0 < -nat (0 + 1) * peval p x := h
  exact lt_shift [peval p x] h

/-- Divided difference `(p(y) - p(x)) / (y - x)`. -/
def pdd : List Int → K → K → K
  | [], _, _ => 0
  | _ :: cs, x, y => peval cs y + x * pdd cs x y

theorem peval_sub (x y : K) : ∀ p, peval p y - peval p x = (y - x) * pdd p x y
  | [] => ring_eq (a := (nat 0 : K) - nat 0) (b := (y - x) * nat 0) [x, y]
  | c :: cs => by
    show ic c + y * peval cs y - (ic c + x * peval cs x) = (y - x) * (peval cs y + x * pdd cs x y)
    exact lc1 [ic c, x, y, peval cs x, peval cs y, pdd cs x y] x (peval_sub x y cs)

/-- Lower endpoint of `[l, _] * [a, b]` for `0 <= a <= b`. -/
def loMul (a b l : Int) : Int := cond (decide (0 ≤ l)) (l * a) (l * b)

/-- Upper endpoint of `[_, h] * [a, b]` for `0 <= a <= b`. -/
def hiMul (a b h : Int) : Int := cond (decide (0 ≤ h)) (h * b) (h * a)

/-- Horner enclosure of `d^n p(x)` for `d x` in `[a, b]`: scale, lower and upper end. -/
def pevalBox (a b d : Int) : List Int → Int × Int × Int
  | [] => (1, 0, 0)
  | c :: cs =>
    let r := pevalBox a b d cs
    (r.1 * d, c * (r.1 * d) + loMul a b r.2.1, c * (r.1 * d) + hiMul a b r.2.2)

/-- Lower end of an enclosure of `d^n` times the divided difference. -/
def pddBox (a b d : Int) : List Int → Int × Int
  | [] => (1, 0)
  | _ :: cs =>
    let r := pevalBox a b d cs
    let q := pddBox a b d cs
    (r.1 * q.1 * d, r.2.1 * q.1 * d + r.1 * loMul a b q.2)

theorem ic_le {a b : Int} (h : a ≤ b) : (ic a : K) ≤ ic b := by
  cases Int.le_iff_lt_or_eq.1 h with
  | inl h => exact le_of_lt (ic_lt h)
  | inr h => exact le_of_eq (congrArg ic h)

theorem loMul_le {a b l : Int} {t v : K} (hl : ic l ≤ v) (hat : ic a ≤ t) (htb : t ≤ ic b)
    (h0 : 0 ≤ t) : ic (loMul a b l) ≤ t * v := by
  unfold loMul
  have h1 : t * ic l ≤ t * v := mul_le_mul_left h0 hl
  refine le_trans ?_ h1
  cases hc : decide (0 ≤ l) with
  | true =>
    show ic (l * a) ≤ _
    have hp : (0 : K) ≤ ic l := ic_le (of_decide_eq_true hc)
    rw [ic_mul]; exact le_shift [ic l, ic a, t] (mul_nonneg hp (sub_nonneg hat))
  | false =>
    show ic (l * b) ≤ _
    have hn : l < 0 := Int.not_le.1 (of_decide_eq_false hc)
    have hp : (ic l : K) < 0 := ic_lt hn
    rw [ic_mul]; exact le_shift [ic l, ic b, t] (mul_nonneg (le_of_lt (sub_pos hp)) (sub_nonneg htb))

theorem hiMul_ge {a b h : Int} {t v : K} (hh : v ≤ ic h) (hat : ic a ≤ t) (htb : t ≤ ic b)
    (h0 : 0 ≤ t) : t * v ≤ ic (hiMul a b h) := by
  unfold hiMul
  have h1 : t * v ≤ t * ic h := mul_le_mul_left h0 hh
  refine le_trans h1 ?_
  cases hc : decide (0 ≤ h) with
  | true =>
    show _ ≤ ic (h * b)
    have hp : (0 : K) ≤ ic h := ic_le (of_decide_eq_true hc)
    rw [ic_mul]; exact le_shift [ic h, ic b, t] (mul_nonneg hp (sub_nonneg htb))
  | false =>
    show _ ≤ ic (h * a)
    have hn : h < 0 := Int.not_le.1 (of_decide_eq_false hc)
    have hp : (ic h : K) < 0 := ic_lt hn
    rw [ic_mul]; exact le_shift [ic h, ic a, t] (mul_nonneg (le_of_lt (sub_pos hp)) (sub_nonneg hat))

theorem pevalBox_sound {a b d : Int} {x : K} (hd : 0 < d) (h0 : 0 ≤ ic d * x)
    (h1 : ic a ≤ ic d * x) (h2 : ic d * x ≤ ic b) : ∀ p : List Int,
    0 < (pevalBox a b d p).1 ∧
    ic (pevalBox a b d p).2.1 ≤ ic (pevalBox a b d p).1 * peval p x ∧
    ic (pevalBox a b d p).1 * peval p x ≤ ic (pevalBox a b d p).2.2
  | [] => ⟨Int.zero_lt_one, le_of_eq (mul_zero' (nat 1 : K)).symm, le_of_eq (mul_zero' (nat 1 : K))⟩
  | c :: cs => by
    have ih := pevalBox_sound hd h0 h1 h2 cs
    refine ⟨Int.mul_pos ih.1 hd, ?_, ?_⟩
    · show ic (c * ((pevalBox a b d cs).1 * d) + loMul a b (pevalBox a b d cs).2.1)
        ≤ ic ((pevalBox a b d cs).1 * d) * (ic c + x * peval cs x)
      have h := loMul_le ih.2.1 h1 h2 h0
      rw [ic_add, ic_mul, ic_mul]
      exact le_shift [ic c, ic d, x, ic (pevalBox a b d cs).1, peval cs x,
        ic (loMul a b (pevalBox a b d cs).2.1)] h
    · show ic ((pevalBox a b d cs).1 * d) * (ic c + x * peval cs x)
        ≤ ic (c * ((pevalBox a b d cs).1 * d) + hiMul a b (pevalBox a b d cs).2.2)
      have h := hiMul_ge ih.2.2 h1 h2 h0
      rw [ic_add, ic_mul c, ic_mul _ d]
      exact le_shift [ic c, ic d, x, ic (pevalBox a b d cs).1, peval cs x,
        ic (hiMul a b (pevalBox a b d cs).2.2)] h

theorem pddBox_sound {a b d : Int} {x y : K} (hd : 0 < d) (hx0 : 0 ≤ ic d * x)
    (hx1 : ic a ≤ ic d * x) (hx2 : ic d * x ≤ ic b) (hy0 : 0 ≤ ic d * y)
    (hy1 : ic a ≤ ic d * y) (hy2 : ic d * y ≤ ic b) : ∀ p : List Int,
    0 < (pddBox a b d p).1 ∧ ic (pddBox a b d p).2 ≤ ic (pddBox a b d p).1 * pdd p x y
  | [] => ⟨Int.zero_lt_one, le_of_eq (mul_zero' (nat 1 : K)).symm⟩
  | c :: cs => by
    have ih := pddBox_sound hd hx0 hx1 hx2 hy0 hy1 hy2 cs
    have r := pevalBox_sound hd hy0 hy1 hy2 cs
    refine ⟨Int.mul_pos (Int.mul_pos r.1 ih.1) hd, ?_⟩
    show ic ((pevalBox a b d cs).2.1 * (pddBox a b d cs).1 * d
        + (pevalBox a b d cs).1 * loMul a b (pddBox a b d cs).2)
      ≤ ic ((pevalBox a b d cs).1 * (pddBox a b d cs).1 * d) * (peval cs y + x * pdd cs x y)
    have h := loMul_le ih.2 hx1 hx2 hx0
    have p1 : (0 : K) ≤ ic (pddBox a b d cs).1 := le_of_lt (ic_pos ih.1)
    have p2 : (0 : K) ≤ ic (pevalBox a b d cs).1 := le_of_lt (ic_pos r.1)
    have p3 : (0 : K) ≤ ic d := le_of_lt (ic_pos hd)
    have q1 := mul_nonneg (mul_nonneg p1 p3) (sub_nonneg r.2.1)
    have q2 := mul_nonneg p2 (sub_nonneg h)
    rw [ic_add, ic_mul, ic_mul, ic_mul, ic_mul, ic_mul]
    exact le_shift [ic d, x, ic (pevalBox a b d cs).1, ic (pevalBox a b d cs).2.1, ic (pddBox a b d cs).1,
      ic (loMul a b (pddBox a b d cs).2), peval cs y, pdd cs x y] (add_nonneg q1 q2)

/-- Kernel test: `p` is strictly increasing on `[a/d, b/d]`, where `0 <= a`. -/
def incOn (p : List Int) (a b d : Int) : Bool :=
  decide (0 < d) && decide (0 ≤ a) && decide (0 < (pddBox a b d p).2)

theorem incOn_sound {p : List Int} {a b d : Int} (h : incOn p a b d = true) {x y : K}
    (hx : ic a ≤ ic d * x) (hxy : x < y) (hy : ic d * y ≤ ic b) : peval p x < peval p y := by
  have h := Bool.and_eq_true_iff.1 h
  have k := Bool.and_eq_true_iff.1 h.1
  have hd := of_decide_eq_true k.1
  have ha : (0 : K) ≤ ic a := ic_le (of_decide_eq_true k.2)
  have hd' : (0 : K) < ic d := ic_pos hd
  have m := mul_pos hd' (sub_pos hxy)
  have hxy' : ic d * x < ic d * y := lt_shift [ic d, x, y] m
  have hx2 := le_trans (le_of_lt hxy') hy
  have hy1 := le_trans hx (le_of_lt hxy')
  have s := pddBox_sound hd (le_trans ha hx) hx hx2 (le_trans ha hy1) hy1 hy p
  have s1 : (0 : K) < ic (pddBox a b d p).2 := ic_pos (of_decide_eq_true h.2)
  have s2 := pos_of_mul (ic_pos s.1) (lt_of_lt_of_le s1 s.2)
  have s3 := mul_pos (sub_pos hxy) s2
  rw [← peval_sub] at s3; exact lt_of_sub s3

/-- Reflection `x -> -x` on coefficient lists. -/
def pflip : List Int → List Int
  | [] => []
  | c :: cs => c :: psmul (-1) (pflip cs)

theorem peval_pflip (x : K) : ∀ p, peval (pflip p) x = peval p (-x)
  | [] => rfl
  | c :: cs => by
    show ic c + x * peval (psmul (-1) (pflip cs)) x = ic c + -x * peval cs (-x)
    rw [peval_psmul, peval_pflip x cs]
    show ic c + x * (-nat (0 + 1) * _) = _
    exact ring_eq [ic c, x, peval cs (-x)]
end
end HigherRankBarrington
