import HigherRankBarrington.Ordered
/-
Concrete scalars: `Int` and `Rat`.

Core's `Rat.add`, `Rat.mul`, `mkRat` depend on the choice axiom. The `Rat` instance below
therefore uses the core type `Rat` and the core order on it, with addition and multiplication
rebuilt from a choice-free normaliser `mkQ`.
-/
universe u

namespace HigherRankBarrington
open CSemi CRing ORing

/-! ### Integers -/

instance instORingInt : ORing Int where
  nat := Int.ofNat
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  mul_add := Int.mul_add
  zero_add := Int.zero_add
  zero_mul := Int.zero_mul
  one_mul := Int.one_mul
  nat_succ := fun _ => rfl
  add_neg := Int.add_right_neg
  sub_eq := fun _ _ => rfl
  lt_irrefl := Int.lt_irrefl
  lt_trans := Int.lt_trans
  lt_tri := Int.lt_trichotomy
  le_iff := Int.le_iff_lt_or_eq
  add_lt_add_left := fun c h => Int.add_lt_add_left h c
  mul_pos := Int.mul_pos
  zero_lt_one := Int.zero_lt_one

/-! ### Rationals -/

/-- Choice-free normalised fraction `n / d`. -/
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

/-- `a` is represented by the fraction `n / d`. -/
def Rep (a : Rat) (n : Int) (d : Nat) : Prop := a.num * (d : Int) = n * (a.den : Int) ∧ 0 < d

theorem mkQ_rep (n : Int) (d : Nat) (h : 0 < d) : Rep (mkQ n d h) n d := by
  refine ⟨?_, h⟩
  show n / (Nat.gcd n.natAbs d : Int) * (d : Int) = n * ((d / Nat.gcd n.natAbs d : Nat) : Int)
  have h1 : (Nat.gcd n.natAbs d : Int) * (n / (Nat.gcd n.natAbs d : Int)) = n :=
    Int.mul_ediv_cancel' (Int.ofNat_dvd_left.2 (Nat.gcd_dvd_left _ _))
  have h2 : Nat.gcd n.natAbs d * (d / Nat.gcd n.natAbs d) = d :=
    Nat.mul_div_cancel' (Nat.gcd_dvd_right _ _)
  have h2 : (Nat.gcd n.natAbs d : Int) * ((d / Nat.gcd n.natAbs d : Nat) : Int) = (d : Int) :=
    congrArg Int.ofNat h2
  generalize (Nat.gcd n.natAbs d : Int) = g at *
  generalize ((d / Nat.gcd n.natAbs d : Nat) : Int) = e at *
  generalize n / g = m at *
  rw [← h1, ← h2]; exact ring_eq [g, e, m]

theorem den_pos (a : Rat) : (0 : Int) < (a.den : Int) :=
  Int.ofNat_lt.2 (Nat.pos_of_ne_zero a.den_nz)

theorem rat_den_dvd {a b : Rat} (h : a.num * (b.den : Int) = b.num * (a.den : Int)) :
    a.den ∣ b.den := by
  have h1 := congrArg Int.natAbs h
  rw [Int.natAbs_mul, Int.natAbs_mul] at h1
  have h2 : a.den ∣ a.num.natAbs * b.den := ⟨b.num.natAbs, by rw [Nat.mul_comm a.den]; exact h1⟩
  exact Nat.Coprime.dvd_of_dvd_mul_left (Nat.Coprime.symm a.reduced) h2

theorem rat_eq_of_cross {a b : Rat} (h : a.num * (b.den : Int) = b.num * (a.den : Int)) :
    a = b := by
  have hd : a.den = b.den := Nat.dvd_antisymm (rat_den_dvd h) (rat_den_dvd h.symm)
  have hb := den_pos b
  rw [hd] at h
  have hn : a.num = b.num := Int.eq_of_mul_eq_mul_right (Int.ne_of_gt hb) h
  cases a; cases b; cases hn; cases hd; rfl

theorem int_cancel {a b c : Int} (hc : 0 < c) (h : c * a = c * b) : a = b :=
  Int.eq_of_mul_eq_mul_left (Int.ne_of_gt hc) h

theorem Rep.pos {a : Rat} {n : Int} {d : Nat} (h : Rep a n d) : (0 : Int) < (d : Int) :=
  Int.ofNat_lt.2 h.2

/-- Two rationals represented by cross-equal fractions coincide. -/
theorem Rep.uniq {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e)
    (h : n * (e : Int) = m * (d : Int)) : a = b := by
  apply rat_eq_of_cross
  have p1 := ha.pos
  have p2 := hb.pos
  apply int_cancel p1
  apply int_cancel p2
  have h1 := ha.1
  have h2 := hb.1
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize (d : Int) = D at *
  generalize (e : Int) = E at *
  exact lc3 [a.num, b.num, A, B, D, E, n, m] (E * B) h1 (-(D * A)) h2 (A * B) h

theorem Rep.self (a : Rat) : Rep a a.num a.den := ⟨rfl, Nat.pos_of_ne_zero a.den_nz⟩

/-- Core's order on `Rat` in cross-multiplied form. -/
theorem rat_lt_iff (a b : Rat) : a < b ↔ a.num * (b.den : Int) < b.num * (a.den : Int) := by
  have ha := den_pos a
  have hb := den_pos b
  show Rat.blt a b = true ↔ _
  unfold Rat.blt
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize a.num = x
  generalize b.num = y
  split
  · next h =>
    have h := Bool.and_eq_true_iff.1 h
    have h1 : x < 0 := of_decide_eq_true h.1
    have h2 : 0 ≤ y := of_decide_eq_true h.2
    exact ⟨fun _ => Int.lt_of_lt_of_le (Int.mul_neg_of_neg_of_pos h1 hb)
      (Int.mul_nonneg h2 (Int.le_of_lt ha)), fun _ => rfl⟩
  · next h =>
    split
    · next h3 =>
      rw [h3, Int.zero_mul]
      refine ⟨fun h => Int.mul_pos (of_decide_eq_true h) ha, fun h => decide_eq_true ?_⟩
      exact Int.pos_of_mul_pos_left h ha
    · next h3 =>
      split
      · next h4 =>
        have h4 := Bool.and_eq_true_iff.1 h4
        have h5 : 0 < x := of_decide_eq_true h4.1
        have h6 : y ≤ 0 := of_decide_eq_true h4.2
        refine ⟨fun h => (nomatch h), fun h => ?_⟩
        have h7 := Int.mul_pos h5 hb
        have h8 := Int.mul_nonpos_of_nonpos_of_nonneg h6 (Int.le_of_lt ha)
        exact absurd (Int.lt_trans h7 h) (Int.not_lt.2 h8)
      · exact ⟨of_decide_eq_true, decide_eq_true⟩

/-- Order read off from arbitrary representing fractions. -/
theorem Rep.lt_iff {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    a < b ↔ n * (e : Int) < m * (d : Int) := by
  rw [rat_lt_iff]
  have p1 := ha.pos
  have p2 := hb.pos
  have q1 := den_pos a
  have q2 := den_pos b
  have h1 := ha.1
  have h2 := hb.1
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize (d : Int) = D at *
  generalize (e : Int) = E at *
  have e1 : D * E * (b.num * A - a.num * B) = A * B * (m * D - n * E) :=
    lc2 [a.num, b.num, A, B, D, E, n, m] (-(E * B)) h1 (D * A) h2
  constructor
  · intro h
    refine lt_of_sub (pos_of_mul (c := A * B) (ORing.mul_pos q1 q2) ?_)
    rw [← e1]; exact ORing.mul_pos (ORing.mul_pos p1 p2) (sub_pos h)
  · intro h
    refine lt_of_sub (pos_of_mul (c := D * E) (ORing.mul_pos p1 p2) ?_)
    rw [e1]; exact ORing.mul_pos (ORing.mul_pos q1 q2) (sub_pos h)

/-- Choice-free addition on `Rat`. -/
def ratAdd (a b : Rat) : Rat :=
  mkQ (a.num * (b.den : Int) + b.num * (a.den : Int)) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))

/-- Choice-free multiplication on `Rat`. -/
def ratMul (a b : Rat) : Rat :=
  mkQ (a.num * b.num) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))

/-- Choice-free inverse on `Rat`, with `0⁻¹ = 0`. -/
def ratInv (a : Rat) : Rat :=
  match a.num with
  | .ofNat 0 => mkQ 0 1 Nat.one_pos
  | .ofNat (k + 1) => mkQ (a.den : Int) (k + 1) (Nat.succ_pos k)
  | .negSucc k => mkQ (-(a.den : Int)) (k + 1) (Nat.succ_pos k)

theorem Rep.add {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    Rep (ratAdd a b) (n * (e : Int) + m * (d : Int)) (d * e) := by
  have h := mkQ_rep (a.num * (b.den : Int) + b.num * (a.den : Int)) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))
  refine ⟨?_, Nat.mul_pos ha.2 hb.2⟩
  have h : (ratAdd a b).num * ((a.den : Int) * (b.den : Int))
    = (a.num * (b.den : Int) + b.num * (a.den : Int)) * ((ratAdd a b).den : Int) := h.1
  show (ratAdd a b).num * ((d : Int) * (e : Int)) = _
  have q1 := den_pos a
  have q2 := den_pos b
  have h1 := ha.1
  have h2 := hb.1
  apply int_cancel (Int.mul_pos q1 q2)
  generalize (ratAdd a b).num = x at *
  generalize ((ratAdd a b).den : Int) = y at *
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize (d : Int) = D at *
  generalize (e : Int) = E at *
  exact lc3 [x, y, a.num, b.num, A, B, D, E, n, m] (D * E) h (y * E * B) h1 (y * D * A) h2

theorem Rep.mul {a b : Rat} {n m : Int} {d e : Nat} (ha : Rep a n d) (hb : Rep b m e) :
    Rep (ratMul a b) (n * m) (d * e) := by
  have h := mkQ_rep (a.num * b.num) (a.den * b.den)
    (Nat.mul_pos (Nat.pos_of_ne_zero a.den_nz) (Nat.pos_of_ne_zero b.den_nz))
  refine ⟨?_, Nat.mul_pos ha.2 hb.2⟩
  have h : (ratMul a b).num * ((a.den : Int) * (b.den : Int))
    = a.num * b.num * ((ratMul a b).den : Int) := h.1
  show (ratMul a b).num * ((d : Int) * (e : Int)) = _
  have q1 := den_pos a
  have q2 := den_pos b
  have h1 := ha.1
  have h2 := hb.1
  apply int_cancel (Int.mul_pos q1 q2)
  generalize (ratMul a b).num = x at *
  generalize ((ratMul a b).den : Int) = y at *
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize (d : Int) = D at *
  generalize (e : Int) = E at *
  exact lc3 [x, y, a.num, b.num, A, B, D, E, n, m] (D * E) h (y * b.num * E) h1
    (y * n * A) h2

theorem Rep.neg {a : Rat} {n : Int} {d : Nat} (ha : Rep a n d) : Rep (Rat.neg a) (-n) d := by
  refine ⟨?_, ha.2⟩
  have h := ha.1
  show -a.num * (d : Int) = -n * (a.den : Int)
  generalize (a.den : Int) = A at *
  generalize (d : Int) = D at *
  exact lc1 [a.num, A, D, n] (-1) h

/-- The rational `n / 1`. -/
def ratNat (n : Nat) : Rat := mkQ n 1 Nat.one_pos

theorem ratNat_rep (n : Nat) : Rep (ratNat n) n 1 := mkQ_rep _ _ _

theorem ratInv_mul (a : Rat) (h : a ≠ ratNat 0) : ratMul a (ratInv a) = ratNat 1 := by
  have ha := Rep.self a
  unfold ratInv
  split
  · next e =>
    exact absurd (Rep.uniq ha (ratNat_rep 0) (by rw [e]; exact (Int.zero_mul _).trans (Int.zero_mul _).symm)) h
  · next k e =>
    refine Rep.uniq (Rep.mul ha (mkQ_rep _ _ _)) (ratNat_rep 1) ?_
    rw [e]
    show Int.ofNat (k + 1) * (a.den : Int) * 1 = 1 * ((a.den : Int) * Int.ofNat (k + 1))
    exact ring_eq [Int.ofNat (k + 1), (a.den : Int)]
  · next k e =>
    refine Rep.uniq (Rep.mul ha (mkQ_rep _ _ _)) (ratNat_rep 1) ?_
    rw [e, Int.negSucc_eq]
    show -((k : Int) + 1) * -(a.den : Int) * 1 = 1 * ((a.den : Int) * ((k : Int) + 1))
    exact ring_eq [(k : Int), (a.den : Int)]

theorem rat_lt_tri (a b : Rat) : a < b ∨ a = b ∨ b < a := by
  cases Int.lt_trichotomy (a.num * (b.den : Int)) (b.num * (a.den : Int)) with
  | inl h => exact .inl ((rat_lt_iff a b).2 h)
  | inr h => cases h with
    | inl h => exact .inr (.inl (rat_eq_of_cross h))
    | inr h => exact .inr (.inr ((rat_lt_iff b a).2 h))

theorem rat_irrefl (a : Rat) : ¬ a < a := fun h => Int.lt_irrefl _ ((rat_lt_iff a a).1 h)

theorem rat_le_iff (a b : Rat) : a ≤ b ↔ (a < b ∨ a = b) := by
  show Rat.blt b a = false ↔ _
  constructor
  · intro h
    cases rat_lt_tri a b with
    | inl h' => exact .inl h'
    | inr h' => cases h' with
      | inl h' => exact .inr h'
      | inr h' =>
        have h' : Rat.blt b a = true := h'
        rw [h] at h'; exact nomatch h'
  · intro h
    cases h' : Rat.blt b a with
    | false => rfl
    | true =>
      have h' : b < a := h'
      cases h with
      | inr h => rw [h] at h'; exact absurd h' (rat_irrefl _)
      | inl h =>
        exact absurd (Int.lt_irrefl _) (fun k => k (Int.lt_trans ((rat_lt_iff a b).1 h)
          ((rat_lt_iff b a).1 h')))

theorem rat_lt_trans {a b c : Rat} (h : a < b) (h' : b < c) : a < c := by
  have h1 := (rat_lt_iff a b).1 h
  have h2 := (rat_lt_iff b c).1 h'
  refine (rat_lt_iff a c).2 ?_
  have qa := den_pos a
  have qb := den_pos b
  have qc := den_pos c
  generalize (a.den : Int) = A at *
  generalize (b.den : Int) = B at *
  generalize (c.den : Int) = C at *
  refine lt_of_sub (pos_of_mul (c := B) qb ?_)
  exact lt_shift [a.num, b.num, c.num, A, B, C]
    (add_pos (ORing.mul_pos qc (sub_pos h1)) (le_of_lt (ORing.mul_pos qa (sub_pos h2))))

instance instOFieldRat : OField Rat where
  add := ratAdd
  mul := ratMul
  neg := Rat.neg
  sub := fun a b => ratAdd a (Rat.neg b)
  inv := ratInv
  nat := ratNat
  add_assoc := fun a b c => by
    refine Rep.uniq (((Rep.self a).add (Rep.self b)).add (Rep.self c))
      ((Rep.self a).add ((Rep.self b).add (Rep.self c))) ?_
    show (_ * _ + _ * ((a.den : Int) * (b.den : Int))) * ((a.den : Int) * ((b.den : Int) * (c.den : Int)))
      = (_ * ((b.den : Int) * (c.den : Int)) + _) * ((a.den : Int) * (b.den : Int) * (c.den : Int))
    exact ring_eq [a.num, b.num, c.num, (a.den : Int), (b.den : Int), (c.den : Int)]
  add_comm := fun a b => by
    refine Rep.uniq ((Rep.self a).add (Rep.self b)) ((Rep.self b).add (Rep.self a)) ?_
    show _ * ((b.den : Int) * (a.den : Int)) = _ * ((a.den : Int) * (b.den : Int))
    exact ring_eq [a.num, b.num, (a.den : Int), (b.den : Int)]
  mul_assoc := fun a b c => by
    refine Rep.uniq (((Rep.self a).mul (Rep.self b)).mul (Rep.self c))
      ((Rep.self a).mul ((Rep.self b).mul (Rep.self c))) ?_
    show _ * ((a.den : Int) * ((b.den : Int) * (c.den : Int)))
      = _ * ((a.den : Int) * (b.den : Int) * (c.den : Int))
    exact ring_eq [a.num, b.num, c.num, (a.den : Int), (b.den : Int), (c.den : Int)]
  mul_comm := fun a b => by
    refine Rep.uniq ((Rep.self a).mul (Rep.self b)) ((Rep.self b).mul (Rep.self a)) ?_
    show _ * ((b.den : Int) * (a.den : Int)) = _ * ((a.den : Int) * (b.den : Int))
    exact ring_eq [a.num, b.num, (a.den : Int), (b.den : Int)]
  mul_add := fun a b c => by
    refine Rep.uniq ((Rep.self a).mul ((Rep.self b).add (Rep.self c)))
      (((Rep.self a).mul (Rep.self b)).add ((Rep.self a).mul (Rep.self c))) ?_
    show _ * ((a.den : Int) * (b.den : Int) * ((a.den : Int) * (c.den : Int)))
      = (_ * ((a.den : Int) * (c.den : Int)) + _ * ((a.den : Int) * (b.den : Int)))
        * ((a.den : Int) * ((b.den : Int) * (c.den : Int)))
    exact ring_eq [a.num, b.num, c.num, (a.den : Int), (b.den : Int), (c.den : Int)]
  zero_add := fun a => by
    refine Rep.uniq ((ratNat_rep 0).add (Rep.self a)) (Rep.self a) ?_
    show ((0 : Int) * (a.den : Int) + a.num * 1) * (a.den : Int) = a.num * (1 * (a.den : Int))
    exact ring_eq [a.num, (a.den : Int)]
  zero_mul := fun a => by
    refine Rep.uniq ((ratNat_rep 0).mul (Rep.self a)) (ratNat_rep 0) ?_
    show (0 : Int) * a.num * 1 = 0 * (1 * (a.den : Int))
    exact ring_eq [a.num, (a.den : Int)]
  one_mul := fun a => by
    refine Rep.uniq ((ratNat_rep 1).mul (Rep.self a)) (Rep.self a) ?_
    show (1 : Int) * a.num * (a.den : Int) = a.num * (1 * (a.den : Int))
    exact ring_eq [a.num, (a.den : Int)]
  nat_succ := fun n => by
    refine Rep.uniq (ratNat_rep (n + 1)) ((ratNat_rep n).add (ratNat_rep 1)) ?_
    show ((n : Int) + 1) * (1 * 1) = ((n : Int) * 1 + 1 * 1) * 1
    exact ring_eq [(n : Int)]
  add_neg := fun a => by
    refine Rep.uniq ((Rep.self a).add (Rep.self a).neg) (ratNat_rep 0) ?_
    show (a.num * (a.den : Int) + -a.num * (a.den : Int)) * 1 = 0 * ((a.den : Int) * (a.den : Int))
    exact ring_eq [a.num, (a.den : Int)]
  sub_eq := fun _ _ => rfl
  lt_irrefl := rat_irrefl
  lt_trans := rat_lt_trans
  lt_tri := rat_lt_tri
  le_iff := fun {a b} => rat_le_iff a b
  add_lt_add_left := fun {a b} c h => by
    refine (((Rep.self c).add (Rep.self a)).lt_iff ((Rep.self c).add (Rep.self b))).2 ?_
    have h := (rat_lt_iff a b).1 h
    have qc := den_pos c
    show _ * ((c.den : Int) * (b.den : Int)) < _ * ((c.den : Int) * (a.den : Int))
    exact lt_shift [a.num, b.num, c.num, (a.den : Int), (b.den : Int), (c.den : Int)]
      (ORing.mul_pos (ORing.mul_pos qc qc) (sub_pos h))
  mul_pos := fun {a b} ha hb => by
    have ha := ((ratNat_rep 0).lt_iff (Rep.self a)).1 ha
    have hb := ((ratNat_rep 0).lt_iff (Rep.self b)).1 hb
    refine ((ratNat_rep 0).lt_iff ((Rep.self a).mul (Rep.self b))).2 ?_
    have ha : (0 : Int) * (a.den : Int) < a.num * 1 := ha
    have hb : (0 : Int) * (b.den : Int) < b.num * 1 := hb
    show (0 : Int) * ((a.den : Int) * (b.den : Int)) < a.num * b.num * 1
    rw [Int.zero_mul, Int.mul_one] at *
    exact Int.mul_pos ha hb
  zero_lt_one := ((ratNat_rep 0).lt_iff (ratNat_rep 1)).2 (by decide)
  mul_inv := ratInv_mul

end HigherRankBarrington
