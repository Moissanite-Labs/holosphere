import SpinorBarrington.WindowAndFormula
/-
Theorem H1.3a on the class `C10+` (`c = φ/2`), both branches, in the source's gauges.

* Negative branch (`d = -1/√5`, `tan (t/2) = 1/2`, `tan (u/2) = -2`): `U` and `V` have a common
  kernel, and on the quotient the integer norm `x ↦ |B x|`, `B = [[10, 2], [0, 3]]`, contracts both
  by a factor below `19/20`. Hence every product of `n + 1` letters is `O((19/20)^n)`.
* Positive branch (`d = 1/√5`, `tan (t/2) = -72729/100000`, `tan (u/2) = 324227/1000000`): an integer
  dual pair `X = A Aᵀ`, `Y = B Bᵀ` excludes every common quadratic Lyapunov norm at rate `≤ 109/100`.

Field of definition. In an orthonormal frame with rational half-angle tangents the entries of `U`
and `V` lie in `Q(√5, σ)`, `σ = 4 sin 36° = √(10 - 2√5)`, not in `Q(√5)`; the ring is `Tow`. Its sign
test reduces to comparisons in `Z[√5]`, hence to integer comparisons.
-/
universe u
set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace SpinorBarrington
open V3 Mat3

/-- `√5` in `Tow`. -/
def Tow.sqrt5 : Tow := ⟨0, 1, 0, 0⟩
/-- `4 g` for `g = (φ/2, 0, 0, sin 36°)`. -/
def gC10 : Quat Tow := ⟨⟨1, 1, 0, 0⟩, 0, 0, ⟨0, 0, 1, 0⟩⟩
theorem gC10_unit : gC10.nrm = 16 := by decide +kernel
/-- `(n² + m²)` times the rotation about the third axis with half-angle tangent `n / m`. -/
def halfAngle (n m : Int) : Mat3 Tow :=
  ⟨⟨m * m - n * n, 0, 0, 0⟩, ⟨-(2 * n * m), 0, 0, 0⟩, 0, ⟨2 * n * m, 0, 0, 0⟩,
   ⟨m * m - n * n, 0, 0, 0⟩, 0, 0, 0, ⟨m * m + n * n, 0, 0, 0⟩⟩

/-! ## From cleared integer data to gates over an ordered ring -/

/-- Integer data `40 a, 40 b, den P, den Q` (and `4 g = gC10`) satisfy the gate equations. -/
structure ScaledGate (a b : Quat Tow) (P Q : Mat3 Tow) (den : Nat) : Prop where
  ha : a.nrm = 1600
  hb : b.nrm = 1600
  closed : Quat.comm a b = gC10.smul 640000
  aw : a.w = 10 * gC10.w
  bw : b.w = 10 * gC10.w
  oP : P.T ⬝ P = Mat3.one.smul (CSemi.nat den * CSemi.nat den)
  dP : det3 P = CSemi.nat den * CSemi.nat den * CSemi.nat den
  oQ : Q.T ⬝ Q = Mat3.one.smul (CSemi.nat den * CSemi.nat den)
  dQ : det3 Q = CSemi.nat den * CSemi.nat den * CSemi.nat den
  av : (P ⬝ᵥ gC10.vec).smul 10 = a.vec.smul (CSemi.nat den)
  bv : (Q ⬝ᵥ gC10.vec).smul 10 = b.vec.smul (CSemi.nat den)

section Lift
variable {K : Type u}

/-- `a, b, g, P, Q` over `K` are the images of the integer data under `f`, divided by the scales. -/
structure Lift [CRing K] (f : Tow → K) (a' b' : Quat Tow) (P' Q' : Mat3 Tow) (den : Nat)
    (a b g : Quat K) (P Q : Mat3 K) : Prop where
  a : a.smul 40 = a'.map f
  b : b.smul 40 = b'.map f
  g : g.smul 4 = gC10.map f
  P : P.smul (CSemi.nat den) = P'.map f
  Q : Q.smul (CSemi.nat den) = Q'.map f

theorem vsmul_cancel [ORing K] {c : K} (hc : c ≠ 0) {u v : V3 K} (h : u.smul c = v.smul c) :
    u = v :=
  V3.ext' (cancel hc (congrArg V3.x h)) (cancel hc (congrArg V3.y h)) (cancel hc (congrArg V3.z h))
theorem msmul_cancel [ORing K] {c : K} (hc : c ≠ 0) {A B : Mat3 K} (h : A.smul c = B.smul c) :
    A = B :=
  Mat3.ext' (cancel hc (congrArg Mat3.a11 h)) (cancel hc (congrArg Mat3.a12 h))
    (cancel hc (congrArg Mat3.a13 h)) (cancel hc (congrArg Mat3.a21 h))
    (cancel hc (congrArg Mat3.a22 h)) (cancel hc (congrArg Mat3.a23 h))
    (cancel hc (congrArg Mat3.a31 h)) (cancel hc (congrArg Mat3.a32 h))
    (cancel hc (congrArg Mat3.a33 h))
theorem qsmul_cancel [ORing K] {c : K} (hc : c ≠ 0) {p q : Quat K} (h : p.smul c = q.smul c) :
    p = q :=
  Quat.ext' (cancel hc (congrArg Quat.w h)) (cancel hc (congrArg Quat.x h))
    (cancel hc (congrArg Quat.y h)) (cancel hc (congrArg Quat.z h))

section Hom
variable {R : Type} [CRing R] [CRing K] {f : R → K} (H : IsHom f)
include H
theorem map_qsmul (c : R) (p : Quat R) : (p.smul c).map f = (p.map f).smul (f c) := by
  refine Quat.ext' ?_ ?_ ?_ ?_ <;> exact H.mul _ _
theorem map_vsmul (c : R) (p : V3 R) : (p.smul c).map f = (p.map f).smul (f c) := by
  refine V3.ext' ?_ ?_ ?_ <;> exact H.mul _ _
theorem map_vadd (p q : V3 R) : (p.add q).map f = (p.map f).add (q.map f) := by
  refine V3.ext' ?_ ?_ ?_ <;> exact H.add _ _
theorem map_dot (p q : V3 R) : f (dot p q) = dot (p.map f) (q.map f) := by
  dsimp only [dot, V3.map]; rw [H.add, H.add, H.mul, H.mul, H.mul]
end Hom

theorem comm_smul [CRing K] (k : K) (p q : Quat K) :
    Quat.comm (p.smul k) (q.smul k) = (Quat.comm p q).smul (k * k * (k * k)) := by
  have m : ∀ (c d : K) (p q : Quat K), p.smul c ⋆ q.smul d = (p ⋆ q).smul (c * d) :=
    fun c d p q => by qring [c, d, p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
  have n : ∀ q : Quat K, (q.smul k).conj = q.conj.smul k := fun q => by
    qring [k, q.w, q.x, q.y, q.z]
  unfold Quat.comm; rw [m, n, n, m, m]

/-- Matrix data scaled by `d` with `Mᵀ M = d²`, `det M = d³` is a rotation. -/
theorem isRot_of_scaled [ORing K] {f : Tow → K} (H : IsHom f) {d : Nat} {P' : Mat3 Tow}
    {P : Mat3 K} (hd : (CSemi.nat d : K) ≠ 0) (h : P.smul (CSemi.nat d) = P'.map f)
    (o : P'.T ⬝ P' = Mat3.one.smul (CSemi.nat d * CSemi.nat d))
    (t : det3 P' = CSemi.nat d * CSemi.nat d * CSemi.nat d) : IsRot P := by
  have o1 := congrArg (Mat3.map f) o
  have t1 := congrArg f t
  rw [map_mul3 H, map_T3, map_smul3 H, map_one3 H, H.mul, H.nat, ← h] at o1
  rw [map_det3 H, H.mul, H.mul, H.nat, ← h] at t1
  generalize (CSemi.nat d : K) = k at *
  have kk : k * k ≠ 0 := fun e => (mul_eq_zero' e).elim hd hd
  refine ⟨msmul_cancel kk (Eq.trans ?_ o1), cancel (c := k * k * k)
    (fun e => (mul_eq_zero' e).elim kk hd) (Eq.trans ?_ (t1.trans (ring_eq [k])))⟩
  · mring [k, P.a11, P.a12, P.a13, P.a21, P.a22, P.a23, P.a31, P.a32, P.a33]
  · sring [k, P.a11, P.a12, P.a13, P.a21, P.a22, P.a23, P.a31, P.a32, P.a33]

/-- Cleared integer gate data give a commutator gate over every ordered ring containing them. -/
theorem Lift.isGate [ORing K] {r w : K} (hr : r * r = 5) (hw : w * w = 10 - 2 * r) (hw0 : 0 < w)
    {a' b' : Quat Tow} {P' Q' : Mat3 Tow} {den : Nat} (hd : (CSemi.nat den : K) ≠ 0)
    (S : ScaledGate a' b' P' Q' den) {a b g : Quat K} {P Q : Mat3 K}
    (L : Lift (Tow.ev r w) a' b' P' Q' den a b g P Q) : IsGate a b g P Q := by
  have H := Tow.ev_hom hr hw
  have n40 : (40 : K) ≠ 0 := ne_of_pos (lit_pos 40)
  have nrm1 : ∀ {q : Quat K} {q' : Quat Tow}, q.smul 40 = q'.map (Tow.ev r w) → q'.nrm = 1600 →
      q.nrm = 1 := fun {q q'} h h' => by
    have e := congrArg (Tow.ev r w) h'
    rw [map_qnrm H, ← h, map_lit H] at e
    refine cancel (c := (1600 : K)) (ne_of_pos (lit_pos 1600)) (Eq.trans ?_ (e.trans (ring_eq [])))
    sring [q.w, q.x, q.y, q.z]
  have re1 : ∀ {q : Quat K} {q' : Quat Tow}, q.smul 40 = q'.map (Tow.ev r w) →
      q'.w = 10 * gC10.w → q.w = g.w := fun {q q'} h h' => by
    have e := congrArg (Tow.ev r w) h'
    rw [H.mul, map_lit H] at e
    have e1 : 40 * q.w = Tow.ev r w q'.w := congrArg Quat.w h
    have e2 : 4 * g.w = Tow.ev r w gC10.w := congrArg Quat.w L.g
    rw [← e1, ← e2] at e
    exact cancel n40 (e.trans (ring_eq [g.w]))
  have ax1 : ∀ {q : Quat K} {q' : Quat Tow} {M : Mat3 K} {M' : Mat3 Tow},
      q.smul 40 = q'.map (Tow.ev r w) → M.smul (CSemi.nat den) = M'.map (Tow.ev r w) →
      (M' ⬝ᵥ gC10.vec).smul 10 = q'.vec.smul (CSemi.nat den) → M ⬝ᵥ g.vec = q.vec :=
    fun {q q' M M'} h hM h' => by
      have e := congrArg (V3.map (Tow.ev r w)) h'
      rw [map_vsmul H, map_vsmul H, map_mulVec3 H, H.nat, map_lit H, ← hM,
        show gC10.vec.map (Tow.ev r w) = (g.smul 4).vec from congrArg Quat.vec L.g.symm,
        show q'.vec.map (Tow.ev r w) = (q.smul 40).vec from congrArg Quat.vec h.symm] at e
      generalize (CSemi.nat den : K) = k at *
      refine vsmul_cancel (c := 40 * k) (fun z => (mul_eq_zero' z).elim n40 hd)
        (Eq.trans ?_ (e.trans ?_))
      · vring [k, M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, g.x, g.y, g.z]
      · vring [k, q.x, q.y, q.z]
  refine ⟨nrm1 L.a S.ha, nrm1 L.b S.hb, isRot_of_scaled H hd L.P S.oP S.dP,
    isRot_of_scaled H hd L.Q S.oQ S.dQ, ?_, re1 L.a S.aw, re1 L.b S.bw, ax1 L.a L.P S.av,
    ax1 L.b L.Q S.bv, ?_⟩
  · have e := congrArg (Quat.map (Tow.ev r w)) S.closed
    rw [map_comm H, map_qsmul H, ← L.a, ← L.b, ← L.g, map_lit H] at e
    refine qsmul_cancel (c := (2560000 : K)) (ne_of_pos (lit_pos 2560000)) (Eq.trans ?_ (e.trans ?_))
    · rw [comm_smul, show (40 * 40 * (40 * 40) : K) = 2560000 from ring_eq []]
    · qring [g.w, g.x, g.y, g.z]
  · intro e
    have e1 : g.z = 0 := congrArg V3.z e
    have e2 : 4 * g.z = Tow.ev r w gC10.z := congrArg Quat.z L.g
    have e3 : Tow.ev r w gC10.z = w := by
      show (CSemi.nat 0 + CSemi.nat 0 * r) + (CSemi.nat 1 + CSemi.nat 0 * r) * w = w
      exact ring_eq [r, w]
    rw [e1, e3] at e2
    exact ne_of_pos hw0 (e2.symm.trans (ring_eq []))

theorem adMat_smul [CRing K] (k : K) (q : Quat K) : adMat (q.smul k) = (adMat q).smul (k * k) := by
  mring [k, q.w, q.x, q.y, q.z]
/-- `gateU` and `gateV` are homogeneous of degree `6` in `(a, b)` and `1` in the gauge. -/
theorem gateUV_smul [CRing K] (k m : K) (a b : Quat K) (P : Mat3 K) :
    gateU (a.smul k) (b.smul k) (P.smul m) = (gateU a b P).smul (k * k * k * k * (k * k) * m) ∧
    gateV (a.smul k) (b.smul k) (P.smul m) = (gateV a b P).smul (k * k * k * k * (k * k) * m) := by
  have e2 : ∀ q : Quat K, (q.smul k).conj = q.conj.smul k := fun q => by
    qring [k, q.w, q.x, q.y, q.z]
  have e3 : ∀ q : Quat K, (q.smul k).nrm = k * k * q.nrm := fun q => by
    sring [k, q.w, q.x, q.y, q.z]
  have e4 : ∀ (A : Mat3 K) (n : K), (A.smul (k * k)).sub (Mat3.one.smul (k * k * n)) =
      (A.sub (Mat3.one.smul n)).smul (k * k) := fun A n => by
    mring [k, n, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
  have e5 : ∀ (c d : K) (A B : Mat3 K), A.smul c ⬝ B.smul d = (A ⬝ B).smul (c * d) :=
    fun c d A B => by
      mring [c, d, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12,
        B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
  have e6 : ∀ (p q : Quat K), p.smul k ⋆ q.smul k = (p ⋆ q).smul (k * k) := fun p q => by
    qring [k, p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
  have e7 : ∀ (c d : K) (A : Mat3 K), (A.smul c).smul d = A.smul (d * c) := fun c d A => by
    mring [c, d, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
  unfold gateU gateV
  constructor
  · rw [e6, e2, e3, adMat_smul, adMat_smul, e4, e5, e5,
      show k * k * (k * k) * (k * k) * m = k * k * k * k * (k * k) * m from ring_eq [k, m]]
  · rw [e3, adMat_smul, adMat_smul, e4, e5, e5, e7, e7,
      show k * k * a.nrm * (k * k * (k * k) * m) = k * k * k * k * (k * k) * m * a.nrm from
        ring_eq [k, m, a.nrm]]

/-- The lifted Jacobians, cleared by `den`, are the images of the integer Jacobians. -/
theorem Lift.jacobians [ORing K] {f : Tow → K} (H : IsHom f) {a' b' : Quat Tow} {P' Q' : Mat3 Tow}
    {den : Nat} {U' V' : Mat3 Tow}
    (J : gateU a' b' P' = U'.smul 4096000000 ∧ gateV a' b' Q' = V'.smul 4096000000)
    {a b g : Quat K} {P Q : Mat3 K} (L : Lift f a' b' P' Q' den a b g P Q) :
    (gateU a b P).smul (CSemi.nat den) = U'.map f ∧ (gateV a b Q).smul (CSemi.nat den) = V'.map f := by
  have e : ∀ (k : K) (A : Mat3 K), (A.smul k).smul 4096000000 =
      A.smul (40 * 40 * 40 * 40 * (40 * 40) * k) := fun k A => by
    mring [k, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
  have h1 := congrArg (Mat3.map f) J.1
  have h2 := congrArg (Mat3.map f) J.2
  rw [map_gateU H, map_smul3 H, map_lit H, ← L.a, ← L.b, ← L.P, (gateUV_smul _ _ _ _ _).1] at h1
  rw [map_gateV H, map_smul3 H, map_lit H, ← L.a, ← L.b, ← L.Q, (gateUV_smul _ _ _ _ _).2] at h2
  exact ⟨msmul_cancel (ne_of_pos (lit_pos 4096000000)) ((e _ _).trans h1),
    msmul_cancel (ne_of_pos (lit_pos 4096000000)) ((e _ _).trans h2)⟩
end Lift

/-! ## Binary quadratic forms -/

/-- `2 × 2` matrices. -/
structure Mat2 (K : Type u) where
  a : K
  b : K
  c : K
  d : K

section Q2
variable {K : Type u}
/-- `x u² + 2 y u v + z v²`. -/
def q2 [CRing K] (x y z u v : K) : K := x * (u * u) + 2 * y * (u * v) + z * (v * v)
/-- Sylvester's criterion in dimension two. -/
theorem q2_pos [ORing K] {x y z u v : K} (h1 : 0 < x) (h2 : 0 < x * z - y * y)
    (h : u ≠ 0 ∨ v ≠ 0) : 0 < q2 x y z u v := by
  refine pos_of_mul_pos h1 ?_
  have e : x * q2 x y z u v = (x * u + y * v) * (x * u + y * v) + (x * z - y * y) * (v * v) := by
    unfold q2; exact ring_eq [x, y, z, u, v]
  rw [e]
  cases eq_or_ne v 0 with
  | inr hv => exact add_nn_pos (sq_nn _) (pos_mul h2 (sq_pos hv))
  | inl hv =>
    have hu : u ≠ 0 := h.elim id fun k => absurd hv k
    rw [hv]
    exact pos_of_eq (pos_mul (pos_mul h1 h1) (sq_pos hu)) (ring_eq [x, y, z, u])
theorem q2_nn [ORing K] {x y z : K} (h1 : 0 < x) (h2 : 0 < x * z - y * y) (u v : K) :
    0 ≤ q2 x y z u v := by
  cases eq_or_ne u 0 with
  | inr hu => exact .inl (q2_pos h1 h2 (.inl hu))
  | inl hu => cases eq_or_ne v 0 with
    | inr hv => exact .inl (q2_pos h1 h2 (.inr hv))
    | inl hv => rw [hu, hv]; exact .inr (by unfold q2; exact ring_eq [x, y, z])

/-- The norm form `|B x|²` for `B = [[10, 2], [0, 3]]`, i.e. `BᵀB = [[100, 20], [20, 13]]`. -/
def qB [CRing K] (u v : K) : K :=
  (10 * u + 2 * v) * (10 * u + 2 * v) + (3 * v) * (3 * v)
theorem qB_eq [CRing K] (u v : K) : qB u v = q2 100 20 13 u v := by
  unfold qB q2; exact ring_eq [u, v]

/-- Entries of `k BᵀB - l Mᵀ BᵀB M`. -/
def gapA [CRing K] (k l : K) (M : Mat2 K) : K :=
  k * 100 - l * (100 * (M.a * M.a) + 40 * (M.a * M.c) + 13 * (M.c * M.c))
/-- Off-diagonal entry. -/
def gapB [CRing K] (k l : K) (M : Mat2 K) : K :=
  k * 20 - l * (100 * (M.a * M.b) + 20 * (M.a * M.d + M.b * M.c) + 13 * (M.c * M.d))
/-- Second diagonal entry. -/
def gapC [CRing K] (k l : K) (M : Mat2 K) : K :=
  k * 13 - l * (100 * (M.b * M.b) + 40 * (M.b * M.d) + 13 * (M.d * M.d))
theorem gap_eq [CRing K] (k l : K) (M : Mat2 K) (u v : K) :
    k * qB u v - l * qB (M.a * u + M.b * v) (M.c * u + M.d * v) =
      q2 (gapA k l M) (gapB k l M) (gapC k l M) u v := by
  unfold qB q2 gapA gapB gapC; exact ring_eq [k, l, M.a, M.b, M.c, M.d, u, v]
end Q2

/-! ## Trace duality -/

section Duality
variable {K : Type u}
/-- `X` is positive definite (as a quadratic form). -/
def PosDef [ORing K] (H : Mat3 K) : Prop := ∀ x : V3 K, x ≠ V3.zero → 0 < dot x (H ⬝ᵥ x)
/-- The Loewner order on quadratic forms. -/
def LoewnerLe [ORing K] (A B : Mat3 K) : Prop := ∀ x : V3 K, dot x (A ⬝ᵥ x) ≤ dot x (B ⬝ᵥ x)
/-- Sylvester's leading principal minors are positive. -/
def Sylvester3 [ORing K] (W : Mat3 K) : Prop :=
  0 < W.a11 ∧ 0 < W.a11 * W.a22 - W.a12 * W.a12 ∧ 0 < det3 W
/-- `k (U X Uᵀ + V Y Vᵀ) - l (X + Y)`. -/
def dualGap [CRing K] (k l : K) (U V X Y : Mat3 K) : Mat3 K :=
  (((U ⬝ X ⬝ U.T).add (V ⬝ Y ⬝ V.T)).smul k).sub ((X.add Y).smul l)

/-- `tr (H M Mᵀ)` is the sum of the values of the form `H` on the columns of `M`. -/
theorem tr_gram [CRing K] (H M : Mat3 K) : tr3 (H ⬝ (M ⬝ M.T)) =
    dot M.col1 (H ⬝ᵥ M.col1) + dot M.col2 (H ⬝ᵥ M.col2) + dot M.col3 (H ⬝ᵥ M.col3) := by
  sring [H.a11, H.a12, H.a13, H.a21, H.a22, H.a23, H.a31, H.a32, H.a33,
    M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem gram_conj [CRing K] (U M : Mat3 K) : U ⬝ (M ⬝ M.T) ⬝ U.T = (U ⬝ M) ⬝ (U ⬝ M).T := by
  rw [T_mul, ← mul_assoc3, ← mul_assoc3, mul_assoc3 (U ⬝ M)]
theorem congr_form [CRing K] (U H : Mat3 K) (x : V3 K) :
    dot x ((U.T ⬝ H ⬝ U) ⬝ᵥ x) = dot (U ⬝ᵥ x) (H ⬝ᵥ (U ⬝ᵥ x)) := by
  rw [mulVec_mul, mulVec_mul, dot_mulVec, T_T]
theorem smul_form [CRing K] (c : K) (H : Mat3 K) (x : V3 K) :
    dot x (H.smul c ⬝ᵥ x) = c * dot x (H ⬝ᵥ x) := by
  sring [c, H.a11, H.a12, H.a13, H.a21, H.a22, H.a23, H.a31, H.a32, H.a33, x.x, x.y, x.z]
theorem PosDef.nn [ORing K] {H : Mat3 K} (h : PosDef H) (x : V3 K) : 0 ≤ dot x (H ⬝ᵥ x) := by
  have z : dot V3.zero (H ⬝ᵥ V3.zero) = 0 := by
    sring [H.a11, H.a12, H.a13, H.a21, H.a22, H.a23, H.a31, H.a32, H.a33]
  cases eq_or_ne x.x 0 with
  | inr k => exact .inl (h x fun e => k (congrArg V3.x e))
  | inl k1 => cases eq_or_ne x.y 0 with
    | inr k => exact .inl (h x fun e => k (congrArg V3.y e))
    | inl k2 => cases eq_or_ne x.z 0 with
      | inr k => exact .inl (h x fun e => k (congrArg V3.z e))
      | inl k3 => rw [show x = V3.zero from V3.ext' k1 k2 k3, z]; exact .inr rfl

/-- If `H` is positive definite and the symmetric matrix `W` has positive leading minors then
`tr (H W) > 0`. The proof is the division-free `L D Lᵀ` decomposition of `W`. -/
theorem tr_pos [ORing K] {H W : Mat3 K} (hH : PosDef H) (hs : W.T = W) (hW : Sylvester3 W) :
    0 < tr3 (H ⬝ W) := by
  obtain ⟨p, q, s, q', t, u, s', u', v⟩ := W
  have e1 : q' = q := congrArg Mat3.a12 hs
  have e2 : s' = s := congrArg Mat3.a13 hs
  have e3 : u' = u := congrArg Mat3.a23 hs
  subst e1 e2 e3
  obtain ⟨h1, h2, h3⟩ := hW
  have h1 : 0 < p := h1
  have h2 : 0 < p * t - q' * q' := h2
  refine pos_of_mul_pos (pos_mul h1 h2) ?_
  have k1 := nn_mul (.inl h2) (hH.nn ⟨p, q', s'⟩)
  have k2 := hH.nn ⟨0, p * t - q' * q', p * u' - q' * s'⟩
  have k3 := pos_mul (pos_mul h1 h3) (hH ⟨0, 0, 1⟩ fun e => ne_of_pos one_pos (congrArg V3.z e))
  refine pos_of_eq (add_nn_pos (nn_add k1 k2) k3) ?_
  sring [H.a11, H.a12, H.a13, H.a21, H.a22, H.a23, H.a31, H.a32, H.a33, p, q', s', t, u', v]

theorem dualGap_symm [CRing K] (k l : K) (U V A B : Mat3 K) :
    (dualGap k l U V (A ⬝ A.T) (B ⬝ B.T)).T = dualGap k l U V (A ⬝ A.T) (B ⬝ B.T) := by
  have g : ∀ M : Mat3 K, (M ⬝ M.T).T = M ⬝ M.T := fun M => by rw [T_mul, T_T]
  have l1 : ∀ (c d : K) (A B C D : Mat3 K), (((A.add B).smul c).sub ((C.add D).smul d)).T =
      ((A.T.add B.T).smul c).sub ((C.T.add D.T).smul d) := fun _ _ _ _ _ _ => rfl
  unfold dualGap
  rw [gram_conj, gram_conj, l1, g, g, g, g]

/-- **Trace duality (cleared form).** If `W = k (U X Uᵀ + V Y Vᵀ) - l (X + Y)` has positive leading
minors, with `X = A Aᵀ`, `Y = B Bᵀ`, then no positive definite `H` satisfies both
`k Uᵀ H U ≤ l H` and `k Vᵀ H V ≤ l H`: summing the two over the columns of `A` and `B` gives
`tr (H W) ≤ 0`. -/
theorem trace_duality_scaled [ORing K] {k l : K} {U V A B : Mat3 K}
    (hW : Sylvester3 (dualGap k l U V (A ⬝ A.T) (B ⬝ B.T))) {H : Mat3 K} (hH : PosDef H)
    (hU : ∀ x, k * dot (U ⬝ᵥ x) (H ⬝ᵥ (U ⬝ᵥ x)) ≤ l * dot x (H ⬝ᵥ x))
    (hV : ∀ x, k * dot (V ⬝ᵥ x) (H ⬝ᵥ (V ⬝ᵥ x)) ≤ l * dot x (H ⬝ᵥ x)) : False := by
  have h := tr_pos hH (dualGap_symm k l U V A B) hW
  have lin : ∀ C D E F : Mat3 K, tr3 (H ⬝ (((C.add D).smul k).sub ((E.add F).smul l))) =
      k * (tr3 (H ⬝ C) + tr3 (H ⬝ D)) - l * (tr3 (H ⬝ E) + tr3 (H ⬝ F)) := fun C D E F => by
    sring [k, l, H.a11, H.a12, H.a13, H.a21, H.a22, H.a23, H.a31, H.a32, H.a33,
      C.a11, C.a12, C.a13, C.a21, C.a22, C.a23, C.a31, C.a32, C.a33,
      D.a11, D.a12, D.a13, D.a21, D.a22, D.a23, D.a31, D.a32, D.a33,
      E.a11, E.a12, E.a13, E.a21, E.a22, E.a23, E.a31, E.a32, E.a33,
      F.a11, F.a12, F.a13, F.a21, F.a22, F.a23, F.a31, F.a32, F.a33]
  unfold dualGap at h
  rw [gram_conj, gram_conj, lin, tr_gram, tr_gram, tr_gram, tr_gram] at h
  have c1 : ∀ M N : Mat3 K, (M ⬝ N).col1 = M ⬝ᵥ N.col1 := fun _ _ => rfl
  have c2 : ∀ M N : Mat3 K, (M ⬝ N).col2 = M ⬝ᵥ N.col2 := fun _ _ => rfl
  have c3 : ∀ M N : Mat3 K, (M ⬝ N).col3 = M ⬝ᵥ N.col3 := fun _ _ => rfl
  rw [c1, c2, c3, c1, c2, c3] at h
  have s := nn_add (nn_add (nn_add (sub_nonneg (hU A.col1)) (sub_nonneg (hU A.col2)))
    (sub_nonneg (hU A.col3))) (nn_add (nn_add (sub_nonneg (hV B.col1)) (sub_nonneg (hV B.col2)))
    (sub_nonneg (hV B.col3)))
  revert h s
  generalize dot (U ⬝ᵥ A.col1) (H ⬝ᵥ (U ⬝ᵥ A.col1)) = p1
  generalize dot (U ⬝ᵥ A.col2) (H ⬝ᵥ (U ⬝ᵥ A.col2)) = p2
  generalize dot (U ⬝ᵥ A.col3) (H ⬝ᵥ (U ⬝ᵥ A.col3)) = p3
  generalize dot (V ⬝ᵥ B.col1) (H ⬝ᵥ (V ⬝ᵥ B.col1)) = p4
  generalize dot (V ⬝ᵥ B.col2) (H ⬝ᵥ (V ⬝ᵥ B.col2)) = p5
  generalize dot (V ⬝ᵥ B.col3) (H ⬝ᵥ (V ⬝ᵥ B.col3)) = p6
  generalize dot A.col1 (H ⬝ᵥ A.col1) = q1
  generalize dot A.col2 (H ⬝ᵥ A.col2) = q2
  generalize dot A.col3 (H ⬝ᵥ A.col3) = q3
  generalize dot B.col1 (H ⬝ᵥ B.col1) = q4
  generalize dot B.col2 (H ⬝ᵥ B.col2) = q5
  generalize dot B.col3 (H ⬝ᵥ B.col3) = q6
  intro h s
  exact ORing.lt_irrefl (0 : K) (pos_of_eq (add_pos_nn h s)
    (ring_eq [k, l, p1, p2, p3, p4, p5, p6, q1, q2, q3, q4, q5, q6]))

/-- **Trace duality.** If `U X Uᵀ + V Y Vᵀ - r² (X + Y) > 0` with `X = A Aᵀ`, `Y = B Bᵀ`, then there
is no `H > 0` with `Uᵀ H U ≤ r² H` and `Vᵀ H V ≤ r² H`. (`H` need not be assumed symmetric.) -/
theorem trace_duality [ORing K] {r : K} {U V A B : Mat3 K}
    (hW : Sylvester3 (dualGap 1 (r * r) U V (A ⬝ A.T) (B ⬝ B.T))) :
    ¬ ∃ H : Mat3 K, PosDef H ∧ LoewnerLe (U.T ⬝ H ⬝ U) (H.smul (r * r)) ∧
      LoewnerLe (V.T ⬝ H ⬝ V) (H.smul (r * r)) := by
  intro ⟨H, hH, hU, hV⟩
  have o : ∀ y : K, 1 * y = y := CSemi.one_mul
  refine trace_duality_scaled hW hH (fun x => ?_) (fun x => ?_)
  · have h := hU x
    rw [congr_form, smul_form] at h; rw [o]; exact h
  · have h := hV x
    rw [congr_form, smul_form] at h; rw [o]; exact h
end Duality

/-! ## Contraction of a quotient seminorm and products of letters -/

section Words
variable {K : Type u}
/-- `u vᵀ`. -/
def outer [CRing K] (u v : V3 K) : Mat3 K :=
  ⟨u.x * v.x, u.x * v.y, u.x * v.z, u.y * v.x, u.y * v.y, u.y * v.z, u.z * v.x, u.z * v.y, u.z * v.z⟩
theorem outer_mulVec [CRing K] (u v x : V3 K) : outer u v ⬝ᵥ x = u.smul (dot v x) := by
  unfold outer; vring [u.x, u.y, u.z, v.x, v.y, v.z, x.x, x.y, x.z]
/-- The seminorm `x ↦ |B (r₁ · x, r₂ · x)|²`. -/
def qNorm [CRing K] (r1 r2 x : V3 K) : K := qB (dot r1 x) (dot r2 x)
theorem qNorm_nn [ORing K] (r1 r2 x : V3 K) : 0 ≤ qNorm r1 r2 x :=
  nn_add (sq_nn _) (sq_nn _)
/-- One step: `L` acts on the quotient by `M`, and the Sylvester minors of `k BᵀB - l Mᵀ BᵀB M` are
positive. -/
theorem step_bound [ORing K] {k l : K} {L : Mat3 K} {M : Mat2 K} {r1 r2 : V3 K}
    (t1 : L.T ⬝ᵥ r1 = (r1.smul M.a).add (r2.smul M.b))
    (t2 : L.T ⬝ᵥ r2 = (r1.smul M.c).add (r2.smul M.d))
    (g1 : 0 < gapA k l M) (g2 : 0 < gapA k l M * gapC k l M - gapB k l M * gapB k l M) (x : V3 K) :
    l * qNorm r1 r2 (L ⬝ᵥ x) ≤ k * qNorm r1 r2 x := by
  have e : ∀ c d : K, dot ((r1.smul c).add (r2.smul d)) x = c * dot r1 x + d * dot r2 x :=
    fun c d => by sring [c, d, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, x.x, x.y, x.z]
  refine le_of_diff (q2_nn g1 g2 (dot r1 x) (dot r2 x)) ?_
  unfold qNorm
  rw [dot_mulVec, dot_mulVec, t1, t2, e, e]
  exact gap_eq _ _ _ _ _

/-- The action of a word: `true` applies `U`, `false` applies `V`; the head acts last. -/
def word [CRing K] (U V : Mat3 K) : List Bool → V3 K → V3 K
  | [], x => x
  | true :: s, x => U ⬝ᵥ word U V s x
  | false :: s, x => V ⬝ᵥ word U V s x
/-- Powers of a scalar. -/
def kpow [CRing K] (c : K) : Nat → K
  | 0 => 1
  | n + 1 => c * kpow c n
theorem kpow_pos [ORing K] {c : K} (h : 0 < c) : ∀ n, 0 < kpow c n
  | 0 => one_pos
  | n + 1 => pos_mul h (kpow_pos h n)

/-- If each letter contracts the seminorm `N` by `l N(L x) ≤ k N(x)`, every word of length `n`
satisfies `lⁿ N(w x) ≤ kⁿ N(x)`. -/
theorem word_bound [ORing K] {k l : K} (hk : 0 < k) (hl : 0 < l) {U V : Mat3 K} {N : V3 K → K}
    (hU : ∀ x, l * N (U ⬝ᵥ x) ≤ k * N x) (hV : ∀ x, l * N (V ⬝ᵥ x) ≤ k * N x) (x : V3 K) :
    ∀ w : List Bool, kpow l w.length * N (word U V w x) ≤ kpow k w.length * N x
  | [] => le_refl' _
  | c :: w => by
    have ih := word_bound hk hl hU hV x w
    have go : ∀ y : V3 K, l * N y ≤ k * N (word U V w x) →
        kpow l (w.length + 1) * N y ≤ kpow k (w.length + 1) * N x := fun y hy => by
      refine le_of_diff (nn_add (nn_mul (.inl (kpow_pos hl w.length)) (sub_nonneg hy))
        (nn_mul (.inl hk) (sub_nonneg ih))) ?_
      show k * kpow k w.length * N x - l * kpow l w.length * N y = _
      generalize kpow l w.length = p
      generalize kpow k w.length = q
      generalize N (word U V w x) = m
      exact ring_eq [k, l, p, q, m, N x, N y]
    cases c with
    | true => exact go _ (hU _)
    | false => exact go _ (hV _)
end Words

namespace NegBranch
/-- `40 a`. -/
def a : Quat Tow := ⟨⟨10, 10, 0, 0⟩, ⟨10, -10, 0, 0⟩, ⟨0, 0, 5, 1⟩, ⟨0, 0, 0, 2⟩⟩
/-- `40 b`. -/
def b : Quat Tow := ⟨⟨10, 10, 0, 0⟩, ⟨10, -10, 0, 0⟩, ⟨0, 0, -5, -1⟩, ⟨0, 0, 0, -2⟩⟩
/-- `40 P₀`, `P₀ = [N, A × N, A]` the ungauged frame. -/
def P₀ : Mat3 Tow := ⟨⟨0, 0, 0, 0⟩, ⟨0, 0, 10, 2⟩, ⟨0, 0, 0, -4⟩,
   ⟨0, 0, 0, -4⟩, ⟨0, 8, 0, 0⟩, ⟨20, 4, 0, 0⟩,
   ⟨0, 0, 10, 2⟩, ⟨20, -4, 0, 0⟩, ⟨0, 8, 0, 0⟩⟩
/-- `40 Q₀`, `Q₀ = [N, B × N, B]`. -/
def Q₀ : Mat3 Tow := ⟨⟨0, 0, 0, 0⟩, ⟨0, 0, -10, -2⟩, ⟨0, 0, 0, -4⟩,
   ⟨0, 0, 0, -4⟩, ⟨0, 8, 0, 0⟩, ⟨-20, -4, 0, 0⟩,
   ⟨0, 0, 10, 2⟩, ⟨20, -4, 0, 0⟩, ⟨0, -8, 0, 0⟩⟩
/-- The common denominator. -/
def den : Nat := 200
/-- `den · P`. -/
def P : Mat3 Tow := ⟨⟨0, 0, 40, 8⟩, ⟨0, 0, 30, 6⟩, ⟨0, 0, 0, -20⟩,
   ⟨0, 32, 0, -12⟩, ⟨0, 24, 0, 16⟩, ⟨100, 20, 0, 0⟩,
   ⟨80, -16, 30, 6⟩, ⟨60, -12, -40, -8⟩, ⟨0, 40, 0, 0⟩⟩
/-- `den · Q`. -/
def Q : Mat3 Tow := ⟨⟨0, 0, 40, 8⟩, ⟨0, 0, 30, 6⟩, ⟨0, 0, 0, -20⟩,
   ⟨0, -32, 0, 12⟩, ⟨0, -24, 0, -16⟩, ⟨-100, -20, 0, 0⟩,
   ⟨-80, 16, -30, -6⟩, ⟨-60, 12, 40, 8⟩, ⟨0, -40, 0, 0⟩⟩
/-- `den · U`. -/
def U : Mat3 Tow := ⟨⟨90, -30, 0, -8⟩, ⟨-120, 40, 0, -6⟩, ⟨0, 0, 0, 20⟩,
   ⟨-40, 24, -30, -12⟩, ⟨-30, 18, 40, 16⟩, ⟨100, -60, 0, 0⟩,
   ⟨0, -32, -30, 6⟩, ⟨0, -24, 40, -8⟩, ⟨0, 80, 0, 0⟩⟩
/-- `den · V`. -/
def V : Mat3 Tow := ⟨⟨0, -60, 20, -4⟩, ⟨0, 80, 15, -3⟩, ⟨0, 0, -50, 10⟩,
   ⟨0, -16, -15, 3⟩, ⟨0, -12, 20, -4⟩, ⟨0, 40, 0, 0⟩,
   ⟨0, -32, -30, 6⟩, ⟨0, -24, 40, -8⟩, ⟨0, 80, 0, 0⟩⟩

/-- `a, b` are unit and conjugate to `g`, `P, Q` are rotations taking the axis of `g` to those of
`a, b`, and `[a, b] = g`, all cleared of denominators. -/
theorem scaled_gate : ScaledGate a b P Q den := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel
/-- `a · b = d (1 - c²)` with `d = -1/√5`: cleared by `5 = √5 √5`. -/
theorem branch : 5 * dot a.vec b.vec = -(Tow.sqrt5 * dot a.vec a.vec) := by decide +kernel
/-- The gauge is `tan (t/2) = 1/2`, `tan (u/2) = -2`. -/
theorem gauge : P.smul 200 = (P₀ ⬝ halfAngle 1 2).smul (CSemi.nat den) ∧
    Q.smul 200 = (Q₀ ⬝ halfAngle (-2) 1).smul (CSemi.nat den) := by decide +kernel
/-- `U` and `V` are the gate Jacobians (`gateU`, `gateV` are homogeneous of degree `6` in `a, b`). -/
theorem jacobians : gateU a b P = U.smul 4096000000 ∧ gateV a b Q = V.smul 4096000000 := by
  decide +kernel

/-- `25 π`: the quotient map onto the orthogonal complement of the common kernel. -/
def r1 : V3 Tow := ⟨⟨0, 4, 0, 0⟩, ⟨0, 3, 0, 0⟩, ⟨0, -10, 0, 0⟩⟩
/-- Second row of `25 π`. -/
def r2 : V3 Tow := ⟨⟨-15, 0, 0, 0⟩, ⟨20, 0, 0, 0⟩, ⟨0, 0, 0, 0⟩⟩
/-- `200 M_U`: the action of `U` on the quotient. -/
def MU : Mat2 Tow := ⟨⟨-30, 98, 0, -8⟩, ⟨40, -24, 32, -14⟩, ⟨120, -40, 30, 0⟩, ⟨90, -30, 40, 16⟩⟩
/-- `200 M_V`. -/
def MV : Mat2 Tow := ⟨⟨0, 68, 20, -4⟩, ⟨80, 0, 17, -17⟩, ⟨-80, 0, 15, -15⟩, ⟨0, -60, 20, -4⟩⟩
/-- Common kernel vector. -/
def ker : V3 Tow := ⟨8, 6, 5⟩

theorem common_kernel : U ⬝ᵥ ker = V3.zero ∧ V ⬝ᵥ ker = V3.zero ∧ dot r1 ker = 0 ∧ dot r2 ker = 0 := by
  decide +kernel
/-- `π U = M_U π` and `π V = M_V π`. -/
theorem intertwine :
    (U.T ⬝ᵥ r1 = (r1.smul MU.a).add (r2.smul MU.b) ∧ U.T ⬝ᵥ r2 = (r1.smul MU.c).add (r2.smul MU.d)) ∧
    (V.T ⬝ᵥ r1 = (r1.smul MV.a).add (r2.smul MV.b) ∧ V.T ⬝ᵥ r2 = (r1.smul MV.c).add (r2.smul MV.d)) := by
  decide +kernel
/-- **Sylvester certificate for `U`**: both leading minors of
`(19/20)² BᵀB - M_Uᵀ BᵀB M_U` (cleared by `400 · 200²`) are positive. -/
theorem sylvester_U : Tow.Pos (gapA 14440000 400 MU) ∧
    Tow.Pos (gapA 14440000 400 MU * gapC 14440000 400 MU -
      gapB 14440000 400 MU * gapB 14440000 400 MU) := by decide +kernel
/-- **Sylvester certificate for `V`.** -/
theorem sylvester_V : Tow.Pos (gapA 14440000 400 MV) ∧
    Tow.Pos (gapA 14440000 400 MV * gapC 14440000 400 MV -
      gapB 14440000 400 MV * gapB 14440000 400 MV) := by decide +kernel
/-- The same certificates at the smaller rate `93/100 < 19/20`, which gives a strict bound on the
joint spectral radius. -/
theorem sylvester_strict : (Tow.Pos (gapA 345960000 10000 MU) ∧
    Tow.Pos (gapA 345960000 10000 MU * gapC 345960000 10000 MU -
      gapB 345960000 10000 MU * gapB 345960000 10000 MU)) ∧
    Tow.Pos (gapA 345960000 10000 MV) ∧
    Tow.Pos (gapA 345960000 10000 MV * gapC 345960000 10000 MV -
      gapB 345960000 10000 MV * gapB 345960000 10000 MV) := by decide +kernel
/-- `625 U = c₁ ⊗ r₁ + c₂ ⊗ r₂` with `cᵢ = U rᵢ`, and the same for `V`: both factor through `π`. -/
theorem factor : U.smul 625 = (outer (U ⬝ᵥ r1) r1).add (outer (U ⬝ᵥ r2) r2) ∧
    V.smul 625 = (outer (V ⬝ᵥ r1) r1).add (outer (V ⬝ᵥ r2) r2) := by decide +kernel
/-- Sylvester certificate for `|L x|² ≤ 64 |B π x|²` with `L = U` or `V` (cleared by `625²`). -/
theorem bound_cert (c : Bool) :
    Tow.Pos (2500000000 - nsq (cond c U V ⬝ᵥ r1)) ∧
    Tow.Pos ((2500000000 - nsq (cond c U V ⬝ᵥ r1)) * (325000000 - nsq (cond c U V ⬝ᵥ r2)) -
      (500000000 - dot (cond c U V ⬝ᵥ r1) (cond c U V ⬝ᵥ r2)) *
      (500000000 - dot (cond c U V ⬝ᵥ r1) (cond c U V ⬝ᵥ r2))) := by
  cases c <;> decide +kernel
/-- `625 |x|² = (r₁·x)² + (r₂·x)² + 5 (ker·x)²`. -/
theorem parseval : ((outer r1 r1).add (outer r2 r2)).add ((outer ker ker).smul 5) =
    Mat3.one.smul 625 := by decide +kernel

/-! ### Consequences over any ordered ring containing `√5` and `σ` -/

section Real
variable {K : Type u} [ORing K] {r w : K}

/-- One integer letter, at rate `(l' / l)^(1/2)` encoded by `k = 40000 l'`. -/
theorem letter (hr : r * r = 5) (h0 : 0 < r) (hw : w * w = 10 - 2 * r) (hw0 : 0 < w)
    {k l : Tow} {L : Mat3 Tow} {M : Mat2 Tow} {L' : Mat3 K} {l1 k1 : K}
    (hL : L'.smul 200 = L.map (Tow.ev r w))
    (t : L.T ⬝ᵥ r1 = (r1.smul M.a).add (r2.smul M.b) ∧ L.T ⬝ᵥ r2 = (r1.smul M.c).add (r2.smul M.d))
    (g : Tow.Pos (gapA k l M) ∧ Tow.Pos (gapA k l M * gapC k l M - gapB k l M * gapB k l M))
    (hk : Tow.ev r w k = 40000 * k1) (hl : Tow.ev r w l = l1) (x : V3 K) :
    l1 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (L' ⬝ᵥ x) ≤
      k1 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x := by
  have H := Tow.ev_hom hr hw
  have P := fun {z : Tow} (h : Tow.Pos z) => Tow.ev_pos hr h0 hw hw0 h
  let M' : Mat2 K := ⟨Tow.ev r w M.a, Tow.ev r w M.b, Tow.ev r w M.c, Tow.ev r w M.d⟩
  have tr : ∀ {q : V3 Tow} {c d : Tow}, L.T ⬝ᵥ q = (r1.smul c).add (r2.smul d) →
      (L.map (Tow.ev r w)).T ⬝ᵥ q.map (Tow.ev r w) = ((r1.map (Tow.ev r w)).smul (Tow.ev r w c)).add
        ((r2.map (Tow.ev r w)).smul (Tow.ev r w d)) := fun h => by
    have e := congrArg (V3.map (Tow.ev r w)) h
    rw [map_mulVec3 H, map_vadd H, map_vsmul H, map_vsmul H] at e; exact e
  have h2 : Tow.ev r w 2 = 2 := H.nat 2
  have h13 : Tow.ev r w 13 = 13 := H.nat 13
  have h20 : Tow.ev r w 20 = 20 := H.nat 20
  have h40 : Tow.ev r w 40 = 40 := H.nat 40
  have h100 : Tow.ev r w 100 = 100 := H.nat 100
  have eA : Tow.ev r w (gapA k l M) = gapA (Tow.ev r w k) (Tow.ev r w l) M' := by
    unfold gapA
    rw [H.sub, H.mul, H.mul, H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, h13, h40, h100]
  have eB : Tow.ev r w (gapB k l M) = gapB (Tow.ev r w k) (Tow.ev r w l) M' := by
    unfold gapB
    rw [H.sub, H.mul, H.mul, H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, H.add, H.mul, H.mul,
      h13, h20, h100]
  have eC : Tow.ev r w (gapC k l M) = gapC (Tow.ev r w k) (Tow.ev r w l) M' := by
    unfold gapC
    rw [H.sub, H.mul, H.mul, H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, h13, h40, h100]
  have g1 := P g.1
  have g2 := P g.2
  rw [H.sub, H.mul, H.mul, eA, eB, eC] at g2
  rw [eA] at g1
  have s := step_bound (M := M') (tr t.1) (tr t.2) g1 g2 x
  have sc : ∀ y : V3 K, qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (y.smul 200) =
      40000 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) y := fun y => by
    have d : ∀ z : V3 K, dot z (y.smul 200) = 200 * dot z y := fun z => by
      sring [z.x, z.y, z.z, y.x, y.y, y.z]
    unfold qNorm qB
    rw [d, d]
    exact ring_eq [dot (r1.map (Tow.ev r w)) y, dot (r2.map (Tow.ev r w)) y]
  rw [← hL, smul_mulVec, sc, hk, hl] at s
  refine le_of_sub_nonneg (nn_of_mul_nn (lit_pos 40000) (nn_of_eq (sub_nonneg s) ?_))
  generalize qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (L' ⬝ᵥ x) = p
  generalize qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x = q
  exact ring_eq [l1, k1, p, q]

/-- `625 |L x|² ≤ N(x)` for both letters, `N(x) = |B (25 π x)|²`. -/
theorem letter_norm (hr : r * r = 5) (h0 : 0 < r) (hw : w * w = 10 - 2 * r) (hw0 : 0 < w)
    (c : Bool) {L' : Mat3 K} (hL : L'.smul 200 = (cond c U V).map (Tow.ev r w)) (x : V3 K) :
    625 * nsq (L' ⬝ᵥ x) ≤ qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x := by
  have H := Tow.ev_hom hr hw
  have P := fun {z : Tow} (h : Tow.Pos z) => Tow.ev_pos hr h0 hw hw0 h
  have f0 : (cond c U V).smul 625 =
      (outer (cond c U V ⬝ᵥ r1) r1).add (outer (cond c U V ⬝ᵥ r2) r2) := by
    cases c
    · exact factor.2
    · exact factor.1
  have g := bound_cert c
  revert f0 g hL
  generalize cond c U V = L
  intro hL f0 g
  have mo : ∀ u v : V3 Tow, (outer u v).map (Tow.ev r w) =
      outer (u.map (Tow.ev r w)) (v.map (Tow.ev r w)) := fun u v => by
    refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.mul _ _
  have f1 := congrArg (Mat3.map (Tow.ev r w)) f0
  rw [map_smul3 H, map_add3 H, mo, mo, map_lit H, ← hL] at f1
  have f2 := congrArg (fun A : Mat3 K => A ⬝ᵥ x) f1
  rw [add_mulVec, outer_mulVec, outer_mulVec, smul_mulVec, smul_mulVec] at f2
  have g1 := P g.1
  have g2 := P g.2
  unfold nsq at g1 g2
  rw [H.sub, map_dot H, map_lit H] at g1
  rw [H.sub, H.mul, H.mul, H.sub, H.sub, H.sub, map_dot H, map_dot H, map_dot H, map_lit H,
    map_lit H, map_lit H] at g2
  revert f2 g1 g2
  generalize (L ⬝ᵥ r1).map (Tow.ev r w) = c1
  generalize (L ⬝ᵥ r2).map (Tow.ev r w) = c2
  generalize r1.map (Tow.ev r w) = s1
  generalize r2.map (Tow.ev r w) = s2
  intro f2 g1 g2
  have q := q2_nn g1 g2 (dot s1 x) (dot s2 x)
  have n : ∀ (y : V3 K), nsq ((y.smul 200).smul 625) = 15625000000 * nsq y := fun y => by
    sring [y.x, y.y, y.z]
  have m := congrArg nsq f2
  rw [n] at m
  have e : nsq ((c1.smul (dot s1 x)).add (c2.smul (dot s2 x))) = dot c1 c1 * (dot s1 x * dot s1 x) +
      2 * dot c1 c2 * (dot s1 x * dot s2 x) + dot c2 c2 * (dot s2 x * dot s2 x) := by
    generalize dot s1 x = u
    generalize dot s2 x = v
    sring [c1.x, c1.y, c1.z, c2.x, c2.y, c2.z, u, v]
  rw [e] at m
  refine le_of_sub_nonneg (nn_of_mul_nn (lit_pos 25000000) (nn_of_eq q ?_))
  unfold qNorm qB q2
  revert m
  generalize nsq (L' ⬝ᵥ x) = z
  generalize dot s1 x = u
  generalize dot s2 x = v
  generalize dot c1 c1 = a1
  generalize dot c1 c2 = a2
  generalize dot c2 c2 = a3
  intro m
  exact lc1 [z, u, v, a1, a2, a3] (-1) m

/-- `N(x) ≤ 65625 |x|²`. -/
theorem qNorm_le (hr : r * r = 5) (hw : w * w = 10 - 2 * r) (x : V3 K) :
    qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x ≤ 65625 * nsq x := by
  have H := Tow.ev_hom hr hw
  have mo : ∀ u v : V3 Tow, (outer u v).map (Tow.ev r w) =
      outer (u.map (Tow.ev r w)) (v.map (Tow.ev r w)) := fun u v => by
    refine Mat3.ext' ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact H.mul _ _
  have p1 := congrArg (Mat3.map (Tow.ev r w)) parseval
  rw [map_add3 H, map_add3 H, map_smul3 H, map_smul3 H, map_one3 H, mo, mo, mo, map_lit H,
    map_lit H] at p1
  have p2 := congrArg (fun A : Mat3 K => dot x (A ⬝ᵥ x)) p1
  rw [smul_form, add_mulVec, add_mulVec, smul_mulVec, outer_mulVec, outer_mulVec, outer_mulVec,
    one_mulVec] at p2
  revert p2
  generalize r1.map (Tow.ev r w) = s1
  generalize r2.map (Tow.ev r w) = s2
  generalize ker.map (Tow.ev r w) = s3
  intro p2
  have e : dot x (((s1.smul (dot s1 x)).add (s2.smul (dot s2 x))).add ((s3.smul (dot s3 x)).smul 5)) =
      dot s1 x * dot s1 x + dot s2 x * dot s2 x + 5 * (dot s3 x * dot s3 x) := by
    generalize h1 : dot s1 x = u
    generalize h2 : dot s2 x = v
    generalize h3 : dot s3 x = t
    have k : dot x (((s1.smul u).add (s2.smul v)).add ((s3.smul t).smul 5)) =
        u * dot s1 x + v * dot s2 x + 5 * (t * dot s3 x) := by
      sring [s1.x, s1.y, s1.z, s2.x, s2.y, s2.z, s3.x, s3.y, s3.z, x.x, x.y, x.z, u, v, t]
    rw [k, h1, h2, h3]
  rw [e] at p2
  unfold qNorm qB nsq
  revert p2
  generalize dot s1 x = u
  generalize dot s2 x = v
  generalize dot s3 x = t
  generalize dot x x = z
  intro p2
  -- `105 (u² + v²) - (100 u² + 40 u v + 13 v²) = 5 (u - 4 v)² + 12 v²`
  exact le_of_diff (nn_add (nn_add (nn_mul (.inl (lit_pos 5)) (sq_nn (u - 4 * v)))
    (nn_mul (.inl (lit_pos 12)) (sq_nn v))) (nn_mul (.inl (lit_pos 525)) (sq_nn t)))
    (lc1 [u, v, t, z] (-105) p2)

/-- **Theorem H1.3a, negative branch.** For the gate `[a, b] = g` on the class `C10+` with
`d = -1/√5` in the source's gauge:
* it is a commutator gate (`IsGate`);
* `U` and `V` contract the seminorm `N(x) = |B (25 π x)|²` by the factor `(19/20)²`;
* every product of `n + 1` letters from `{U, V}` satisfies
  `|w x|² ≤ 105 ((93/100)²)ⁿ |x|²`, so `ρ_*(U, V) ≤ 93/100 < 19/20`. -/
theorem contraction (hr : r * r = 5) (h0 : 0 < r) (hw : w * w = 10 - 2 * r) (hw0 : 0 < w)
    {a₀ b₀ g₀ : Quat K} {P₁ Q₁ : Mat3 K} (L : Lift (Tow.ev r w) a b P Q den a₀ b₀ g₀ P₁ Q₁) :
    IsGate a₀ b₀ g₀ P₁ Q₁ ∧
    (∀ x, 400 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (gateU a₀ b₀ P₁ ⬝ᵥ x) ≤
        361 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x) ∧
    (∀ x, 400 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (gateV a₀ b₀ Q₁ ⬝ᵥ x) ≤
        361 * qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x) ∧
    ∀ (c : Bool) (s : List Bool) (x : V3 K),
      kpow 10000 s.length * nsq (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) (c :: s) x) ≤
        105 * (kpow 8649 s.length * nsq x) := by
  have H := Tow.ev_hom hr hw
  have J := L.jacobians H jacobians
  have t := intertwine
  have k1 : ∀ m n : Nat, (CSemi.nat m : K) = 40000 * CSemi.nat n →
      Tow.ev r w (CSemi.nat m) = 40000 * CSemi.nat n := fun m n h => (H.nat m).trans h
  refine ⟨L.isGate hr hw hw0 (ne_of_pos (nat_pos 199)) scaled_gate,
    fun x => letter hr h0 hw hw0 J.1 t.1 sylvester_U (k1 14440000 361 (ring_eq [])) (H.nat 400) x,
    fun x => letter hr h0 hw hw0 J.2 t.2 sylvester_V (k1 14440000 361 (ring_eq [])) (H.nat 400) x,
    fun c s x => ?_⟩
  have hU := fun x => letter hr h0 hw hw0 J.1 t.1 sylvester_strict.1 (k1 345960000 8649 (ring_eq []))
    (H.nat 10000) x
  have hV := fun x => letter hr h0 hw hw0 J.2 t.2 sylvester_strict.2 (k1 345960000 8649 (ring_eq []))
    (H.nat 10000) x
  have h1 := word_bound (nat_pos 8648) (nat_pos 9999) hU hV x s
  have h2 := qNorm_le hr hw x
  have h3 : 625 * nsq (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) (c :: s) x) ≤
      qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) s x) := by
    cases c
    · exact letter_norm hr h0 hw hw0 false J.2 _
    · exact letter_norm hr h0 hw hw0 true J.1 _
  have p1 := kpow_pos (K := K) (nat_pos 9999) s.length
  have p2 := kpow_pos (K := K) (nat_pos 8648) s.length
  revert h1 h2 h3 p1 p2
  generalize nsq (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) (c :: s) x) = y
  generalize qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w))
    (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) s x) = n1
  generalize qNorm (r1.map (Tow.ev r w)) (r2.map (Tow.ev r w)) x = n2
  show kpow (10000 : K) s.length * n1 ≤ kpow 8649 s.length * n2 → _ → _ →
    0 < kpow (10000 : K) s.length → 0 < kpow (8649 : K) s.length → _
  generalize kpow (10000 : K) s.length = p
  generalize kpow (8649 : K) s.length = q
  generalize nsq x = z
  intro h1 h2 h3 p1 p2
  refine le_of_sub_nonneg (nn_of_mul_nn (lit_pos 625) (nn_of_eq (nn_add (nn_add
    (nn_mul (.inl p1) (sub_nonneg h3)) (sub_nonneg h1)) (nn_mul (.inl p2) (sub_nonneg h2))) ?_))
  exact ring_eq [p, q, y, z, n1, n2]
end Real
end NegBranch

namespace PosBranch
/-- `40 a`. -/
def a : Quat Tow := ⟨⟨10, 10, 0, 0⟩, ⟨10, -10, 0, 0⟩, ⟨0, 0, 5, 1⟩, ⟨0, 0, 0, 2⟩⟩
/-- `40 b`. -/
def b : Quat Tow := ⟨⟨10, 10, 0, 0⟩, ⟨-20, 0, 0, 0⟩, ⟨0, 0, 5, -1⟩, ⟨0, 0, 0, -2⟩⟩
/-- `40 P₀`, `P₀ = [N, A × N, A]` the ungauged frame. -/
def P₀ : Mat3 Tow := ⟨⟨-20, 0, 0, 0⟩, ⟨0, 0, 5, 3⟩, ⟨0, 0, 0, -4⟩,
   ⟨0, 0, -5, -3⟩, ⟨20, -8, 0, 0⟩, ⟨20, 4, 0, 0⟩,
   ⟨0, 0, 0, 4⟩, ⟨20, 4, 0, 0⟩, ⟨0, 8, 0, 0⟩⟩
/-- `40 Q₀`, `Q₀ = [N, B × N, B]`. -/
def Q₀ : Mat3 Tow := ⟨⟨-20, 0, 0, 0⟩, ⟨0, 0, -5, 1⟩, ⟨0, 0, -10, -2⟩,
   ⟨0, 0, -5, -3⟩, ⟨0, 12, 0, 0⟩, ⟨20, -4, 0, 0⟩,
   ⟨0, 0, 0, 4⟩, ⟨20, 4, 0, 0⟩, ⟨0, -8, 0, 0⟩⟩
/-- The common denominator. -/
def den : Nat := 675871543494639450531560
/-- `den · P`. -/
def P : Mat3 Tow := ⟨⟨-104113487264280274734220, 0, -80374501396636641000000, -48224700837981984600000⟩, ⟨-321498005586546564000000, 0, 26028371816070068683555, 15617023089642041210133⟩, ⟨0, 0, 0, -67587154349463945053156⟩,
   ⟨-321498005586546564000000, 128599202234618625600000, -26028371816070068683555, -15617023089642041210133⟩, ⟨104113487264280274734220, -41645394905712109893688, -80374501396636641000000, -48224700837981984600000⟩, ⟨337935771747319725265780, 67587154349463945053156, 0, 0⟩,
   ⟨-321498005586546564000000, -64299601117309312800000, 0, 20822697452856054946844⟩, ⟨104113487264280274734220, 20822697452856054946844, 0, 64299601117309312800000⟩, ⟨0, 135174308698927890106312, 0, 0⟩⟩
/-- `den · Q`. -/
def Q : Mat3 Tow := ⟨⟨-273644525892680274734220, 0, -49572711290731070000000, 9914542258146214000000⟩, ⟨198290845162924280000000, 0, -68411131473170068683555, 13682226294634013736711⟩, ⟨0, 0, -168967885873659862632890, -33793577174731972526578⟩,
   ⟨0, 118974507097754568000000, -68411131473170068683555, -41046678883902041210133⟩, ⟨0, 164186715535608164840532, 49572711290731070000000, 29743626774438642000000⟩, ⟨337935771747319725265780, -67587154349463945053156, 0, 0⟩,
   ⟨198290845162924280000000, 39658169032584856000000, 0, 54728905178536054946844⟩, ⟨273644525892680274734220, 54728905178536054946844, 0, -39658169032584856000000⟩, ⟨0, -135174308698927890106312, 0, 0⟩⟩
/-- `den · U`. -/
def U : Mat3 Tow := ⟨⟨-52056743632140137367110, -52056743632140137367110, 0, -32149800558654656400000⟩, ⟨-160749002793273282000000, -160749002793273282000000, 0, 10411348726428027473422⟩, ⟨0, 0, 0, 67587154349463945053156⟩,
   ⟨-160749002793273282000000, 96449401675963969200000, 0, -31234046179284082420266⟩, ⟨52056743632140137367110, -31234046179284082420266, 0, -96449401675963969200000⟩, ⟨337935771747319725265780, -202761463048391835159468, 0, 0⟩,
   ⟨0, -128599202234618625600000, 52056743632140137367110, -10411348726428027473422⟩, ⟨0, 41645394905712109893688, 160749002793273282000000, -32149800558654656400000⟩, ⟨0, 270348617397855780212624, 0, 0⟩⟩
/-- `den · V`. -/
def V : Mat3 Tow := ⟨⟨0, 273644525892680274734220, -49572711290731070000000, 9914542258146214000000⟩, ⟨0, -198290845162924280000000, -68411131473170068683555, 13682226294634013736711⟩, ⟨0, 0, 168967885873659862632890, -33793577174731972526578⟩,
   ⟨0, -39658169032584856000000, -68411131473170068683555, 13682226294634013736711⟩, ⟨0, -54728905178536054946844, 49572711290731070000000, -9914542258146214000000⟩, ⟨0, 135174308698927890106312, 0, 0⟩,
   ⟨0, -79316338065169712000000, -136822262946340137367110, 27364452589268027473422⟩, ⟨0, -109457810357072109893688, 99145422581462140000000, -19829084516292428000000⟩, ⟨0, 270348617397855780212624, 0, 0⟩⟩

/-- `a, b` are unit and conjugate to `g`, `P, Q` are rotations taking the axis of `g` to those of
`a, b`, and `[a, b] = g`, all cleared of denominators. -/
theorem scaled_gate : ScaledGate a b P Q den := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel
/-- `a · b = d (1 - c²)` with `d = 1/√5`: cleared by `5 = √5 √5`. -/
theorem branch : 5 * dot a.vec b.vec = (Tow.sqrt5 * dot a.vec a.vec) := by decide +kernel
/-- The gauge is `tan (t/2) = -72729/100000`, `tan (u/2) = 324227/1000000`. -/
theorem gauge : P.smul 611580297640 = (P₀ ⬝ halfAngle (-72729) 100000).smul (CSemi.nat den) ∧
    Q.smul 44204925901160 = (Q₀ ⬝ halfAngle 324227 1000000).smul (CSemi.nat den) := by decide +kernel
/-- `U` and `V` are the gate Jacobians (`gateU`, `gateV` are homogeneous of degree `6` in `a, b`). -/
theorem jacobians : gateU a b P = U.smul 4096000000 ∧ gateV a b Q = V.smul 4096000000 := by
  decide +kernel

/-- Integer dual factor of `X = A Aᵀ`. -/
def A : Mat3 Tow := ⟨0, 0, 2, 1, 4, 6, 18, 48, 33⟩
/-- Integer dual factor of `Y = B Bᵀ`. -/
def B : Mat3 Tow := ⟨-47, 48, 3, 11, -19, 0, 31, 14, -7⟩
/-- `10000 (U X Uᵀ + V Y Vᵀ) - 109² (X + Y)`, with `U, V` cleared by `den`. -/
def W : Mat3 Tow := dualGap 10000 (11881 * (CSemi.nat den * CSemi.nat den)) U V (A ⬝ A.T) (B ⬝ B.T)
/-- **Sylvester certificate**: all three leading principal minors are positive. -/
theorem sylvester : Tow.Pos W.a11 ∧ Tow.Pos (W.a11 * W.a22 - W.a12 * W.a12) ∧
    Tow.Pos (det3 W) := by decide +kernel

/-- **Theorem H1.3a, positive branch.** For the gate `[a, b] = g` on the class `C10+` with
`d = 1/√5` in the source's gauge: it is a commutator gate, and for no rate `ρ` with
`ρ² ≤ (109/100)²` is there an `H > 0` with `Uᵀ H U ≤ ρ² H` and `Vᵀ H V ≤ ρ² H`. -/
theorem no_quadratic_contraction {K : Type u} [ORing K] {r w : K} (hr : r * r = 5) (h0 : 0 < r)
    (hw : w * w = 10 - 2 * r) (hw0 : 0 < w)
    {a₀ b₀ g₀ : Quat K} {P₁ Q₁ : Mat3 K} (L : Lift (Tow.ev r w) a b P Q den a₀ b₀ g₀ P₁ Q₁) :
    IsGate a₀ b₀ g₀ P₁ Q₁ ∧ ∀ ρ : K, 10000 * (ρ * ρ) ≤ 11881 →
      ¬ ∃ H : Mat3 K, PosDef H ∧
        LoewnerLe ((gateU a₀ b₀ P₁).T ⬝ H ⬝ gateU a₀ b₀ P₁) (H.smul (ρ * ρ)) ∧
        LoewnerLe ((gateV a₀ b₀ Q₁).T ⬝ H ⬝ gateV a₀ b₀ Q₁) (H.smul (ρ * ρ)) := by
  have H := Tow.ev_hom hr hw
  have J := L.jacobians H jacobians
  have hd : (0 : K) < CSemi.nat den := nat_pos (den - 1)
  refine ⟨L.isGate hr hw hw0 (ne_of_pos hd) scaled_gate, fun ρ hρ ⟨G, hG, hU, hV⟩ => ?_⟩
  have P := fun {z : Tow} (h : Tow.Pos z) => Tow.ev_pos hr h0 hw hw0 h
  have eW : W.map (Tow.ev r w) = dualGap 10000 (11881 * (CSemi.nat den * CSemi.nat den))
      (U.map (Tow.ev r w)) (V.map (Tow.ev r w))
      (A.map (Tow.ev r w) ⬝ (A.map (Tow.ev r w)).T) (B.map (Tow.ev r w) ⬝ (B.map (Tow.ev r w)).T) := by
    unfold W dualGap
    rw [map_sub3 H, map_smul3 H, map_smul3 H, map_add3 H, map_add3 H, map_mul3 H, map_mul3 H,
      map_mul3 H, map_mul3 H, map_mul3 H, map_mul3 H, H.mul, H.mul, H.nat, map_lit H, map_lit H]
    rfl
  have s : Sylvester3 (W.map (Tow.ev r w)) := by
    refine ⟨P sylvester.1, ?_, ?_⟩
    · have k := P sylvester.2.1
      rw [H.sub, H.mul, H.mul] at k; exact k
    · have k := P sylvester.2.2
      rw [map_det3 H] at k; exact k
  rw [eW] at s
  have go : ∀ {M : Mat3 K} {M' : Mat3 Tow}, M.smul (CSemi.nat den) = M'.map (Tow.ev r w) →
      LoewnerLe (M.T ⬝ G ⬝ M) (G.smul (ρ * ρ)) → ∀ x : V3 K,
      10000 * dot (M'.map (Tow.ev r w) ⬝ᵥ x) (G ⬝ᵥ (M'.map (Tow.ev r w) ⬝ᵥ x)) ≤
        11881 * (CSemi.nat den * CSemi.nat den) * dot x (G ⬝ᵥ x) := fun {M M'} e h x => by
    have h1 := h x
    rw [congr_form, smul_form] at h1
    have h2 := hG.nn x
    have e2 : ∀ (c : K) (y : V3 K), dot (y.smul c) (G ⬝ᵥ (y.smul c)) = c * c * dot y (G ⬝ᵥ y) :=
      fun c y => by
        sring [c, y.x, y.y, y.z, G.a11, G.a12, G.a13, G.a21, G.a22, G.a23, G.a31, G.a32, G.a33]
    rw [← e, smul_mulVec, e2]
    revert h1 h2 hd
    generalize (CSemi.nat den : K) = k
    generalize dot (M ⬝ᵥ x) (G ⬝ᵥ (M ⬝ᵥ x)) = y
    generalize dot x (G ⬝ᵥ x) = z
    generalize ρ * ρ = t at hρ
    intro hd h1 h2
    exact le_of_diff (nn_mul (.inl (pos_mul hd hd)) (nn_add (nn_mul (.inl (lit_pos 10000))
      (sub_nonneg h1)) (nn_mul (sub_nonneg hρ) h2))) (ring_eq [k, y, z, t])
  exact trace_duality_scaled s hG (go J.1 hU) (go J.2 hV)
end PosBranch

end SpinorBarrington
