import SpinorBarrington.WindowAndFormula
/-
Theorem H1.4: no commutator gate has `S² = 0` (depth-2 refresh is impossible, for every gate and
every gauge), and an exact gate with `S³ = 0`, `S² ≠ 0` exists.

Note on the rank argument. If `rank S ≤ 1` then `Sᵀ n_v = -Sᵀ n_u`, but `Sᵀ z₂ = 0` is not
immediate: a priori only `Sᵀ z₂ ∥ Sᵀ n_u`. The missing step is that `Sᵀ z₂` is also *orthogonal* to
`Sᵀ n_u` (`ker_step`), which forces it to vanish because `|Sᵀ n_u|² = 2 (1 - c) ≠ 0`.
-/
universe u
set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace SpinorBarrington
open V3 Mat3

/-! ## (a) Square-zero matrices have rank at most one -/

section SquareZero
variable {K : Type u}

theorem adj_expand [CRing K] (M : Mat3 K) :
    M.adj = ((M ⬝ M).sub (M.smul (tr3 M))).add (Mat3.one.smul (e2_3 M)) := by
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem det_sq [CRing K] (M : Mat3 K) : det3 (M ⬝ M) = det3 M * det3 M := by
  sring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem tr_sq [CRing K] (M : Mat3 K) : tr3 (M ⬝ M) = tr3 M * tr3 M - 2 * e2_3 M := by
  sring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
theorem mul_e2 [CRing K] (E : K) (M : Mat3 K) : E * e2_3 M =
    E * M.a22 * M.a33 - E * M.a23 * M.a32 + (E * M.a11 * M.a33 - E * M.a13 * M.a31) +
      (E * M.a11 * M.a22 - E * M.a12 * M.a21) := by
  sring [E, M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]

/-- **`M² = 0` forces every `2 × 2` minor of `M` to vanish.** -/
theorem rankLeOne_of_sq_zero [ORing K] {M : Mat3 K} (h : M ⬝ M = Mat3.zero) : M.RankLeOne := by
  have hD : det3 M = 0 := by
    have e := det_sq M
    rw [h] at e
    exact sq_eq_zero (e.symm.trans (by geo; exact ring_eq []))
  have hEM : M.smul (e2_3 M) = Mat3.zero := by
    have e := cayley_hamilton3 M
    rw [h, hD] at e
    generalize e2_3 M = E at e ⊢
    generalize tr3 M = T at e
    rw [← e]
    mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, E, T]
  have hE : e2_3 M = 0 := by
    refine sq_eq_zero ?_
    rw [mul_e2 (e2_3 M) M]
    generalize e2_3 M = E at hEM ⊢
    rw [show E * M.a22 = 0 from congrArg Mat3.a22 hEM, show E * M.a23 = 0 from congrArg Mat3.a23 hEM,
      show E * M.a11 = 0 from congrArg Mat3.a11 hEM, show E * M.a13 = 0 from congrArg Mat3.a13 hEM,
      show E * M.a12 = 0 from congrArg Mat3.a12 hEM]
    exact ring_eq [M.a33, M.a32, M.a31, M.a22, M.a21]
  have hT : tr3 M = 0 := by
    have e := tr_sq M
    rw [h, hE] at e
    refine sq_eq_zero ?_
    have e0 : tr3 (Mat3.zero : Mat3 K) = 0 := by geo; exact ring_eq []
    rw [e0] at e
    exact lc1 [tr3 M] (-1) e
  show M.adj = Mat3.zero
  rw [adj_expand, h, hT, hE]
  mring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]

/-- Vector form: a single `x` with `M (M x) ≠ 0` shows `M² ≠ 0`. -/
theorem sq_ne_zero_of_vec [CRing K] {M : Mat3 K} {x : V3 K} (h : M ⬝ᵥ (M ⬝ᵥ x) ≠ V3.zero) :
    M ⬝ M ≠ Mat3.zero := fun e => h (by rw [← mulVec_mul, e]; vring [x.x, x.y, x.z])
end SquareZero

/-! ## (b)-(d) The projection, orientation and endpoint identities -/

section Frame
variable {K : Type u} [CRing K]

theorem fr_cross (A B : V3 K) (x y w x' y' w' : K) :
    cross (fr A B x y w) (fr A B x' y' w') = fr A B
      ((x * w' - w * x') * dot A B + (y * w' - w * y') * dot B B)
      (-((x * w' - w * x') * dot A A) - (y * w' - w * y') * dot A B) (x * y' - y * x') := by
  unfold fr; vring [A.x, A.y, A.z, B.x, B.y, B.z, x, y, w, x', y', w']
theorem triple_left (u v z : V3 K) :
    cross (cross u v) z = (v.smul (dot u z)).sub (u.smul (dot v z)) := by
  vring [u.x, u.y, u.z, v.x, v.y, v.z, z.x, z.y, z.z]
theorem triple_right (t p : V3 K) :
    cross p (cross t p) = (t.smul (nsq p)).sub (p.smul (dot t p)) := by
  vring [t.x, t.y, t.z, p.x, p.y, p.z]
theorem dot_T_mulVec (M : Mat3 K) (u v : V3 K) : dot u (M.T ⬝ᵥ v) = dot (M ⬝ᵥ u) v := by
  rw [dot_mulVec, T_T]
end Frame

namespace IsGate
variable {K : Type u}

section Ring
variable [CRing K] {a b g : Quat K} {P Q : Mat3 K}

/-- `(R_b - 1) a` in the frame. -/
theorem Eb_a (h : IsGate a b g P Q) : (adMat b ⬝ᵥ a.vec).sub a.vec = fr a.vec b.vec
    (-(2 * (1 - g.w * g.w))) (2 * dot a.vec b.vec) (-(2 * g.w)) := by
  have e : (adMat b ⬝ᵥ a.vec).sub a.vec =
      (adMat b ⬝ᵥ fr a.vec b.vec 1 0 0).sub (fr a.vec b.vec 1 0 0) := by rw [fr_1]
  rw [e, rotB, fr_sub, h.mB, h.bw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
/-- `(R_b - 1) (a × b)` in the frame. -/
theorem Eb_N (h : IsGate a b g P Q) :
    (adMat b ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec) = fr a.vec b.vec
      (2 * g.w * (1 - g.w * g.w)) (-(2 * g.w * dot a.vec b.vec)) (-(2 * (1 - g.w * g.w))) := by
  rw [← fr_3, rotB, fr_sub, h.mB, h.bw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
/-- `(R_a - 1) b` in the frame. -/
theorem Ea_b (h : IsGate a b g P Q) : (adMat a ⬝ᵥ b.vec).sub b.vec = fr a.vec b.vec
    (2 * dot a.vec b.vec) (-(2 * (1 - g.w * g.w))) (2 * g.w) := by
  have e : (adMat a ⬝ᵥ b.vec).sub b.vec =
      (adMat a ⬝ᵥ fr a.vec b.vec 0 1 0).sub (fr a.vec b.vec 0 1 0) := by rw [fr_2]
  rw [e, rotA, fr_sub, h.mA, h.aw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
/-- `(R_a - 1) (a × b)` in the frame. -/
theorem Ea_N (h : IsGate a b g P Q) :
    (adMat a ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec) = fr a.vec b.vec
      (2 * g.w * dot a.vec b.vec) (-(2 * g.w * (1 - g.w * g.w))) (-(2 * (1 - g.w * g.w))) := by
  rw [← fr_3, rotA, fr_sub, h.mA, h.aw]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
theorem Ea_a (h : IsGate a b g P Q) : (adMat a ⬝ᵥ a.vec).sub a.vec = V3.zero := by
  have e : (adMat a ⬝ᵥ a.vec).sub a.vec = a.vec.smul (a.nrm - 1) := by vring [a.w, a.x, a.y, a.z]
  rw [e, h.ha]; vring [a.x, a.y, a.z]
theorem Eb_b (h : IsGate a b g P Q) : (adMat b ⬝ᵥ b.vec).sub b.vec = V3.zero := by
  have e : (adMat b ⬝ᵥ b.vec).sub b.vec = b.vec.smul (b.nrm - 1) := by vring [b.w, b.x, b.y, b.z]
  rw [e, h.hb]; vring [b.x, b.y, b.z]

/-- `Sᵀ R_{ba} w = Pᵀ (R_b - 1) w - Qᵀ (R_a - 1) w`. -/
theorem ST_apply (h : IsGate a b g P Q) (w : V3 K) :
    (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ w) =
      (P.T ⬝ᵥ ((adMat b ⬝ᵥ w).sub w)).sub (Q.T ⬝ᵥ ((adMat a ⬝ᵥ w).sub w)) := by
  have e : (gateS a b P Q).T = (gateU a b P).T.add (gateV a b Q).T := rfl
  rw [e, add_mulVec, h.UT_apply, h.VT_apply]
  generalize P.T ⬝ᵥ _ = u
  generalize Q.T ⬝ᵥ _ = v
  vring [u.x, u.y, u.z, v.x, v.y, v.z]

/-- `R_{ba} a = R_b a`: the normal to the image of `V`. -/
theorem nv_eq (h : IsGate a b g P Q) : adMat (b ⋆ a) ⬝ᵥ a.vec = adMat b ⬝ᵥ a.vec := by
  have e : adMat a ⬝ᵥ a.vec = a.vec := by
    have e : adMat a ⬝ᵥ a.vec = a.vec.smul a.nrm := by vring [a.w, a.x, a.y, a.z]
    rw [e, h.ha]; vring [a.x, a.y, a.z]
  rw [adMat_mul, mulVec_mul, e]
/-- `n_u × n_v = -R_{ba} (a × b)` for `n_u = R_{ba} b`, `n_v = R_b a`. -/
theorem z2_eq (h : IsGate a b g P Q) :
    cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec) =
      (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec).neg := by
  have o : (1 : K) * 1 = 1 := ring_eq []
  have hr : IsRot (adMat (b ⋆ a)) := adMat_isRot (by rw [nrm_mul, h.ha, h.hb, o])
  rw [← h.nv_eq]
  have e := hr.transpose.cross_T b.vec a.vec
  rw [T_T] at e
  rw [e]
  have e2 : cross b.vec a.vec = (cross a.vec b.vec).neg := by
    vring [a.x, a.y, a.z, b.x, b.y, b.z]
  rw [e2]
  generalize adMat (b ⋆ a) = M
  generalize cross a.vec b.vec = v
  vring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, v.x, v.y, v.z]

theorem dot_a_Eb_a (h : IsGate a b g P Q) :
    dot a.vec ((adMat b ⬝ᵥ a.vec).sub a.vec) = -(1 - g.w) := by
  rw [h.Eb_a]
  have e : ∀ v : V3 K, dot a.vec v = dot (fr a.vec b.vec 1 0 0) v := fun v => by rw [fr_1]
  rw [e, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] (-1) h.closure
theorem dot_b_Ea_b (h : IsGate a b g P Q) :
    dot b.vec ((adMat a ⬝ᵥ b.vec).sub b.vec) = -(1 - g.w) := by
  rw [h.Ea_b]
  have e : ∀ v : V3 K, dot b.vec v = dot (fr a.vec b.vec 0 1 0) v := fun v => by rw [fr_2]
  rw [e, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] (-1) h.closure
theorem dot_a_Eb_N (h : IsGate a b g P Q) :
    dot a.vec ((adMat b ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = g.w * (1 - g.w) := by
  rw [h.Eb_N]
  have e : ∀ v : V3 K, dot a.vec v = dot (fr a.vec b.vec 1 0 0) v := fun v => by rw [fr_1]
  rw [e, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] g.w h.closure
theorem dot_b_Ea_N (h : IsGate a b g P Q) :
    dot b.vec ((adMat a ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = -(g.w * (1 - g.w)) := by
  rw [h.Ea_N]
  have e : ∀ v : V3 K, dot b.vec v = dot (fr a.vec b.vec 0 1 0) v := fun v => by rw [fr_2]
  rw [e, fr_dot, h.mA, h.mB]
  exact lc1 [g.w, dot a.vec b.vec] (-g.w) h.closure

/-- Pairing `Z = vec g` with `Sᵀ R_{ba} w`. -/
theorem Z_ST (h : IsGate a b g P Q) (w : V3 K) :
    dot g.vec ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ w)) =
      dot a.vec ((adMat b ⬝ᵥ w).sub w) - dot b.vec ((adMat a ⬝ᵥ w).sub w) := by
  have e : ∀ u v w : V3 K, dot u (v.sub w) = dot u v - dot u w := fun u v w => by
    sring [u.x, u.y, u.z, v.x, v.y, v.z, w.x, w.y, w.z]
  rw [h.ST_apply, e, dot_T_mulVec, dot_T_mulVec, h.av, h.bv]
theorem Z_ST_a (h : IsGate a b g P Q) :
    dot g.vec ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec)) = -(1 - g.w) := by
  rw [h.Z_ST, h.dot_a_Eb_a, h.Ea_a]
  geo; exact ring_eq [g.w, b.x, b.y, b.z]
theorem Z_ST_b (h : IsGate a b g P Q) :
    dot g.vec ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec)) = 1 - g.w := by
  rw [h.Z_ST, h.dot_b_Ea_b, h.Eb_b]
  geo; exact ring_eq [g.w, a.x, a.y, a.z]
theorem Z_ST_N (h : IsGate a b g P Q) :
    dot g.vec ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec)) =
      2 * (g.w * (1 - g.w)) := by
  rw [h.Z_ST, h.dot_a_Eb_N, h.dot_b_Ea_N]
  exact ring_eq [g.w]

/-- **Gauge-independent projection identity**: `n_u · S Z = 1 - c`, `n_u = R_{ba} b`. -/
theorem nu_SZ (h : IsGate a b g P Q) :
    dot (adMat (b ⋆ a) ⬝ᵥ b.vec) (gateS a b P Q ⬝ᵥ g.vec) = 1 - g.w := by
  rw [dot_mulVec, dot_comm]; exact h.Z_ST_b
/-- **Gauge-independent projection identity**: `n_v · S Z = -(1 - c)`, `n_v = R_b a`. -/
theorem nv_SZ (h : IsGate a b g P Q) :
    dot (adMat b ⬝ᵥ a.vec) (gateS a b P Q ⬝ᵥ g.vec) = -(1 - g.w) := by
  rw [← h.nv_eq, dot_mulVec, dot_comm]; exact h.Z_ST_a

/-- `(R_b - 1) a × (R_b - 1)(a × b) = -4 |a × b|² b`. -/
theorem cross_Eb (h : IsGate a b g P Q) : cross ((adMat b ⬝ᵥ a.vec).sub a.vec)
    ((adMat b ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = b.vec.smul (-(2 * (1 - g.w))) := by
  rw [h.Eb_a, h.Eb_N, fr_cross, h.mA, h.mB]
  have e : b.vec.smul (-(2 * (1 - g.w))) = fr a.vec b.vec 0 (-(2 * (1 - g.w))) 0 := by
    unfold fr; vring [a.x, a.y, a.z, b.x, b.y, b.z, g.w]
  rw [e]
  exact fr_congr (ring_eq [g.w, dot a.vec b.vec]) (lc1 [g.w, dot a.vec b.vec] (-2) h.closure)
    (ring_eq [g.w, dot a.vec b.vec])
/-- `(R_a - 1) b × (R_a - 1)(a × b) = 4 |a × b|² a`: the opposite orientation. -/
theorem cross_Ea (h : IsGate a b g P Q) : cross ((adMat a ⬝ᵥ b.vec).sub b.vec)
    ((adMat a ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = a.vec.smul (2 * (1 - g.w)) := by
  rw [h.Ea_b, h.Ea_N, fr_cross, h.mA, h.mB]
  have e : a.vec.smul (2 * (1 - g.w)) = fr a.vec b.vec (2 * (1 - g.w)) 0 0 := by
    unfold fr; vring [a.x, a.y, a.z, b.x, b.y, b.z, g.w]
  rw [e]
  exact fr_congr (lc1 [g.w, dot a.vec b.vec] 2 h.closure) (ring_eq [g.w, dot a.vec b.vec])
    (ring_eq [g.w, dot a.vec b.vec])
theorem orth_Eb (h : IsGate a b g P Q) : dot ((adMat b ⬝ᵥ a.vec).sub a.vec)
    ((adMat b ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = 0 := by
  rw [h.Eb_a, h.Eb_N, fr_dot, h.mA, h.mB]; exact ring_eq [g.w, dot a.vec b.vec]
theorem orth_Ea (h : IsGate a b g P Q) : dot ((adMat a ⬝ᵥ b.vec).sub b.vec)
    ((adMat a ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec)) = 0 := by
  rw [h.Ea_b, h.Ea_N, fr_dot, h.mA, h.mB]; exact ring_eq [g.w, dot a.vec b.vec]
end Ring

section Ordered
variable [ORing K] {a b g : Quat K} {P Q : Mat3 K}

/-- Normalised projection identity: `(1 + c) (n_u · S z) = 1` for `n_u = R_{ba} B`, `b = (c, s B)`. -/
theorem nu_Sz (h : IsGate a b g P Q) {s : K} {z B : V3 K} (hz : z.smul s = g.vec)
    (hB : B.smul s = b.vec) (hs : s * s = 1 - g.w * g.w) :
    (1 + g.w) * dot (adMat (b ⋆ a) ⬝ᵥ B) (gateS a b P Q ⬝ᵥ z) = 1 := by
  have e := h.nu_SZ
  rw [← hz, ← hB, mulVec_smul, mulVec_smul] at e
  generalize gateS a b P Q ⬝ᵥ z = r at e ⊢
  generalize adMat (b ⋆ a) ⬝ᵥ B = n at e ⊢
  have e2 : dot (n.smul s) (r.smul s) = s * s * dot n r := by
    sring [s, n.x, n.y, n.z, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, dot n r] 1 e)
/-- Normalised projection identity: `(1 + c) (n_v · S z) = -1` for `n_v = R_b A`, `a = (c, s A)`. -/
theorem nv_Sz (h : IsGate a b g P Q) {s : K} {z A : V3 K} (hz : z.smul s = g.vec)
    (hA : A.smul s = a.vec) (hs : s * s = 1 - g.w * g.w) :
    (1 + g.w) * dot (adMat b ⬝ᵥ A) (gateS a b P Q ⬝ᵥ z) = -1 := by
  have e := h.nv_SZ
  rw [← hz, ← hA, mulVec_smul, mulVec_smul] at e
  generalize gateS a b P Q ⬝ᵥ z = r at e ⊢
  generalize adMat b ⬝ᵥ A = n at e ⊢
  have e2 : dot (n.smul s) (r.smul s) = s * s * dot n r := by
    sring [s, n.x, n.y, n.z, r.x, r.y, r.z]
  rw [e2, hs] at e
  exact cancel (ne_of_pos h.c_bounds.2) (lc1 [g.w, dot n r] 1 e)

/-- **Orientation identity.** If `Uᵀ n_v = -Vᵀ n_u` and `Uᵀ z₂ = -Vᵀ z₂` with `z₂ = n_u × n_v`,
then `Pᵀ b = -Qᵀ a`, and pairing with the axis forces `a · b = 0`. -/
theorem orientation (h : IsGate a b g P Q)
    (h1 : (gateU a b P).T ⬝ᵥ (adMat b ⬝ᵥ a.vec) =
      ((gateV a b Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec)).neg)
    (h2 : (gateU a b P).T ⬝ᵥ cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec) =
      ((gateV a b Q).T ⬝ᵥ cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec)).neg) :
    P.T ⬝ᵥ b.vec = (Q.T ⬝ᵥ a.vec).neg ∧ dot a.vec b.vec = 0 := by
  have nn : ∀ v : V3 K, v.neg.neg = v := fun v => by vring [v.x, v.y, v.z]
  have mn : ∀ (M : Mat3 K) (v : V3 K), M ⬝ᵥ v.neg = (M ⬝ᵥ v).neg := fun M v => by
    vring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, v.x, v.y, v.z]
  rw [← h.nv_eq, h.UT_apply, h.VT_apply, nn] at h1
  rw [h.z2_eq, mn, mn, h.UT_apply, h.VT_apply, nn] at h2
  have h2 := congrArg V3.neg h2
  rw [nn] at h2
  -- compare the two cross products
  have k := congrArg (cross (P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec))) h2
  have k2 : cross (P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec))
      (P.T ⬝ᵥ ((adMat b ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec))) =
      cross (Q.T ⬝ᵥ ((adMat a ⬝ᵥ b.vec).sub b.vec))
      (Q.T ⬝ᵥ ((adMat a ⬝ᵥ cross a.vec b.vec).sub (cross a.vec b.vec))) := by
    rw [k, h1, nn]
  rw [h.hP.cross_T, h.hQ.cross_T, h.cross_Eb, h.cross_Ea, mulVec_smul, mulVec_smul] at k2
  have hc : 2 * (1 - g.w) ≠ 0 := ne_of_pos (pos_mul (lit_pos 2) h.c_bounds.2)
  have k3 : P.T ⬝ᵥ b.vec = (Q.T ⬝ᵥ a.vec).neg := by
    generalize P.T ⬝ᵥ b.vec = p at k2 ⊢
    generalize Q.T ⬝ᵥ a.vec = q at k2 ⊢
    generalize 2 * (1 - g.w) = m at k2 hc
    have kx : -m * p.x = m * q.x := congrArg V3.x k2
    have ky : -m * p.y = m * q.y := congrArg V3.y k2
    have kz : -m * p.z = m * q.z := congrArg V3.z k2
    exact ext' (cancel hc (show m * p.x = m * -q.x from lc1 [m, p.x, q.x] (-1) kx))
      (cancel hc (show m * p.y = m * -q.y from lc1 [m, p.y, q.y] (-1) ky))
      (cancel hc (show m * p.z = m * -q.z from lc1 [m, p.z, q.z] (-1) kz))
  refine ⟨k3, ?_⟩
  have e1 := dot_T_mulVec P g.vec b.vec
  have e2 := dot_T_mulVec Q g.vec a.vec
  have e3 : ∀ u v : V3 K, dot u v.neg = -dot u v := fun u v => by
    sring [u.x, u.y, u.z, v.x, v.y, v.z]
  rw [k3, e3, e2, h.av, h.bv, dot_comm b.vec a.vec] at e1
  exact cancel (ne_of_pos (lit_pos 2)) (lc1 [dot a.vec b.vec] (-1) e1)

/-- **Endpoint identity, scaled form (any `d`)**: with `z₂ = n_u × n_v`,
`(Z · z₂)(z₂ · S Z) = 2 c (c² - d)(1 - c)²`. -/
theorem endpoint_scaled (h : IsGate a b g P Q) :
    dot g.vec (cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec)) *
      dot (cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec)) (gateS a b P Q ⬝ᵥ g.vec) =
    2 * g.w * (g.w * g.w - dot a.vec b.vec) * ((1 - g.w) * (1 - g.w)) := by
  have dn : ∀ u v : V3 K, dot u v.neg = -dot u v := fun u v => by
    sring [u.x, u.y, u.z, v.x, v.y, v.z]
  have dn' : ∀ u v : V3 K, dot u.neg v = -dot u v := fun u v => by
    sring [u.x, u.y, u.z, v.x, v.y, v.z]
  have k1 : dot g.vec (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec) =
      (g.w * g.w - dot a.vec b.vec) * (1 - g.w) := by
    rw [adMat_mul, mulVec_mul, ← fr_3, rotA, rotB, h.mA, h.mB, h.aw, h.bw]
    conv => lhs; arg 1; rw [h.gvec]
    rw [fr_dot, h.mA, h.mB]
    exact lc1 [g.w, dot a.vec b.vec] (g.w * g.w - dot a.vec b.vec) h.two_N
  have k2 : dot (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec) (gateS a b P Q ⬝ᵥ g.vec) =
      2 * (g.w * (1 - g.w)) := by
    rw [dot_mulVec, dot_comm]; exact h.Z_ST_N
  rw [h.z2_eq, dn, dn', k1, k2]
  exact ring_eq [g.w, dot a.vec b.vec]

/-- **Endpoint identity (normalised, `d = 0`)**: for unit `z`, `ẑ₂` (`s z = vec g`,
`s² ẑ₂ = n_u × n_v`), `(1 + c)² (z · ẑ₂)(ẑ₂ · S z) = 2 c (1 + 2 c)`. -/
theorem endpoint_identity (h : IsGate a b g P Q) (hd : dot a.vec b.vec = 0) {s : K} {z zz : V3 K}
    (hz : z.smul s = g.vec) (hs : s * s = 1 - g.w * g.w)
    (hzz : zz.smul (s * s) = cross (adMat (b ⋆ a) ⬝ᵥ b.vec) (adMat b ⬝ᵥ a.vec)) :
    (1 + g.w) * (1 + g.w) * (dot z zz * dot zz (gateS a b P Q ⬝ᵥ z)) =
      2 * g.w * (1 + 2 * g.w) := by
  have e := h.endpoint_scaled
  have hcl := h.closure
  rw [hd] at e hcl
  rw [← hzz, ← hz, mulVec_smul] at e
  generalize gateS a b P Q ⬝ᵥ z = r at e ⊢
  have e2 : dot (z.smul s) (zz.smul (s * s)) * dot (zz.smul (s * s)) (r.smul s) =
      (s * s) * (s * s) * (s * s) * (dot z zz * dot zz r) := by
    sring [s, z.x, z.y, z.z, zz.x, zz.y, zz.z, r.x, r.y, r.z]
  rw [e2, hs] at e
  have hc := h.c_bounds
  refine cancel (c := (1 - g.w) * (1 - g.w) * (1 - g.w) * (1 - g.w) * (1 + g.w))
    (ne_of_pos (pos_mul (pos_mul (pos_mul (pos_mul hc.2 hc.2) hc.2) hc.2) hc.1)) ?_
  generalize dot z zz * dot zz r = x at e ⊢
  exact lc2 [g.w, x] (1 - g.w) e (-(2 * g.w * ((1 - g.w) * (1 - g.w)))) hcl

/-- At `d = 0` the endpoint value `2 c (1 + 2 c)` is nonzero. -/
theorem endpoint_ne_zero (h : IsGate a b g P Q) (hd : dot a.vec b.vec = 0) :
    2 * g.w * (1 + 2 * g.w) ≠ 0 := by
  have hcl := h.closure
  rw [hd] at hcl
  refine mul_ne (mul_ne (ne_of_pos (lit_pos 2)) fun e => ?_)
    (ne_of_pos (one_add_two_mul_pos h.window_bracket.1))
  rw [e] at hcl
  exact ne_of_pos one_pos (lc1 [] 1 hcl)
where
  /-- No zero divisors. -/
  mul_ne {a b : K} (h : a ≠ 0) (h' : b ≠ 0) : a * b ≠ 0 := fun e => (mul_eq_zero' e).elim h h'

/-- **The step missing from the sketch.** If `Sᵀ` has rank at most one then `Sᵀ n_v = -Sᵀ n_u` and
`Sᵀ (R_{ba} (a × b)) = 0`. -/
theorem ker_step (h : IsGate a b g P Q) (hr : (gateS a b P Q).RankLeOne) :
    P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec) = Q.T ⬝ᵥ ((adMat a ⬝ᵥ b.vec).sub b.vec) ∧
    (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec) = V3.zero := by
  have cz : ∀ u v : V3 K, cross ((gateS a b P Q).T ⬝ᵥ u) ((gateS a b P Q).T ⬝ᵥ v) = V3.zero :=
    fun u v => by
      rw [cross_mulVec, adj_T, T_T, show (gateS a b P Q).adj = Mat3.zero from hr]
      generalize cross u v = w
      vring [w.x, w.y, w.z]
  have ta : (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec) =
      P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec) := by
    rw [h.ST_apply, h.Ea_a]
    generalize P.T ⬝ᵥ _ = u
    vring [u.x, u.y, u.z, Q.a11, Q.a12, Q.a13, Q.a21, Q.a22, Q.a23, Q.a31, Q.a32, Q.a33]
  have tb : (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec) =
      (Q.T ⬝ᵥ ((adMat a ⬝ᵥ b.vec).sub b.vec)).neg := by
    rw [h.ST_apply, h.Eb_b]
    generalize Q.T ⬝ᵥ _ = u
    vring [u.x, u.y, u.z, P.a11, P.a12, P.a13, P.a21, P.a22, P.a23, P.a31, P.a32, P.a33]
  have hc0 : 1 - g.w ≠ 0 := ne_of_pos h.c_bounds.2
  have step1 : P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec) =
      Q.T ⬝ᵥ ((adMat a ⬝ᵥ b.vec).sub b.vec) := by
    have k := triple_left ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec))
      ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec)) g.vec
    rw [cz, dot_comm _ g.vec, dot_comm _ g.vec, h.Z_ST_a, h.Z_ST_b, ta, tb] at k
    generalize P.T ⬝ᵥ ((adMat b ⬝ᵥ a.vec).sub a.vec) = p at k ⊢
    generalize Q.T ⬝ᵥ ((adMat a ⬝ᵥ b.vec).sub b.vec) = q at k ⊢
    generalize 1 - g.w = m at k hc0
    have kx : 0 * g.vec.z - 0 * g.vec.y = -m * -q.x - m * p.x := congrArg V3.x k
    have ky : 0 * g.vec.x - 0 * g.vec.z = -m * -q.y - m * p.y := congrArg V3.y k
    have kz : 0 * g.vec.y - 0 * g.vec.x = -m * -q.z - m * p.z := congrArg V3.z k
    exact ext' (cancel hc0 (lc1 [m, p.x, q.x, g.vec.z, g.vec.y] 1 kx))
      (cancel hc0 (lc1 [m, p.y, q.y, g.vec.x, g.vec.z] 1 ky))
      (cancel hc0 (lc1 [m, p.z, q.z, g.vec.y, g.vec.x] 1 kz))
  refine ⟨step1, ?_⟩
  -- `t = Sᵀ R_{ba} N` is parallel to `p₁ = Sᵀ R_{ba} a` and orthogonal to it
  have hpar := cz (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec) (adMat (b ⋆ a) ⬝ᵥ a.vec)
  have horth : dot ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec))
      ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec)) = 0 := by
    have ds : ∀ u v w : V3 K, dot (u.sub v) w = dot w u - dot w v := fun u v w => by
      sring [u.x, u.y, u.z, v.x, v.y, v.z, w.x, w.y, w.z]
    rw [ta, h.ST_apply, ds]
    conv => lhs; arg 2; rw [step1]
    rw [h.hP.dot_T, h.hQ.dot_T, h.orth_Eb, h.orth_Ea]
    exact ring_eq []
  have hlen : nsq ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec)) = 2 * (1 - g.w) := by
    rw [ta]; unfold nsq
    rw [h.hP.dot_T]
    have k := nsq_rot_sub_one h.hb a.vec
    unfold nsq at k
    rw [k, dot_comm b.vec a.vec, h.mA, h.mB]
    exact lc1 [g.w, dot a.vec b.vec] 2 h.two_N
  have k := triple_right ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec))
    ((gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec))
  rw [hpar, horth, hlen] at k
  have hm : 2 * (1 - g.w) ≠ 0 := ne_of_pos (pos_mul (lit_pos 2) h.c_bounds.2)
  generalize (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ cross a.vec b.vec) = t at k ⊢
  generalize (gateS a b P Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ a.vec) = p at k
  generalize 2 * (1 - g.w) = m at k hm
  have kx : p.y * 0 - p.z * 0 = m * t.x - 0 * p.x := congrArg V3.x k
  have ky : p.z * 0 - p.x * 0 = m * t.y - 0 * p.y := congrArg V3.y k
  have kz : p.x * 0 - p.y * 0 = m * t.z - 0 * p.z := congrArg V3.z k
  exact ext' (cancel hm (show m * t.x = m * 0 from lc1 [m, t.x, p.x, p.y, p.z] (-1) kx))
    (cancel hm (show m * t.y = m * 0 from lc1 [m, t.y, p.x, p.y, p.z] (-1) ky))
    (cancel hm (show m * t.z = m * 0 from lc1 [m, t.z, p.x, p.y, p.z] (-1) kz))

/-- **Theorem H1.4b, rank form.** For every gate and every gauge some `2 × 2` minor of `S = U + V`
is nonzero: `rank S ≥ 2`. -/
theorem rank_ge_two (h : IsGate a b g P Q) : ¬ (gateS a b P Q).RankLeOne := by
  intro hr
  obtain ⟨h1, h2⟩ := h.ker_step hr
  have nn : ∀ v : V3 K, v.neg.neg = v := fun v => by vring [v.x, v.y, v.z]
  have mn : ∀ (M : Mat3 K) (v : V3 K), M ⬝ᵥ v.neg = (M ⬝ᵥ v).neg := fun M v => by
    vring [M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33, v.x, v.y, v.z]
  have hd : dot a.vec b.vec = 0 := by
    refine (h.orientation ?_ ?_).2
    · rw [← h.nv_eq, h.UT_apply, h.VT_apply, nn]; exact h1
    · rw [h.z2_eq, mn, mn, h.UT_apply, h.VT_apply, nn]
      rw [h.ST_apply] at h2
      generalize P.T ⬝ᵥ _ = p at h2 ⊢
      generalize Q.T ⬝ᵥ _ = q at h2 ⊢
      have kx : p.x - q.x = 0 := congrArg V3.x h2
      have ky : p.y - q.y = 0 := congrArg V3.y h2
      have kz : p.z - q.z = 0 := congrArg V3.z h2
      exact ext' (show -p.x = -q.x from lc1 [p.x, q.x] (-1) kx)
        (show -p.y = -q.y from lc1 [p.y, q.y] (-1) ky)
        (show -p.z = -q.z from lc1 [p.z, q.z] (-1) kz)
  -- the endpoint value would have to vanish
  have hN := h.Z_ST_N
  rw [h2] at hN
  have h0 : g.w * (1 - g.w) = 0 := cancel (ne_of_pos (lit_pos 2)) (by
    rw [← hN]; geo; exact ring_eq [g.x, g.y, g.z])
  have hw : g.w = 0 := (mul_eq_zero' h0).elim id fun e => absurd e (ne_of_pos h.c_bounds.2)
  exact h.endpoint_ne_zero hd (by rw [hw]; exact ring_eq [])

/-- **Theorem H1.4b (universal depth-2 impossibility).** `S² ≠ 0` for every gate and gauge. -/
theorem depth2_impossible (h : IsGate a b g P Q) :
    gateS a b P Q ⬝ gateS a b P Q ≠ Mat3.zero := fun e => h.rank_ge_two (rankLeOne_of_sq_zero e)
end Ordered
end IsGate

/-! ## Theorem H1.4c: an exact depth-3 nilpotent gate over `Z[s]/(s⁴ - 4 s² + 2)`

All data are scaled by `2` to clear denominators: `a₂ = 2 a`, `b₂ = 2 b`, `P₂ = 2 P`, `Q₂ = 2 Q`.
`gateS` is homogeneous of degree `7`, so `gateS a₂ b₂ P₂ Q₂ = 128 S`. -/

namespace Depth3
open Quartic (s t)

/-- `2 a = (0, t, -s, 0)`. -/
def a₂ : Quat Quartic := ⟨0, t, -s, 0⟩
/-- `2 b = (0, t, s, 0)`. -/
def b₂ : Quat Quartic := ⟨0, t, s, 0⟩
/-- `g = k`. -/
def g : Quat Quartic := ⟨0, 0, 0, 1⟩
/-- `2 P`. -/
def P₂ : Mat3 Quartic := ⟨-s, 0, t, -t, 0, -s, 0, -2, 0⟩
/-- `2 Q`. -/
def Q₂ : Mat3 Quartic := ⟨s, 0, t, -t, 0, s, 0, -2, 0⟩
/-- `128 S`. -/
def S₂ : Mat3 Quartic := gateS a₂ b₂ P₂ Q₂

theorem a_unit : a₂.nrm = 4 := by decide +kernel
theorem b_unit : b₂.nrm = 4 := by decide +kernel
theorem P_orth : P₂.T ⬝ P₂ = Mat3.one.smul 4 := by decide +kernel
theorem P_det : det3 P₂ = 8 := by decide +kernel
theorem Q_orth : Q₂.T ⬝ Q₂ = Mat3.one.smul 4 := by decide +kernel
theorem Q_det : det3 Q₂ = 8 := by decide +kernel
theorem P_axis : P₂ ⬝ᵥ g.vec = a₂.vec := by decide +kernel
theorem Q_axis : Q₂ ⬝ᵥ g.vec = b₂.vec := by decide +kernel
/-- `[a, b] = g` (scaled by `2⁴`). -/
theorem closed : Quat.comm a₂ b₂ = g.smul 16 := by decide +kernel
/-- The explicit Jacobian: `S = [[0,0,4s-s³],[2s-s³,0,0],[0,0,0]]`. -/
theorem S_eq : S₂ = (⟨0, 0, 4 * s - s * s * s, 2 * s - s * s * s, 0, 0, 0, 0, 0⟩ :
    Mat3 Quartic).smul 128 := by decide +kernel
/-- **`S³ = 0`.** -/
theorem S_cube : S₂ ⬝ S₂ ⬝ S₂ = Mat3.zero := by decide +kernel
/-- The `(2,3)` entry of `S²` is `4 - 2 s² = -2 √2`. -/
theorem S_sq_entry : (S₂ ⬝ S₂).a23 = 16384 * (4 - 2 * (s * s)) := by decide +kernel
/-- **`S² ≠ 0`.** -/
theorem S_sq_ne : S₂ ⬝ S₂ ≠ Mat3.zero := by decide +kernel
end Depth3

section Realise
variable {K : Type u}

/-- Evaluation of the quartic ring at a root of `X⁴ - 4 X² + 2` is a homomorphism. -/
theorem Quartic.ev_hom [CRing K] {x : K} (hx : x * x * x * x - 4 * (x * x) + 2 = 0) :
    IsHom (Quartic.ev x) where
  add p q := by
    dsimp only [Quartic.ev, Quartic.add_c0, Quartic.add_c1, Quartic.add_c2, Quartic.add_c3]
    rw [zc_add, zc_add, zc_add, zc_add]
    exact ring_eq [zc p.c0, zc p.c1, zc p.c2, zc p.c3, zc q.c0, zc q.c1, zc q.c2, zc q.c3, x]
  mul p q := by
    dsimp only [Quartic.ev, Quartic.mul_c0, Quartic.mul_c1, Quartic.mul_c2, Quartic.mul_c3]
    simp only [zc_add, zc_sub, zc_mul]
    rw [show (zc 2 : K) = 2 from rfl, show (zc 4 : K) = 4 from rfl, show (zc 8 : K) = 8 from rfl,
      show (zc 14 : K) = 14 from rfl]
    exact lc1 [zc p.c0, zc p.c1, zc p.c2, zc p.c3, zc q.c0, zc q.c1, zc q.c2, zc q.c3, x]
      (-((zc p.c1 * zc q.c3 + zc p.c2 * zc q.c2 + zc p.c3 * zc q.c1) +
        (zc p.c2 * zc q.c3 + zc p.c3 * zc q.c2) * x + zc p.c3 * zc q.c3 * (x * x + 4))) hx
  neg p := by
    dsimp only [Quartic.ev, Quartic.neg_c0, Quartic.neg_c1, Quartic.neg_c2, Quartic.neg_c3]
    rw [zc_neg, zc_neg, zc_neg, zc_neg]
    exact ring_eq [zc p.c0, zc p.c1, zc p.c2, zc p.c3, x]
  sub p q := by
    dsimp only [Quartic.ev, Quartic.sub_c0, Quartic.sub_c1, Quartic.sub_c2, Quartic.sub_c3]
    rw [zc_sub, zc_sub, zc_sub, zc_sub]
    exact ring_eq [zc p.c0, zc p.c1, zc p.c2, zc p.c3, zc q.c0, zc q.c1, zc q.c2, zc q.c3, x]
  nat n := by
    show CSemi.nat n + CSemi.nat 0 * x + CSemi.nat 0 * (x * x) + CSemi.nat 0 * (x * x * x) = _
    generalize (CSemi.nat n : K) = y; exact ring_eq [x, y]

/-- `gateS` is homogeneous of degree `6` in `(a, b)` and `1` in `(P, Q)`. -/
theorem gateS_smul [CRing K] (k : K) (a b : Quat K) (P Q : Mat3 K) :
    gateS (a.smul k) (b.smul k) (P.smul k) (Q.smul k) =
      (gateS a b P Q).smul (k * k * k * k * k * k * k) := by
  have e1 : ∀ q : Quat K, adMat (q.smul k) = (adMat q).smul (k * k) := fun q => by
    mring [k, q.w, q.x, q.y, q.z]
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
  have e6 : ∀ (c d : K) (A : Mat3 K), (A.smul c).smul d = A.smul (d * c) := fun c d A => by
    mring [c, d, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
  have e7 : ∀ (c : K) (A B : Mat3 K), (A.add B).smul c = (A.smul c).add (B.smul c) :=
    fun c A B => by
      mring [c, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12,
        B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
  unfold gateS gateU gateV
  rw [adMat_mul, adMat_mul, e2, e1, e1, e1, e3, e3, e4, e4, e5, e5, e5, e5, e5, e6, e7, e6]
  congr 2
  · exact ring_eq [k]
  · exact ring_eq [k, a.nrm]

/-- **Theorem H1.4c in any ordered ring** containing `h = 1/2` and a root `x` of `X⁴ - 4X² + 2`
(for example the reals with `x = 2 cos (π/8)`): there is a genuine unit-quaternion gate with
`S³ = 0` and `S² ≠ 0`. -/
theorem depth3_refresh [ORing K] {x h : K} (hh : 2 * h = 1)
    (hx : x * x * x * x - 4 * (x * x) + 2 = 0) :
    ∃ (a b g : Quat K) (P Q : Mat3 K), IsGate a b g P Q ∧
      gateS a b P Q ⬝ gateS a b P Q ⬝ gateS a b P Q = Mat3.zero ∧
      gateS a b P Q ⬝ gateS a b P Q ≠ Mat3.zero := by
  have H := Quartic.ev_hom hx
  generalize Quartic.ev x = f at H
  have h4 : f 4 = 4 := H.nat 4
  have h8 : f 8 = 8 := H.nat 8
  have h16 : f 16 = 16 := H.nat 16
  have qs : ∀ (c d : K) (q : Quat K), (q.smul c).smul d = q.smul (d * c) := fun c d q => by
    qring [c, d, q.w, q.x, q.y, q.z]
  have q1 : ∀ q : Quat K, q.smul 1 = q := fun q => by qring [q.w, q.x, q.y, q.z]
  have ms : ∀ (c d : K) (A : Mat3 K), (A.smul c).smul d = A.smul (d * c) := fun c d A => by
    mring [c, d, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
  have mm : ∀ (c d : K) (A B : Mat3 K), A.smul c ⬝ B.smul d = (A ⬝ B).smul (c * d) :=
    fun c d A B => by
      mring [c, d, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33, B.a11, B.a12,
        B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
  have nr : ∀ q : Quat K, q.nrm = 4 → (q.smul h).nrm = 1 := fun q hq => by
    have e : (q.smul h).nrm = h * h * q.nrm := by sring [h, q.w, q.x, q.y, q.z]
    rw [e, hq]; exact lc1 [h] (2 * h + 1) hh
  have rot : ∀ M : Mat3 K, M.T ⬝ M = Mat3.one.smul 4 → det3 M = 8 → IsRot (M.smul h) :=
    fun M h1 h2 => by
      refine ⟨?_, ?_⟩
      · rw [show (M.smul h).T = M.T.smul h from rfl, mm, h1, ms,
          show h * h * 4 = 1 from lc1 [h] (2 * h + 1) hh, one_smul3]
      · have e : det3 (M.smul h) = h * h * h * det3 M := by
          sring [h, M.a11, M.a12, M.a13, M.a21, M.a22, M.a23, M.a31, M.a32, M.a33]
        rw [e, h2]; exact lc1 [h] (4 * h * h + 2 * h + 1) hh
  have gate : IsGate ((Depth3.a₂.map f).smul h) ((Depth3.b₂.map f).smul h) (Depth3.g.map f)
      ((Depth3.P₂.map f).smul h) ((Depth3.Q₂.map f).smul h) := by
    refine ⟨nr _ ?_, nr _ ?_, rot _ ?_ ?_, rot _ ?_ ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [← map_qnrm H, Depth3.a_unit, h4]
    · rw [← map_qnrm H, Depth3.b_unit, h4]
    · rw [← map_T3, ← map_mul3 H, Depth3.P_orth, map_smul3 H, map_one3 H, h4]
    · rw [← map_det3 H, Depth3.P_det, h8]
    · rw [← map_T3, ← map_mul3 H, Depth3.Q_orth, map_smul3 H, map_one3 H, h4]
    · rw [← map_det3 H, Depth3.Q_det, h8]
    · have e : ∀ p q : Quat K, Quat.comm (p.smul h) (q.smul h) =
          (Quat.comm p q).smul (h * h * h * h) := fun p q => by
        qring [h, p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
      rw [e, ← map_comm H, Depth3.closed]
      have e2 : (Depth3.g.smul 16).map f = (Depth3.g.map f).smul 16 := by
        refine Quat.ext' ?_ ?_ ?_ ?_ <;> exact (H.mul 16 _).trans (by rw [h16]; rfl)
      rw [e2, qs, show h * h * h * h * 16 = 1 from
        lc1 [h] (8 * h * h * h + 4 * h * h + 2 * h + 1) hh, q1]
    · show h * f 0 = f 0
      rw [show f 0 = 0 from H.nat 0]; exact ring_eq [h]
    · show h * f 0 = f 0
      rw [show f 0 = 0 from H.nat 0]; exact ring_eq [h]
    · have e := congrArg (V3.map f) Depth3.P_axis
      rw [map_mulVec3 H] at e
      rw [smul_mulVec, show (Depth3.g.map f).vec = Depth3.g.vec.map f from rfl, e]; rfl
    · have e := congrArg (V3.map f) Depth3.Q_axis
      rw [map_mulVec3 H] at e
      rw [smul_mulVec, show (Depth3.g.map f).vec = Depth3.g.vec.map f from rfl, e]; rfl
    · intro e
      have e : f 1 = 0 := congrArg V3.z e
      rw [show f 1 = 1 from H.nat 1] at e
      exact ne_of_pos one_pos e
  refine ⟨_, _, _, _, _, gate, ?_, gate.depth2_impossible⟩
  rw [gateS_smul, ← map_gateS H, mm, mm, ← map_mul3 H, ← map_mul3 H,
    show gateS Depth3.a₂ Depth3.b₂ Depth3.P₂ Depth3.Q₂ = Depth3.S₂ from rfl, Depth3.S_cube,
    map_zero3 H]
  generalize h * h * h * h * h * h * h = y
  mring [y]
end Realise

end SpinorBarrington
