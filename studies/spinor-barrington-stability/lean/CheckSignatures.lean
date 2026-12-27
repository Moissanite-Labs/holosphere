import SpinorBarrington
/-
Exact statements of the headline theorems, restated in full and checked against the library.
A change to any statement makes this file fail to compile.
-/
universe u
set_option synthInstance.maxSize 100000
set_option maxRecDepth 100000

open SpinorBarrington V3 Mat3

/-! ## Algebra -/

/-- `quat_assoc` -/
example :
    ∀ {K : Type u} [CRing K] (p q r : Quat K), p ⋆ q ⋆ r = p ⋆ (q ⋆ r) :=
  @quat_assoc

/-- `nrm_mul` -/
example :
    ∀ {K : Type u} [CRing K] (p q : Quat K), (p ⋆ q).nrm = p.nrm * q.nrm :=
  @nrm_mul

/-- `adMat_spec` -/
example :
    ∀ {K : Type u} [CRing K] (q : Quat K) (v : V3 K), q.ad (Quat.mk' 0 v) = Quat.mk' 0 (adMat q ⬝ᵥ v) :=
  @adMat_spec

/-- `adMat_mul` -/
example :
    ∀ {K : Type u} [CRing K] (p q : Quat K), adMat (p ⋆ q) = adMat p ⬝ adMat q :=
  @adMat_mul

/-- `adMat_orth` -/
example :
    ∀ {K : Type u} [CRing K] (q : Quat K), (adMat q).T ⬝ adMat q = Mat3.smul (q.nrm * q.nrm) one :=
  @adMat_orth

/-- `adMat_det` -/
example :
    ∀ {K : Type u} [CRing K] (q : Quat K), det3 (adMat q) = q.nrm * q.nrm * q.nrm :=
  @adMat_det

/-- `cayley_hamilton3` -/
example :
    ∀ {K : Type u} [CRing K] (M : Mat3 K),
      ((M ⬝ M ⬝ M).sub (Mat3.smul (tr3 M) (M ⬝ M))).add ((Mat3.smul (e2_3 M) M).sub (Mat3.smul (det3 M) one)) = Mat3.zero :=
  @cayley_hamilton3

/-- `charpoly3` -/
example :
    ∀ {K : Type u} [CRing K] (M : Mat3 K) (X : K),
      det3 ((Mat3.smul X one).sub M) = X * X * X - tr3 M * (X * X) + e2_3 M * X - det3 M :=
  @charpoly3

/-- `IsRot.orth'` -/
example :
    ∀ {K : Type u} [CRing K] {M : Mat3 K}, IsRot M → M ⬝ M.T = one :=
  @IsRot.orth'

/-- `adMat_isRot` -/
example :
    ∀ {K : Type u} [CRing K] {q : Quat K}, q.nrm = 1 → IsRot (adMat q) :=
  @adMat_isRot

/-- `gate_linearization` -/
example :
    ∀ {K : Type u} [CRing K] {a b : Quat K},
      a.nrm = 1 →
        b.nrm = 1 →
          ∀ (x y : V3 K),
            ((a ⋆ Quat.mk' 0 x ⋆ b ⋆ (a.conj ⋆ b.conj)).sub (a ⋆ b ⋆ (Quat.mk' 0 x ⋆ a.conj ⋆ b.conj))).add
                ((a ⋆ (b ⋆ Quat.mk' 0 y) ⋆ (a.conj ⋆ b.conj)).sub (a ⋆ b ⋆ (a.conj ⋆ (Quat.mk' 0 y ⋆ b.conj)))) =
              a.comm b ⋆ Quat.mk' 0 ((gateU a b one ⬝ᵥ x).add (gateV a b one ⬝ᵥ y)) :=
  @gate_linearization

/-- `schurStable3_rank2` -/
example :
    ∀ {K : Type u} [ORing K] (T E : K), schurStable3 T E 0 ↔ schurStable2 T E :=
  @schurStable3_rank2

/-- `ZSqrt5.irr` -/
example :
    ∀ {a b : Int}, a * a = 5 * (b * b) → a = 0 ∧ b = 0 :=
  @ZSqrt5.irr

/-- `ZSqrt5.ev_pos` -/
example :
    ∀ {K : Type u} [ORing K] {r : K}, r * r = 5 → 0 < r → ∀ {x : ZSqrt5}, 0 < x → 0 < ZSqrt5.ev r x :=
  @ZSqrt5.ev_pos

/-- `ZPhi.phi_sq` -/
example :
    ZPhi.phi * ZPhi.phi = ZPhi.phi + 1 :=
  @ZPhi.phi_sq

/-- `ZPhi.conj_hom` -/
example :
    IsHom ZPhi.conj :=
  @ZPhi.conj_hom

/-- `ZPhi.ev_hom` -/
example :
    ∀ {K : Type u} [CRing K] {p : K}, p * p = p + 1 → IsHom (ZPhi.ev p) :=
  @ZPhi.ev_hom

/-- `ZPhi.ev_pos` -/
example :
    ∀ {K : Type u} [ORing K] {p : K}, p * p = p + 1 → 0 < p → ∀ {x : ZPhi}, 0 < x → 0 < ZPhi.ev p x :=
  @ZPhi.ev_pos

/-- `Quartic.s_minpoly` -/
example :
    Quartic.s * Quartic.s * Quartic.s * Quartic.s - 4 * (Quartic.s * Quartic.s) + 2 = 0 :=
  @Quartic.s_minpoly

/-- `Quartic.s_sq_add_t_sq` -/
example :
    Quartic.s * Quartic.s + Quartic.t * Quartic.t = 4 :=
  @Quartic.s_sq_add_t_sq

/-- `Tow.ev_hom` -/
example :
    ∀ {K : Type u} [CRing K] {r w : K}, r * r = 5 → w * w = 10 - 2 * r → IsHom (Tow.ev r w) :=
  @Tow.ev_hom

/-- `Tow.ev_pos` -/
example :
    ∀ {K : Type u} [ORing K] {r w : K},
      r * r = 5 → 0 < r → w * w = 10 - 2 * r → 0 < w → ∀ {z : Tow}, z.Pos → 0 < Tow.ev r w z :=
  @Tow.ev_pos

/-! ## WindowAndFormula -/

/-- `winPoly_eq` -/
example :
    ∀ {K : Type u} [ORing K] (c : K), winPoly c = 1 - 2 * (1 - c) * ((1 + c) * (1 + c)) :=
  @winPoly_eq

/-- `window_closure` -/
example :
    ∀ {K : Type u} [ORing K] {c s d : K},
      c * c + s * s = 1 →
        c ≠ 1 → 1 - 2 * (s * s * (s * s)) * (1 - d * d) = c → 2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1 :=
  @window_closure

/-- `window_ineq` -/
example :
    ∀ {K : Type u} [ORing K] {c d : K},
      c * c ≤ 1 → 2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1 → 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) :=
  @window_ineq

/-- `cayley_window` -/
example :
    ∀ {K : Type u} [ORing K] {c u : K},
      0 < 1 + u → (1 + u) * c = 1 - u → (1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) ↔ (1 + u) * (1 + u) * (1 + u) ≤ 16 * u) :=
  @cayley_window

/-- `winNum_spec` -/
example :
    ∀ {K : Type u} [ORing K] (n : Int) (x : K), 10000 * x = zc n → 10000 * 10000 * 10000 * winPoly x = zc (winNum n) :=
  @winNum_spec

/-- `bracket_minus` -/
example :
    0 < winNum (-4031) ∧ winNum (-4030) < 0 :=
  @bracket_minus

/-- `bracket_plus` -/
example :
    winNum 8546 < 0 ∧ 0 < winNum 8547 :=
  @bracket_plus

/-- `window_lower` -/
example :
    ∀ {K : Type u} [ORing K] {c : K}, c * c ≤ 1 → 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) → -4031 < 10000 * c :=
  @window_lower

/-- `window_upper` -/
example :
    ∀ {K : Type u} [ORing K] {c : K}, 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) → 10000 * c < 8547 :=
  @window_upper

/-- `lipschitz_gt_one` -/
example :
    ∀ {K : Type u} [ORing K] {c : K}, c * c < 1 → 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) → 1 < 4 * (1 - c * c) :=
  @lipschitz_gt_one

/-- `lipschitz_const` -/
example :
    (1038 : Int) * 1038 < 1078 * 1000 :=
  @lipschitz_const

/-- `lipschitz_gt` -/
example :
    ∀ {K : Type u} [ORing K] {c : K},
      c * c ≤ 1 → 1 ≤ 2 * (1 - c) * ((1 + c) * (1 + c)) → 1078 < 1000 * (4 * (1 - c * c)) :=
  @lipschitz_gt

/-- `formula_root_free` -/
example :
    ∀ {K : Type u} [ORing K] {a1 b1 d p q : K},
      d * d ≤ 1 →
        0 ≤ p →
          0 ≤ q →
            p * p = 1 - a1 * a1 →
              q * q = 1 - b1 * b1 → 0 ≤ 1 - d * d - a1 * a1 - b1 * b1 + 2 * d * a1 * b1 → 1 - d * d ≤ (p + q) * (p + q) :=
  @formula_root_free

/-- `formula_instability_scalar` -/
example :
    ∀ {K : Type u} [ORing K] {a1 b1 c s d p q : K},
      c * c + s * s = 1 →
        0 ≤ 1 + c →
          2 * (1 - c) * ((1 + c) * (1 + c)) * (1 - d * d) = 1 →
            d * d ≤ 1 →
              0 ≤ p →
                0 ≤ q →
                  p * p = 1 - a1 * a1 →
                    q * q = 1 - b1 * b1 →
                      0 ≤ 1 - d * d - a1 * a1 - b1 * b1 + 2 * d * a1 * b1 →
                        2 ≤ (1 + c) * ((2 * s * p + 2 * s * q) * (2 * s * p + 2 * s * q)) :=
  @formula_instability_scalar

/-- `formula_attained` -/
example :
    ∀ {K : Type u} [ORing K] {d p q : K},
      p * p = 1 - 1 * 1 → q * q = 1 - d * d → p = 0 ∧ (p + q) * (p + q) = 1 - d * d :=
  @formula_attained

/-- `comm_vec` -/
example :
    ∀ {K : Type u} [CRing K] (a b : Quat K),
      (a.comm b).vec =
        fr a.vec b.vec (2 * a.w * b.vec.dot b.vec + 2 * b.w * a.vec.dot b.vec)
          (-(2 * a.w * a.vec.dot b.vec) - 2 * b.w * a.vec.dot a.vec) (2 * (a.w * b.w - a.vec.dot b.vec)) :=
  @comm_vec

/-- `comm_re` -/
example :
    ∀ {K : Type u} [CRing K] {a b : Quat K}, a.nrm = 1 → b.nrm = 1 → (a.comm b).w = 1 - 2 * (a.vec.cross b.vec).nsq :=
  @comm_re

/-- `closure_identity` -/
example :
    ∀ {K : Type u} [CRing K] {c s d : K} {A B : V3 K},
      c * c + s * s = 1 →
        A.dot A = 1 →
          B.dot B = 1 →
            A.dot B = d →
              ((Quat.mk' c (V3.smul s A)).comm (Quat.mk' c (V3.smul s B))).w = 1 - 2 * (s * s * (s * s)) * (1 - d * d) :=
  @closure_identity

/-- `IsGate.of_quat` -/
example :
    ∀ {K : Type u} [CRing K] {p q g : Quat K},
      p.nrm = 1 →
        q.nrm = 1 →
          g.nrm = 1 → (p.ad g).comm (q.ad g) = g → g.vec ≠ V3.zero → IsGate (p.ad g) (q.ad g) g (adMat p) (adMat q) :=
  @IsGate.of_quat

/-- `IsGate.window` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → 1 ≤ 2 * (1 - g.w) * ((1 + g.w) * (1 + g.w)) :=
  @IsGate.window

/-- `IsGate.window_bracket` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → -4031 < 10000 * g.w ∧ 10000 * g.w < 8547 :=
  @IsGate.window_bracket

/-- `IsGate.Z_UZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → g.vec.dot (gateU a b P ⬝ᵥ g.vec) = 2 * g.w * (1 - g.w) :=
  @IsGate.Z_UZ

/-- `IsGate.Z_VZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → g.vec.dot (gateV a b Q ⬝ᵥ g.vec) = 2 * g.w * (1 - g.w) :=
  @IsGate.Z_VZ

/-- `IsGate.Z_SZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → g.vec.dot (gateS a b P Q ⬝ᵥ g.vec) = 4 * g.w * (1 - g.w) :=
  @IsGate.Z_SZ

/-- `IsGate.nsq_UZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → (gateU a b P ⬝ᵥ g.vec).nsq = 2 * (1 - g.w) :=
  @IsGate.nsq_UZ

/-- `IsGate.nsq_VZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → (gateV a b Q ⬝ᵥ g.vec).nsq = 2 * (1 - g.w) :=
  @IsGate.nsq_VZ

/-- `IsGate.nsq_U` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ (x : V3 K), (gateU a b P ⬝ᵥ x).nsq = 4 * ((1 - g.w * g.w) * x.nsq - b.vec.dot (P ⬝ᵥ x) * b.vec.dot (P ⬝ᵥ x)) :=
  @IsGate.nsq_U

/-- `IsGate.nsq_V` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ (x : V3 K), (gateV a b Q ⬝ᵥ x).nsq = 4 * ((1 - g.w * g.w) * x.nsq - a.vec.dot (Q ⬝ᵥ x) * a.vec.dot (Q ⬝ᵥ x)) :=
  @IsGate.nsq_V

/-- `IsGate.U_expands` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → ∀ {x : V3 K}, x ≠ V3.zero → b.vec.dot (P ⬝ᵥ x) = 0 → 1078 * x.nsq < 1000 * (gateU a b P ⬝ᵥ x).nsq :=
  @IsGate.U_expands

/-- `IsGate.V_expands` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → ∀ {x : V3 K}, x ≠ V3.zero → a.vec.dot (Q ⬝ᵥ x) = 0 → 1078 * x.nsq < 1000 * (gateV a b Q ⬝ᵥ x).nsq :=
  @IsGate.V_expands

/-- `IsGate.axial_U` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z : V3 K}, V3.smul s z = g.vec → s * s = 1 - g.w * g.w → (1 + g.w) * z.dot (gateU a b P ⬝ᵥ z) = 2 * g.w :=
  @IsGate.axial_U

/-- `IsGate.axial_V` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z : V3 K}, V3.smul s z = g.vec → s * s = 1 - g.w * g.w → (1 + g.w) * z.dot (gateV a b Q ⬝ᵥ z) = 2 * g.w :=
  @IsGate.axial_V

/-- `IsGate.axial_S` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z : V3 K}, V3.smul s z = g.vec → s * s = 1 - g.w * g.w → (1 + g.w) * z.dot (gateS a b P Q ⬝ᵥ z) = 4 * g.w :=
  @IsGate.axial_S

/-- `IsGate.axial_nsq_U` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z : V3 K}, V3.smul s z = g.vec → s * s = 1 - g.w * g.w → (1 + g.w) * (gateU a b P ⬝ᵥ z).nsq = 2 :=
  @IsGate.axial_nsq_U

/-- `IsGate.axial_nsq_V` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z : V3 K}, V3.smul s z = g.vec → s * s = 1 - g.w * g.w → (1 + g.w) * (gateV a b Q ⬝ᵥ z).nsq = 2 :=
  @IsGate.axial_nsq_V

/-- `IsGate.formula_instability` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ (y : V3 K) {nU nV : K},
          0 ≤ nU →
            0 ≤ nV →
              nU * nU = ((gateU a b P).T ⬝ᵥ y).nsq →
                nV * nV = ((gateV a b Q).T ⬝ᵥ y).nsq → 2 * y.nsq ≤ (1 + g.w) * ((nU + nV) * (nU + nV)) :=
  @IsGate.formula_instability

/-- `IsGate.formula_attained_a` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        (gateV a b Q).T ⬝ᵥ adMat (b ⋆ a) ⬝ᵥ a.vec = V3.zero ∧
          (1 + g.w) * ((gateU a b P).T ⬝ᵥ adMat (b ⋆ a) ⬝ᵥ a.vec).nsq = 2 * (adMat (b ⋆ a) ⬝ᵥ a.vec).nsq :=
  @IsGate.formula_attained_a

/-- `Grp.nclos_perfect` -/
example :
    ∀ {G : Type u} [Grp G] {g p q : G},
      Grp.cm (Grp.cj p g) (Grp.cj q g) = g → ∀ (x : G), Grp.NClos g x ↔ Grp.Der (Grp.NClos g) x :=
  @Grp.nclos_perfect

/-- `Grp.solvable_obstruction` -/
example :
    ∀ {G : Type u} [Grp G] {g p q : G},
      Grp.cm (Grp.cj p g) (Grp.cj q g) = g → ∀ (n : Nat), (∀ (x : G), Grp.derived n x → x = Grp.one) → g = Grp.one :=
  @Grp.solvable_obstruction

/-! ## RefreshAndDepth2 -/

/-- `rankLeOne_of_sq_zero` -/
example :
    ∀ {K : Type u} [ORing K] {M : Mat3 K}, M ⬝ M = Mat3.zero → M.RankLeOne :=
  @rankLeOne_of_sq_zero

/-- `IsGate.nu_Sz` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z B : V3 K},
          V3.smul s z = g.vec →
            V3.smul s B = b.vec → s * s = 1 - g.w * g.w → (1 + g.w) * (adMat (b ⋆ a) ⬝ᵥ B).dot (gateS a b P Q ⬝ᵥ z) = 1 :=
  @IsGate.nu_Sz

/-- `IsGate.nv_Sz` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        ∀ {s : K} {z A : V3 K},
          V3.smul s z = g.vec →
            V3.smul s A = a.vec → s * s = 1 - g.w * g.w → (1 + g.w) * (adMat b ⬝ᵥ A).dot (gateS a b P Q ⬝ᵥ z) = -1 :=
  @IsGate.nv_Sz

/-- `IsGate.nu_SZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → (adMat (b ⋆ a) ⬝ᵥ b.vec).dot (gateS a b P Q ⬝ᵥ g.vec) = 1 - g.w :=
  @IsGate.nu_SZ

/-- `IsGate.nv_SZ` -/
example :
    ∀ {K : Type u} [CRing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → (adMat b ⬝ᵥ a.vec).dot (gateS a b P Q ⬝ᵥ g.vec) = -(1 - g.w) :=
  @IsGate.nv_SZ

/-- `IsGate.orientation` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        (gateU a b P).T ⬝ᵥ adMat b ⬝ᵥ a.vec = ((gateV a b Q).T ⬝ᵥ adMat (b ⋆ a) ⬝ᵥ b.vec).neg →
          (gateU a b P).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec).cross (adMat b ⬝ᵥ a.vec) =
              ((gateV a b Q).T ⬝ᵥ (adMat (b ⋆ a) ⬝ᵥ b.vec).cross (adMat b ⬝ᵥ a.vec)).neg →
            P.T ⬝ᵥ b.vec = (Q.T ⬝ᵥ a.vec).neg ∧ a.vec.dot b.vec = 0 :=
  @IsGate.orientation

/-- `IsGate.endpoint_scaled` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        g.vec.dot ((adMat (b ⋆ a) ⬝ᵥ b.vec).cross (adMat b ⬝ᵥ a.vec)) *
            ((adMat (b ⋆ a) ⬝ᵥ b.vec).cross (adMat b ⬝ᵥ a.vec)).dot (gateS a b P Q ⬝ᵥ g.vec) =
          2 * g.w * (g.w * g.w - a.vec.dot b.vec) * ((1 - g.w) * (1 - g.w)) :=
  @IsGate.endpoint_scaled

/-- `IsGate.endpoint_identity` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        a.vec.dot b.vec = 0 →
          ∀ {s : K} {z zz : V3 K},
            V3.smul s z = g.vec →
              s * s = 1 - g.w * g.w →
                V3.smul (s * s) zz = (adMat (b ⋆ a) ⬝ᵥ b.vec).cross (adMat b ⬝ᵥ a.vec) →
                  (1 + g.w) * (1 + g.w) * (z.dot zz * zz.dot (gateS a b P Q ⬝ᵥ z)) = 2 * g.w * (1 + 2 * g.w) :=
  @IsGate.endpoint_identity

/-- `IsGate.endpoint_ne_zero` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → a.vec.dot b.vec = 0 → 2 * g.w * (1 + 2 * g.w) ≠ 0 :=
  @IsGate.endpoint_ne_zero

/-- `IsGate.ker_step` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q →
        (gateS a b P Q).RankLeOne →
          P.T ⬝ᵥ (adMat b ⬝ᵥ a.vec).sub a.vec = Q.T ⬝ᵥ (adMat a ⬝ᵥ b.vec).sub b.vec ∧
            (gateS a b P Q).T ⬝ᵥ adMat (b ⋆ a) ⬝ᵥ a.vec.cross b.vec = V3.zero :=
  @IsGate.ker_step

/-- `IsGate.rank_ge_two` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K}, IsGate a b g P Q → ¬(gateS a b P Q).RankLeOne :=
  @IsGate.rank_ge_two

/-- `IsGate.depth2_impossible` -/
example :
    ∀ {K : Type u} [ORing K] {a b g : Quat K} {P Q : Mat3 K},
      IsGate a b g P Q → gateS a b P Q ⬝ gateS a b P Q ≠ Mat3.zero :=
  @IsGate.depth2_impossible

/-- `Depth3.closed` -/
example :
    Depth3.a₂.comm Depth3.b₂ = Quat.smul 16 Depth3.g :=
  @Depth3.closed

/-- `Depth3.S_cube` -/
example :
    Depth3.S₂ ⬝ Depth3.S₂ ⬝ Depth3.S₂ = Mat3.zero :=
  @Depth3.S_cube

/-- `Depth3.S_sq_ne` -/
example :
    Depth3.S₂ ⬝ Depth3.S₂ ≠ Mat3.zero :=
  @Depth3.S_sq_ne

/-- `Depth3.S_sq_entry` -/
example :
    (Depth3.S₂ ⬝ Depth3.S₂).a23 = 16384 * (4 - 2 * (Quartic.s * Quartic.s)) :=
  @Depth3.S_sq_entry

/-- `gateS_smul` -/
example :
    ∀ {K : Type u} [CRing K] (k : K) (a b : Quat K) (P Q : Mat3 K),
      gateS (Quat.smul k a) (Quat.smul k b) (Mat3.smul k P) (Mat3.smul k Q) =
        Mat3.smul (k * k * k * k * k * k * k) (gateS a b P Q) :=
  @gateS_smul

/-- `depth3_refresh` -/
example :
    ∀ {K : Type u} [ORing K] {x h : K},
      2 * h = 1 →
        x * x * x * x - 4 * (x * x) + 2 = 0 →
          ∃ (a : Quat K),
            ∃ (b : Quat K),
              ∃ (g : Quat K),
                ∃ (P : Mat3 K),
                  ∃ (Q : Mat3 K),
                    IsGate a b g P Q ∧
                      gateS a b P Q ⬝ gateS a b P Q ⬝ gateS a b P Q = Mat3.zero ∧ gateS a b P Q ⬝ gateS a b P Q ≠ Mat3.zero :=
  @depth3_refresh

/-! ## TreeContraction -/

/-- `q2_pos` -/
example :
    ∀ {K : Type u} [ORing K] {x y z u v : K}, 0 < x → 0 < x * z - y * y → u ≠ 0 ∨ v ≠ 0 → 0 < q2 x y z u v :=
  @q2_pos

/-- `trace_duality_scaled` -/
example :
    ∀ {K : Type u} [ORing K] {k l : K} {U V A B : Mat3 K},
      Sylvester3 (dualGap k l U V (A ⬝ A.T) (B ⬝ B.T)) →
        ∀ {H : Mat3 K},
          PosDef H →
            (∀ (x : V3 K), k * (U ⬝ᵥ x).dot (H ⬝ᵥ U ⬝ᵥ x) ≤ l * x.dot (H ⬝ᵥ x)) →
              (∀ (x : V3 K), k * (V ⬝ᵥ x).dot (H ⬝ᵥ V ⬝ᵥ x) ≤ l * x.dot (H ⬝ᵥ x)) → False :=
  @trace_duality_scaled

/-- `trace_duality` -/
example :
    ∀ {K : Type u} [ORing K] {r : K} {U V A B : Mat3 K},
      Sylvester3 (dualGap 1 (r * r) U V (A ⬝ A.T) (B ⬝ B.T)) →
        ¬∃ (H : Mat3 K),
            PosDef H ∧ LoewnerLe (U.T ⬝ H ⬝ U) (Mat3.smul (r * r) H) ∧ LoewnerLe (V.T ⬝ H ⬝ V) (Mat3.smul (r * r) H) :=
  @trace_duality

/-- `word_bound` -/
example :
    ∀ {K : Type u} [ORing K] {k l : K},
      0 < k →
        0 < l →
          ∀ {U V : Mat3 K} {N : V3 K → K},
            (∀ (x : V3 K), l * N (U ⬝ᵥ x) ≤ k * N x) →
              (∀ (x : V3 K), l * N (V ⬝ᵥ x) ≤ k * N x) →
                ∀ (x : V3 K) (w : List Bool), kpow l w.length * N (word U V w x) ≤ kpow k w.length * N x :=
  @word_bound

/-- `Lift.isGate` -/
example :
    ∀ {K : Type u} [ORing K] {r w : K},
      r * r = 5 →
        w * w = 10 - 2 * r →
          0 < w →
            ∀ {a' b' : Quat Tow} {P' Q' : Mat3 Tow} {den : Nat},
              (CSemi.nat den : K) ≠ 0 →
                ScaledGate a' b' P' Q' den →
                  ∀ {a b g : Quat K} {P Q : Mat3 K}, Lift (Tow.ev r w) a' b' P' Q' den a b g P Q → IsGate a b g P Q :=
  @Lift.isGate

/-- `gateUV_smul` -/
example :
    ∀ {K : Type u} [CRing K] (k m : K) (a b : Quat K) (P : Mat3 K),
      gateU (Quat.smul k a) (Quat.smul k b) (Mat3.smul m P) = Mat3.smul (k * k * k * k * (k * k) * m) (gateU a b P) ∧
        gateV (Quat.smul k a) (Quat.smul k b) (Mat3.smul m P) = Mat3.smul (k * k * k * k * (k * k) * m) (gateV a b P) :=
  @gateUV_smul

/-- `NegBranch.scaled_gate` -/
example :
    ScaledGate NegBranch.a NegBranch.b NegBranch.P NegBranch.Q NegBranch.den :=
  @NegBranch.scaled_gate

/-- `NegBranch.branch` -/
example :
    5 * NegBranch.a.vec.dot NegBranch.b.vec = -(Tow.sqrt5 * NegBranch.a.vec.dot NegBranch.a.vec) :=
  @NegBranch.branch

/-- `NegBranch.gauge` -/
example :
    Mat3.smul 200 NegBranch.P = Mat3.smul (CSemi.nat NegBranch.den) (NegBranch.P₀ ⬝ halfAngle 1 2) ∧
      Mat3.smul 200 NegBranch.Q = Mat3.smul (CSemi.nat NegBranch.den) (NegBranch.Q₀ ⬝ halfAngle (-2) 1) :=
  @NegBranch.gauge

/-- `NegBranch.jacobians` -/
example :
    gateU NegBranch.a NegBranch.b NegBranch.P = Mat3.smul 4096000000 NegBranch.U ∧
      gateV NegBranch.a NegBranch.b NegBranch.Q = Mat3.smul 4096000000 NegBranch.V :=
  @NegBranch.jacobians

/-- `NegBranch.common_kernel` -/
example :
    NegBranch.U ⬝ᵥ NegBranch.ker = V3.zero ∧
      NegBranch.V ⬝ᵥ NegBranch.ker = V3.zero ∧ NegBranch.r1.dot NegBranch.ker = 0 ∧ NegBranch.r2.dot NegBranch.ker = 0 :=
  @NegBranch.common_kernel

/-- `NegBranch.intertwine` -/
example :
    (NegBranch.U.T ⬝ᵥ NegBranch.r1 = (V3.smul NegBranch.MU.a NegBranch.r1).add (V3.smul NegBranch.MU.b NegBranch.r2) ∧
        NegBranch.U.T ⬝ᵥ NegBranch.r2 = (V3.smul NegBranch.MU.c NegBranch.r1).add (V3.smul NegBranch.MU.d NegBranch.r2)) ∧
      NegBranch.V.T ⬝ᵥ NegBranch.r1 = (V3.smul NegBranch.MV.a NegBranch.r1).add (V3.smul NegBranch.MV.b NegBranch.r2) ∧
        NegBranch.V.T ⬝ᵥ NegBranch.r2 = (V3.smul NegBranch.MV.c NegBranch.r1).add (V3.smul NegBranch.MV.d NegBranch.r2) :=
  @NegBranch.intertwine

/-- `NegBranch.sylvester_U` -/
example :
    (gapA 14440000 400 NegBranch.MU).Pos ∧
      (gapA 14440000 400 NegBranch.MU * gapC 14440000 400 NegBranch.MU -
          gapB 14440000 400 NegBranch.MU * gapB 14440000 400 NegBranch.MU).Pos :=
  @NegBranch.sylvester_U

/-- `NegBranch.sylvester_V` -/
example :
    (gapA 14440000 400 NegBranch.MV).Pos ∧
      (gapA 14440000 400 NegBranch.MV * gapC 14440000 400 NegBranch.MV -
          gapB 14440000 400 NegBranch.MV * gapB 14440000 400 NegBranch.MV).Pos :=
  @NegBranch.sylvester_V

/-- `NegBranch.sylvester_strict` -/
example :
    ((gapA 345960000 10000 NegBranch.MU).Pos ∧
        (gapA 345960000 10000 NegBranch.MU * gapC 345960000 10000 NegBranch.MU -
            gapB 345960000 10000 NegBranch.MU * gapB 345960000 10000 NegBranch.MU).Pos) ∧
      (gapA 345960000 10000 NegBranch.MV).Pos ∧
        (gapA 345960000 10000 NegBranch.MV * gapC 345960000 10000 NegBranch.MV -
            gapB 345960000 10000 NegBranch.MV * gapB 345960000 10000 NegBranch.MV).Pos :=
  @NegBranch.sylvester_strict

/-- `NegBranch.contraction` -/
example :
    ∀ {K : Type u} [ORing K] {r w : K},
      r * r = 5 →
        0 < r →
          w * w = 10 - 2 * r →
            0 < w →
              ∀ {a₀ b₀ g₀ : Quat K} {P₁ Q₁ : Mat3 K},
                Lift (Tow.ev r w) NegBranch.a NegBranch.b NegBranch.P NegBranch.Q NegBranch.den a₀ b₀ g₀ P₁ Q₁ →
                  IsGate a₀ b₀ g₀ P₁ Q₁ ∧
                    (∀ (x : V3 K),
                        400 *
                            qNorm (V3.map (Tow.ev r w) NegBranch.r1) (V3.map (Tow.ev r w) NegBranch.r2)
                              (gateU a₀ b₀ P₁ ⬝ᵥ x) ≤
                          361 * qNorm (V3.map (Tow.ev r w) NegBranch.r1) (V3.map (Tow.ev r w) NegBranch.r2) x) ∧
                      (∀ (x : V3 K),
                          400 *
                              qNorm (V3.map (Tow.ev r w) NegBranch.r1) (V3.map (Tow.ev r w) NegBranch.r2)
                                (gateV a₀ b₀ Q₁ ⬝ᵥ x) ≤
                            361 * qNorm (V3.map (Tow.ev r w) NegBranch.r1) (V3.map (Tow.ev r w) NegBranch.r2) x) ∧
                        ∀ (c : Bool) (s : List Bool) (x : V3 K),
                          kpow 10000 s.length * (word (gateU a₀ b₀ P₁) (gateV a₀ b₀ Q₁) (c :: s) x).nsq ≤
                            105 * (kpow 8649 s.length * x.nsq) :=
  @NegBranch.contraction

/-- `PosBranch.scaled_gate` -/
example :
    ScaledGate PosBranch.a PosBranch.b PosBranch.P PosBranch.Q PosBranch.den :=
  @PosBranch.scaled_gate

/-- `PosBranch.branch` -/
example :
    5 * PosBranch.a.vec.dot PosBranch.b.vec = Tow.sqrt5 * PosBranch.a.vec.dot PosBranch.a.vec :=
  @PosBranch.branch

/-- `PosBranch.gauge` -/
example :
    Mat3.smul 611580297640 PosBranch.P = Mat3.smul (CSemi.nat PosBranch.den) (PosBranch.P₀ ⬝ halfAngle (-72729) 100000) ∧
      Mat3.smul 44204925901160 PosBranch.Q = Mat3.smul (CSemi.nat PosBranch.den) (PosBranch.Q₀ ⬝ halfAngle 324227 1000000) :=
  @PosBranch.gauge

/-- `PosBranch.jacobians` -/
example :
    gateU PosBranch.a PosBranch.b PosBranch.P = Mat3.smul 4096000000 PosBranch.U ∧
      gateV PosBranch.a PosBranch.b PosBranch.Q = Mat3.smul 4096000000 PosBranch.V :=
  @PosBranch.jacobians

/-- `PosBranch.sylvester` -/
example :
    PosBranch.W.a11.Pos ∧
      (PosBranch.W.a11 * PosBranch.W.a22 - PosBranch.W.a12 * PosBranch.W.a12).Pos ∧ (det3 PosBranch.W).Pos :=
  @PosBranch.sylvester

/-- `PosBranch.no_quadratic_contraction` -/
example :
    ∀ {K : Type u} [ORing K] {r w : K},
      r * r = 5 →
        0 < r →
          w * w = 10 - 2 * r →
            0 < w →
              ∀ {a₀ b₀ g₀ : Quat K} {P₁ Q₁ : Mat3 K},
                Lift (Tow.ev r w) PosBranch.a PosBranch.b PosBranch.P PosBranch.Q PosBranch.den a₀ b₀ g₀ P₁ Q₁ →
                  IsGate a₀ b₀ g₀ P₁ Q₁ ∧
                    ∀ (ρ : K),
                      10000 * (ρ * ρ) ≤ 11881 →
                        ¬∃ (H : Mat3 K),
                            PosDef H ∧
                              LoewnerLe ((gateU a₀ b₀ P₁).T ⬝ H ⬝ gateU a₀ b₀ P₁) (Mat3.smul (ρ * ρ) H) ∧
                                LoewnerLe ((gateV a₀ b₀ Q₁).T ⬝ H ⬝ gateV a₀ b₀ Q₁) (Mat3.smul (ρ * ρ) H) :=
  @PosBranch.no_quadratic_contraction

/-! ## Discrete2I -/

/-- `icos_length` -/
example :
    icos.length = 120 :=
  @icos_length

/-- `icos_nodup` -/
example :
    icos.Nodup :=
  @icos_nodup

/-- `icos_nrm` -/
example :
    ∀ (q : Quat ZPhi), q ∈ icos → q.nrm = 4 :=
  @icos_nrm

/-- `icos_one` -/
example :
    one2 ∈ icos :=
  @icos_one

/-- `icos_conj` -/
example :
    ∀ (q : Quat ZPhi), q ∈ icos → q.conj ∈ icos :=
  @icos_conj

/-- `icos_closed` -/
example :
    ∀ (p : Quat ZPhi), p ∈ icos → ∀ (q : Quat ZPhi), q ∈ icos → ∃ (r : Quat ZPhi), r ∈ icos ∧ p ⋆ q = Quat.smul 2 r :=
  @icos_closed

/-- `class_table` -/
example :
    classB g3 20 3 = true ∧
      classB g4 30 4 = true ∧
        classB g5m 12 5 = true ∧
          classB g5p 12 5 = true ∧ classB g6 20 6 = true ∧ classB g10p 12 10 = true ∧ classB g10m 12 10 = true :=
  @class_table

/-- `count_ord3` -/
example :
    commCount 1 g3 = 0 ∧ commCount (-1) g3 = 6 :=
  @count_ord3

/-- `count_ord4` -/
example :
    commCount 1 g4 = 0 ∧ commCount (-1) g4 = 0 :=
  @count_ord4

/-- `count_ord5m` -/
example :
    commCount 1 g5m = 0 ∧ commCount (-1) g5m = 10 :=
  @count_ord5m

/-- `count_ord5p` -/
example :
    commCount 1 g5p = 0 ∧ commCount (-1) g5p = 10 :=
  @count_ord5p

/-- `count_ord6` -/
example :
    commCount 1 g6 = 6 ∧ commCount (-1) g6 = 0 :=
  @count_ord6

/-- `count_ord10p` -/
example :
    commCount 1 g10p = 10 ∧ commCount (-1) g10p = 0 :=
  @count_ord10p

/-- `count_ord10m` -/
example :
    commCount 1 g10m = 10 ∧ commCount (-1) g10m = 0 :=
  @count_ord10m

/-- `comm_ad` -/
example :
    ∀ {K : Type u} [CRing K] {p : Quat K}, p.nrm = 1 → ∀ (a b : Quat K), (p.ad a).comm (p.ad b) = p.ad (a.comm b) :=
  @comm_ad

/-- `window_scaled` -/
example :
    ∀ {K : Type u} [ORing K] {a b : Quat K} {w v : K},
      a.nrm = 4 → b.nrm = 4 → a.w = w → b.w = w → (a.comm b).w = v → 16 - v ≤ 2 * ((4 - w * w) * (4 - w * w)) :=
  @window_scaled

/-- `window_exclusion` -/
example :
    ∀ {a b : Quat ZPhi},
      a.nrm = 4 →
        b.nrm = 4 →
          (a.w = -ZPhi.phi → b.w = -ZPhi.phi → (a.comm b).w ≠ 8 * -ZPhi.phi) ∧ (a.w = -1 → b.w = -1 → (a.comm b).w ≠ 8 * -1) :=
  @window_exclusion

/-- `galois_exclusion` -/
example :
    ∀ {a b : Quat ZPhi}, a.nrm = 4 → b.nrm = 4 → a.w = ZPhi.phi - 1 → b.w = ZPhi.phi - 1 → (a.comm b).w ≠ 8 * (ZPhi.phi - 1) :=
  @galois_exclusion

/-- `minus_one_exclusion` -/
example :
    ∀ {a b : Quat ZPhi},
      a.nrm = 4 →
        b.nrm = 4 →
          (a.w = ZPhi.phi → b.w = ZPhi.phi → (a.comm b).w ≠ 8 * -ZPhi.phi) ∧
            (a.w = 1 - ZPhi.phi → b.w = 1 - ZPhi.phi → (a.comm b).w ≠ 8 * -(1 - ZPhi.phi)) ∧
              (a.w = 1 → b.w = 1 → (a.comm b).w ≠ 8 * -1) :=
  @minus_one_exclusion

/-- `order4_exclusion` -/
example :
    ∀ (a : Quat ZPhi), a ∈ icos → ∀ (b : Quat ZPhi), b ∈ icos → a.w = 0 → b.w = 0 → (a.comm b).w ≠ 0 :=
  @order4_exclusion

/-- `gate_classes` -/
example :
    ∀ (a : Quat ZPhi),
      a ∈ icos →
        ∀ (b : Quat ZPhi),
          b ∈ icos →
            ∀ (g : Quat ZPhi),
              a.w = b.w →
                a.w = g.w → g.w ≠ 2 → g.w ≠ -2 → a.comm b = Quat.smul 8 g → g.w = 1 ∨ g.w = ZPhi.phi ∨ g.w = 1 - ZPhi.phi :=
  @gate_classes

/-- `orderSixAudit` -/
example :
    (g6 ∈ icos ∧ P₀ ∈ icos ∧ Q₀ ∈ icos) ∧
      (g6.nrm = 4 ∧ P₀.nrm = 4 ∧ Q₀.nrm = 4) ∧
        (P₀.ad g6).comm (Q₀.ad g6) = Quat.smul 2048 g6 ∧
          tr3 (jac g6 P₀ Q₀) = 1048576 * (1 - ZPhi.phi) ∧
            e2_3 (jac g6 P₀ Q₀) = 0 ∧ det3 (jac g6 P₀ Q₀) = 0 ∧ ZPhi.phi * (1 - ZPhi.phi) = -1 :=
  @orderSixAudit

/-- `s119Audit` -/
example :
    (g10p ∈ icos ∧ gₐ ∈ icos ∧ g_b ∈ icos) ∧
      (g10p.nrm = 4 ∧ gₐ.nrm = 4 ∧ g_b.nrm = 4) ∧
        (gₐ.ad g10p).comm (g_b.ad g10p) = Quat.smul 2048 g10p ∧
          (2 * ZPhi.phi - 1) * (2 * ZPhi.phi - 1) = 5 ∧
            ∃ (T : ZPhi),
              ∃ (E : ZPhi),
                ∃ (D : ZPhi),
                  tr3 (jac g10p gₐ g_b) = 1048576 * T ∧
                    e2_3 (jac g10p gₐ g_b) = 1048576 * 1048576 * E ∧
                      det3 (jac g10p gₐ g_b) = 1048576 * 1048576 * 1048576 * D ∧
                        ∀ (X : ZPhi),
                          X * X * X - T * (X * X) + E * X - D =
                            (X - ZPhi.phi) * (X * X - (2 * ZPhi.phi - 1 - 1) * X + (3 - (2 * ZPhi.phi - 1))) :=
  @s119Audit

/-- `onTarget_iff` -/
example :
    ∀ (S : Mat3 ZPhi), onTarget S = true ↔ tr3 S = 1048576 * (1 - ZPhi.phi) ∧ e2_3 S = 0 ∧ det3 S = 0 :=
  @onTarget_iff

/-- `unitE_sound` -/
example :
    ∀ {U : Mat3 ZPhi},
      unitE U = true →
        det3 U = 0 ∧
          (e2_3 U = two40 * 1 ∨
            e2_3 U = two40 * -1 ∨ e2_3 U = two40 * (2 * ZPhi.phi - 1) ∨ e2_3 U = two40 * -(2 * ZPhi.phi - 1)) :=
  @unitE_sound

/-- `rejB_sound` -/
example :
    ∀ {S : Mat3 ZPhi}, rejB S = true → SchurReject 135266304 (100 * tr3 S) (10000 * e2_3 S) (1000000 * det3 S) :=
  @rejB_sound

/-- `order6_enumeration` -/
example :
    countPairs (isGate g6) icos icos = 216 ∧
      countPairs (fun (P Q : Quat ZPhi) => andB (isGate g6 P Q) (onTarget (jac g6 P Q))) icos icos = 12 ∧
        ∀ (P : Quat ZPhi),
          P ∈ icos →
            ∀ (Q : Quat ZPhi),
              Q ∈ icos →
                isGate g6 P Q = true →
                  unitE (gateU (P.ad g6) (Q.ad g6) (adMat P)) = true ∧ unitE (gateV (P.ad g6) (Q.ad g6) (adMat Q)) = true :=
  @order6_enumeration

/-- `order10p_enumeration` -/
example :
    countPairs (isGate g10p) icos icos = 1000 ∧
      ∀ (P : Quat ZPhi), P ∈ icos → ∀ (Q : Quat ZPhi), Q ∈ icos → isGate g10p P Q = true → rejB (jac g10p P Q) = true :=
  @order10p_enumeration

/-- `order10m_enumeration` -/
example :
    countPairs (isGate g10m) icos icos = 1000 ∧
      countPairs (fun (P Q : Quat ZPhi) => andB (isGate g10m P Q) (onTarget (jac g10m P Q))) icos icos = 20 :=
  @order10m_enumeration

/-- `isGate_unitQ` -/
example :
    ∀ {K : Type u} [ORing K] {h p : K},
      2 * h = 1 →
        p * p = p + 1 →
          ∀ {g P Q : Quat ZPhi},
            g.nrm = 4 →
              P.nrm = 4 →
                Q.nrm = 4 →
                  g.y * g.y = 1 →
                    isGate g P Q = true →
                      IsGate ((unitQ h p P).ad (unitQ h p g)) ((unitQ h p Q).ad (unitQ h p g)) (unitQ h p g)
                        (adMat (unitQ h p P)) (adMat (unitQ h p Q)) :=
  @isGate_unitQ

/-- `order10p_unstable` -/
example :
    ∀ {K : Type u} [ORing K] {h p : K},
      2 * h = 1 →
        p * p = p + 1 →
          0 < p →
            ∀ {P Q : Quat ZPhi},
              P ∈ icos →
                Q ∈ icos →
                  isGate g10p P Q = true →
                    ∃ (S : Mat3 K),
                      S =
                          gateS ((unitQ h p P).ad (unitQ h p g10p)) ((unitQ h p Q).ad (unitQ h p g10p))
                            (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
                        IsGate ((unitQ h p P).ad (unitQ h p g10p)) ((unitQ h p Q).ad (unitQ h p g10p)) (unitQ h p g10p)
                            (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
                          ∀ (ρ : K), 0 ≤ ρ → 100 * ρ ≤ 129 → ¬RootsInDisk ρ (tr3 S) (e2_3 S) (det3 S) :=
  @order10p_unstable

/-- `order6_letters_not_contracting` -/
example :
    ∀ {K : Type u} [ORing K] {h p : K},
      2 * h = 1 →
        p * p = p + 1 →
          0 < p →
            ∀ {P Q : Quat ZPhi},
              P ∈ icos →
                Q ∈ icos →
                  isGate g6 P Q = true →
                    ∃ (U : Mat3 K),
                      ∃ (V : Mat3 K),
                        U =
                            gateU ((unitQ h p P).ad (unitQ h p g6)) ((unitQ h p Q).ad (unitQ h p g6))
                              (adMat (unitQ h p P)) ∧
                          V =
                              gateV ((unitQ h p P).ad (unitQ h p g6)) ((unitQ h p Q).ad (unitQ h p g6))
                                (adMat (unitQ h p Q)) ∧
                            IsGate ((unitQ h p P).ad (unitQ h p g6)) ((unitQ h p Q).ad (unitQ h p g6)) (unitQ h p g6)
                                (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
                              ∀ (r : K),
                                0 ≤ r →
                                  r < 1 →
                                    ¬RootsInDisk r (tr3 U) (e2_3 U) (det3 U) ∧ ¬RootsInDisk r (tr3 V) (e2_3 V) (det3 V) :=
  @order6_letters_not_contracting

/-- `onTarget_charpoly` -/
example :
    ∀ {K : Type u} [ORing K] {h p : K},
      2 * h = 1 →
        p * p = p + 1 →
          ∀ {g P Q : Quat ZPhi},
            onTarget (jac g P Q) = true →
              ∀ (X : K),
                det3
                      ((Mat3.smul X one).sub
                        (gateS ((unitQ h p P).ad (unitQ h p g)) ((unitQ h p Q).ad (unitQ h p g)) (adMat (unitQ h p P))
                          (adMat (unitQ h p Q)))) =
                    X * X * (X + (p - 1)) ∧
                  p * (p - 1) = 1 :=
  @onTarget_charpoly

/-! ## IntervalSchur -/

/-- `vieta_schur` -/
example :
    ∀ {K : Type u} [ORing K] {ρ T E D : K},
      0 ≤ ρ →
        RootsInDisk ρ T E D →
          (0 ≤ ρ * ρ * ρ - D ∧ 0 ≤ ρ * ρ * ρ + D) ∧
            (0 ≤ ρ * ρ * ρ + E * ρ - (T * (ρ * ρ) + D) ∧ 0 ≤ ρ * ρ * ρ + E * ρ + (T * (ρ * ρ) + D)) ∧
              0 ≤ ρ * ρ * ρ * ρ * ρ * ρ - (E * (ρ * ρ * ρ * ρ) + D * D - T * D * (ρ * ρ)) :=
  @vieta_schur

/-- `vieta_schurStable3` -/
example :
    ∀ {K : Type u} [ORing K] {T E D : K}, RootsInDisk 1 T E D → schurStable3 T E D :=
  @vieta_schurStable3

/-- `schurReject_sound` -/
example :
    ∀ {K : Type u} [ORing K] {ρ T E D : K}, 0 ≤ ρ → SchurReject ρ T E D → ¬RootsInDisk ρ T E D :=
  @schurReject_sound

/-- `schurReject3_sound` -/
example :
    ∀ {K : Type u} [ORing K] {T E D : K}, schurReject3 T E D → ¬RootsInDisk 1 T E D :=
  @schurReject3_sound

/-- `rank2_test_needs_D_zero` -/
example :
    RootsInDisk (1 : Int) 3 3 1 ∧ (1 : Int) < 3 :=
  @rank2_test_needs_D_zero

/-- `schurStable3_not_sufficient` -/
example :
    schurStable3 (5 : Int) 5 1 ∧ ∀ (X : Int), X * X * X - 5 * (X * X) + 5 * X - 1 = (X - 1) * (X * X - 4 * X + 1) :=
  @schurStable3_not_sufficient

/-- `rank2_product_bound` -/
example :
    ∀ {K : Type u} [ORing K] {r ρ T E : K}, 0 ≤ r → r < ρ → ρ * ρ ≤ E ∨ E ≤ -(ρ * ρ) → ¬RootsInDisk r T E 0 :=
  @rank2_product_bound

/-- `natdiv_spec` -/
example :
    ∀ (n m : Nat), 0 < m → ∃ (r : Nat), n = n / m * m + r ∧ r < m :=
  @natdiv_spec

/-- `floorDiv_le` -/
example :
    ∀ (x : Int) (m : Nat), 0 < m → 0 ≤ x - floorDiv x m * Int.ofNat m :=
  @floorDiv_le

/-- `Iv.mem_add` -/
example :
    ∀ {K : Type u} [ORing K] {k : Nat} {X Y : K} {I J : Iv},
      Iv.Mem k X I → Iv.Mem k Y J → Iv.Mem k (X + Y) (I.ivAdd J) :=
  @Iv.mem_add

/-- `Iv.mem_sub` -/
example :
    ∀ {K : Type u} [ORing K] {k : Nat} {X Y : K} {I J : Iv},
      Iv.Mem k X I → Iv.Mem k Y J → Iv.Mem k (X - Y) (I.ivSub J) :=
  @Iv.mem_sub

/-- `Iv.mem_mul` -/
example :
    ∀ {K : Type u} [ORing K] {k : Nat} {X Y : K} {I J : Iv},
      Iv.Mem k X I → Iv.Mem k Y J → Iv.Mem k (X * Y) (Iv.ivMul k I J) :=
  @Iv.mem_mul

/-- `Iv.ivContains_sound` -/
example :
    ∀ {I : Iv} {n : Int}, I.ivContains n = true → Iv.Mem 0 n I :=
  @Iv.ivContains_sound

/-- `Iv.ivSchurReject_sound` -/
example :
    ∀ {K : Type u} [ORing K] {k : Nat} {T E D : K} {IT IE ID : Iv},
      Iv.Mem k T IT → Iv.Mem k E IE → Iv.Mem k D ID → Iv.ivSchurReject k IT IE ID = true → ¬RootsInDisk 1 T E D :=
  @Iv.ivSchurReject_sound

/-- `Iv.ivSchurReject_example` -/
example :
    Iv.ivSchurReject 10 { lo := 3277, hi := 3379 } { lo := 2765, hi := 2867 } { lo := 1229, hi := 1331 } = true :=
  @Iv.ivSchurReject_example
