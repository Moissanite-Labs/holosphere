import HigherRankBarrington

/-! Dependency audit of every authored public declaration of the library, in source order. -/

/-! ### Ring -/

#print axioms HigherRankBarrington.CSemi
#print axioms HigherRankBarrington.CSemi.casesOn
#print axioms HigherRankBarrington.CSemi.noConfusion
#print axioms HigherRankBarrington.CSemi.recOn
#print axioms HigherRankBarrington.CSemi.mk
#print axioms HigherRankBarrington.CSemi.mk.noConfusion
#print axioms HigherRankBarrington.CSemi.toAdd
#print axioms HigherRankBarrington.CSemi.toMul
#print axioms HigherRankBarrington.CSemi.nat
#print axioms HigherRankBarrington.CSemi.add_assoc
#print axioms HigherRankBarrington.CSemi.add_comm
#print axioms HigherRankBarrington.CSemi.mul_assoc
#print axioms HigherRankBarrington.CSemi.mul_comm
#print axioms HigherRankBarrington.CSemi.mul_add
#print axioms HigherRankBarrington.CSemi.zero_add
#print axioms HigherRankBarrington.CSemi.zero_mul
#print axioms HigherRankBarrington.CSemi.one_mul
#print axioms HigherRankBarrington.CSemi.nat_succ
#print axioms HigherRankBarrington.CRing
#print axioms HigherRankBarrington.CRing.casesOn
#print axioms HigherRankBarrington.CRing.noConfusion
#print axioms HigherRankBarrington.CRing.recOn
#print axioms HigherRankBarrington.CRing.mk
#print axioms HigherRankBarrington.CRing.mk.noConfusion
#print axioms HigherRankBarrington.CRing.toCSemi
#print axioms HigherRankBarrington.CRing.toNeg
#print axioms HigherRankBarrington.CRing.toSub
#print axioms HigherRankBarrington.CRing.add_neg
#print axioms HigherRankBarrington.CRing.sub_eq
#print axioms HigherRankBarrington.instOfNatCSemi
#print axioms HigherRankBarrington.npow
#print axioms HigherRankBarrington.instPowCSemi
#print axioms HigherRankBarrington.add_zero'
#print axioms HigherRankBarrington.mul_zero'
#print axioms HigherRankBarrington.mul_one'
#print axioms HigherRankBarrington.add_mul'
#print axioms HigherRankBarrington.add_left_comm'
#print axioms HigherRankBarrington.mul_left_comm'
#print axioms HigherRankBarrington.add_add_comm'
#print axioms HigherRankBarrington.mul_mul_comm'
#print axioms HigherRankBarrington.nat_add
#print axioms HigherRankBarrington.nat_mul
#print axioms HigherRankBarrington.lk
#print axioms HigherRankBarrington.evM
#print axioms HigherRankBarrington.evP
#print axioms HigherRankBarrington.mergeAux
#print axioms HigherRankBarrington.merge
#print axioms HigherRankBarrington.cmpM
#print axioms HigherRankBarrington.addAux
#print axioms HigherRankBarrington.addP
#print axioms HigherRankBarrington.scaleP
#print axioms HigherRankBarrington.mulS
#print axioms HigherRankBarrington.altP
#print axioms HigherRankBarrington.mulGo
#print axioms HigherRankBarrington.mulP
#print axioms HigherRankBarrington.eqM
#print axioms HigherRankBarrington.eqP
#print axioms HigherRankBarrington.beq_sound
#print axioms HigherRankBarrington.cmpM_eq
#print axioms HigherRankBarrington.eqM_sound
#print axioms HigherRankBarrington.eqP_sound
#print axioms HigherRankBarrington.evM_mergeAux
#print axioms HigherRankBarrington.evM_merge
#print axioms HigherRankBarrington.evP_addAux
#print axioms HigherRankBarrington.evP_addP
#print axioms HigherRankBarrington.evP_scaleP
#print axioms HigherRankBarrington.evP_mulS
#print axioms HigherRankBarrington.evP_altP
#print axioms HigherRankBarrington.evP_mulGo
#print axioms HigherRankBarrington.evP_mulP
#print axioms HigherRankBarrington.powP
#print axioms HigherRankBarrington.evP_one
#print axioms HigherRankBarrington.evP_powP
#print axioms HigherRankBarrington.consP
#print axioms HigherRankBarrington.cancAux
#print axioms HigherRankBarrington.canc
#print axioms HigherRankBarrington.evP_consP
#print axioms HigherRankBarrington.sub_balance
#print axioms HigherRankBarrington.evP_cancAux
#print axioms HigherRankBarrington.evP_canc
#print axioms HigherRankBarrington.Ex
#print axioms HigherRankBarrington.Ex.below
#print axioms HigherRankBarrington.Ex.brecOn
#print axioms HigherRankBarrington.Ex.casesOn
#print axioms HigherRankBarrington.Ex.ctorElim
#print axioms HigherRankBarrington.Ex.noConfusion
#print axioms HigherRankBarrington.Ex.recOn
#print axioms HigherRankBarrington.Ex.num
#print axioms HigherRankBarrington.Ex.num.elim
#print axioms HigherRankBarrington.Ex.num.noConfusion
#print axioms HigherRankBarrington.Ex.var
#print axioms HigherRankBarrington.Ex.var.elim
#print axioms HigherRankBarrington.Ex.var.noConfusion
#print axioms HigherRankBarrington.Ex.add
#print axioms HigherRankBarrington.Ex.add.elim
#print axioms HigherRankBarrington.Ex.add.noConfusion
#print axioms HigherRankBarrington.Ex.mul
#print axioms HigherRankBarrington.Ex.mul.elim
#print axioms HigherRankBarrington.Ex.mul.noConfusion
#print axioms HigherRankBarrington.Ex.neg
#print axioms HigherRankBarrington.Ex.neg.elim
#print axioms HigherRankBarrington.Ex.neg.noConfusion
#print axioms HigherRankBarrington.Ex.sub
#print axioms HigherRankBarrington.Ex.sub.elim
#print axioms HigherRankBarrington.Ex.sub.noConfusion
#print axioms HigherRankBarrington.Ex.pow
#print axioms HigherRankBarrington.Ex.pow.elim
#print axioms HigherRankBarrington.Ex.pow.noConfusion
#print axioms HigherRankBarrington.instAddEx
#print axioms HigherRankBarrington.instMulEx
#print axioms HigherRankBarrington.instSubEx
#print axioms HigherRankBarrington.instNegEx
#print axioms HigherRankBarrington.instOfNatEx
#print axioms HigherRankBarrington.numP
#print axioms HigherRankBarrington.Ex.nf
#print axioms HigherRankBarrington.Ex.nf.go
#print axioms HigherRankBarrington.chk
#print axioms HigherRankBarrington.Ex.ev
#print axioms HigherRankBarrington.add_right_cancel'
#print axioms HigherRankBarrington.Rp
#print axioms HigherRankBarrington.Rp.canc
#print axioms HigherRankBarrington.Rp.add
#print axioms HigherRankBarrington.neg_mul'
#print axioms HigherRankBarrington.Rp.neg
#print axioms HigherRankBarrington.Rp.mul
#print axioms HigherRankBarrington.Rp.one
#print axioms HigherRankBarrington.Rp.powGo
#print axioms HigherRankBarrington.nf_sound
#print axioms HigherRankBarrington.chk_sound
#print axioms HigherRankBarrington.Lk
#print axioms HigherRankBarrington.Lk.casesOn
#print axioms HigherRankBarrington.Lk.recOn
#print axioms HigherRankBarrington.Lk.mk
#print axioms HigherRankBarrington.Lk.eq
#print axioms HigherRankBarrington.lk0
#print axioms HigherRankBarrington.lk1
#print axioms HigherRankBarrington.lk2
#print axioms HigherRankBarrington.lk3
#print axioms HigherRankBarrington.lk4
#print axioms HigherRankBarrington.lk5
#print axioms HigherRankBarrington.lk6
#print axioms HigherRankBarrington.lk7
#print axioms HigherRankBarrington.lk8
#print axioms HigherRankBarrington.lk9
#print axioms HigherRankBarrington.lk10
#print axioms HigherRankBarrington.lk11
#print axioms HigherRankBarrington.lk12
#print axioms HigherRankBarrington.lk13
#print axioms HigherRankBarrington.lk14
#print axioms HigherRankBarrington.lk15
#print axioms HigherRankBarrington.lk16
#print axioms HigherRankBarrington.lk17
#print axioms HigherRankBarrington.lk18
#print axioms HigherRankBarrington.lk19
#print axioms HigherRankBarrington.Rf
#print axioms HigherRankBarrington.Rf.casesOn
#print axioms HigherRankBarrington.Rf.recOn
#print axioms HigherRankBarrington.Rf.mk
#print axioms HigherRankBarrington.Rf.eq
#print axioms HigherRankBarrington.rfAdd
#print axioms HigherRankBarrington.rfMul
#print axioms HigherRankBarrington.rfSub
#print axioms HigherRankBarrington.rfNeg
#print axioms HigherRankBarrington.rfPow
#print axioms HigherRankBarrington.rfNum
#print axioms HigherRankBarrington.rfNat
#print axioms HigherRankBarrington.rfVar
#print axioms HigherRankBarrington.ring_eq
#print axioms HigherRankBarrington.lc1
#print axioms HigherRankBarrington.stepc
#print axioms HigherRankBarrington.lc2
#print axioms HigherRankBarrington.lc3
#print axioms HigherRankBarrington.lc4
#print axioms HigherRankBarrington.lcx1
#print axioms HigherRankBarrington.lcx2
#print axioms HigherRankBarrington.lcx3
#print axioms HigherRankBarrington.lcx4
#print axioms HigherRankBarrington.X
#print axioms HigherRankBarrington.instPowEx
#print axioms HigherRankBarrington.monEx
#print axioms HigherRankBarrington.termEx
#print axioms HigherRankBarrington.alt
#print axioms HigherRankBarrington.pkGo
#print axioms HigherRankBarrington.pk
#print axioms HigherRankBarrington.RelsHold
#print axioms HigherRankBarrington.relL
#print axioms HigherRankBarrington.relR
#print axioms HigherRankBarrington.rel_eq
#print axioms HigherRankBarrington.cert

/-! ### Ordered -/

#print axioms HigherRankBarrington.ORing
#print axioms HigherRankBarrington.ORing.casesOn
#print axioms HigherRankBarrington.ORing.noConfusion
#print axioms HigherRankBarrington.ORing.recOn
#print axioms HigherRankBarrington.ORing.mk
#print axioms HigherRankBarrington.ORing.mk.noConfusion
#print axioms HigherRankBarrington.ORing.toCRing
#print axioms HigherRankBarrington.ORing.toLE
#print axioms HigherRankBarrington.ORing.toLT
#print axioms HigherRankBarrington.ORing.lt_irrefl
#print axioms HigherRankBarrington.ORing.lt_trans
#print axioms HigherRankBarrington.ORing.lt_tri
#print axioms HigherRankBarrington.ORing.le_iff
#print axioms HigherRankBarrington.ORing.add_lt_add_left
#print axioms HigherRankBarrington.ORing.mul_pos
#print axioms HigherRankBarrington.ORing.zero_lt_one
#print axioms HigherRankBarrington.OField
#print axioms HigherRankBarrington.OField.casesOn
#print axioms HigherRankBarrington.OField.noConfusion
#print axioms HigherRankBarrington.OField.recOn
#print axioms HigherRankBarrington.OField.mk
#print axioms HigherRankBarrington.OField.mk.noConfusion
#print axioms HigherRankBarrington.OField.toInv
#print axioms HigherRankBarrington.OField.toORing
#print axioms HigherRankBarrington.OField.mul_inv
#print axioms HigherRankBarrington.le_refl
#print axioms HigherRankBarrington.le_of_eq
#print axioms HigherRankBarrington.le_of_lt
#print axioms HigherRankBarrington.lt_of_le_of_lt
#print axioms HigherRankBarrington.lt_of_lt_of_le
#print axioms HigherRankBarrington.le_trans
#print axioms HigherRankBarrington.not_le_of_lt
#print axioms HigherRankBarrington.ne_of_lt
#print axioms HigherRankBarrington.ne_of_gt
#print axioms HigherRankBarrington.lt_or_le
#print axioms HigherRankBarrington.le_antisymm
#print axioms HigherRankBarrington.lt_shift
#print axioms HigherRankBarrington.le_shift
#print axioms HigherRankBarrington.le_shift1
#print axioms HigherRankBarrington.lt_shift1
#print axioms HigherRankBarrington.sub_nonneg
#print axioms HigherRankBarrington.sub_pos
#print axioms HigherRankBarrington.le_of_sub
#print axioms HigherRankBarrington.lt_of_sub
#print axioms HigherRankBarrington.add_nonneg
#print axioms HigherRankBarrington.add_pos
#print axioms HigherRankBarrington.add_pos'
#print axioms HigherRankBarrington.add_le_add
#print axioms HigherRankBarrington.mul_nonneg
#print axioms HigherRankBarrington.mul_ne_zero
#print axioms HigherRankBarrington.eq_zero_of_mul
#print axioms HigherRankBarrington.mul_cancel
#print axioms HigherRankBarrington.sq_nonneg
#print axioms HigherRankBarrington.nonneg_of_mul
#print axioms HigherRankBarrington.pos_of_mul
#print axioms HigherRankBarrington.le_of_mul_le
#print axioms HigherRankBarrington.lt_of_mul_lt
#print axioms HigherRankBarrington.mul_le_mul_left
#print axioms HigherRankBarrington.zero_le_one
#print axioms HigherRankBarrington.nat_nonneg
#print axioms HigherRankBarrington.nat_pos
#print axioms HigherRankBarrington.lit_pos
#print axioms HigherRankBarrington.lit_ne
#print axioms HigherRankBarrington.pow_ne
#print axioms HigherRankBarrington.two_pos
#print axioms HigherRankBarrington.lt_of_sq_lt
#print axioms HigherRankBarrington.eq_of_sq_eq
#print axioms HigherRankBarrington.eq_zero_of_sq
#print axioms HigherRankBarrington.le_lcx1
#print axioms HigherRankBarrington.lt_lcx1
#print axioms HigherRankBarrington.le_lcx2
#print axioms HigherRankBarrington.lt_lcx2
#print axioms HigherRankBarrington.nat_le
#print axioms HigherRankBarrington.nat_lt

/-! ### Scalars -/

#print axioms HigherRankBarrington.instORingInt
#print axioms HigherRankBarrington.mkQ
#print axioms HigherRankBarrington.Rep
#print axioms HigherRankBarrington.mkQ_rep
#print axioms HigherRankBarrington.den_pos
#print axioms HigherRankBarrington.rat_den_dvd
#print axioms HigherRankBarrington.rat_eq_of_cross
#print axioms HigherRankBarrington.int_cancel
#print axioms HigherRankBarrington.Rep.pos
#print axioms HigherRankBarrington.Rep.uniq
#print axioms HigherRankBarrington.Rep.self
#print axioms HigherRankBarrington.rat_lt_iff
#print axioms HigherRankBarrington.Rep.lt_iff
#print axioms HigherRankBarrington.ratAdd
#print axioms HigherRankBarrington.ratMul
#print axioms HigherRankBarrington.ratInv
#print axioms HigherRankBarrington.Rep.add
#print axioms HigherRankBarrington.Rep.mul
#print axioms HigherRankBarrington.Rep.neg
#print axioms HigherRankBarrington.ratNat
#print axioms HigherRankBarrington.ratNat_rep
#print axioms HigherRankBarrington.ratInv_mul
#print axioms HigherRankBarrington.rat_lt_tri
#print axioms HigherRankBarrington.rat_irrefl
#print axioms HigherRankBarrington.rat_le_iff
#print axioms HigherRankBarrington.rat_lt_trans
#print axioms HigherRankBarrington.instOFieldRat

/-! ### IntPoly -/

#print axioms HigherRankBarrington.ic
#print axioms HigherRankBarrington.ic_subNatNat
#print axioms HigherRankBarrington.ic_neg
#print axioms HigherRankBarrington.ic_add
#print axioms HigherRankBarrington.ic_mul
#print axioms HigherRankBarrington.peval
#print axioms HigherRankBarrington.icEx
#print axioms HigherRankBarrington.pevEx
#print axioms HigherRankBarrington.rfIc
#print axioms HigherRankBarrington.pevEx_ev
#print axioms HigherRankBarrington.rfPeval
#print axioms HigherRankBarrington.padd
#print axioms HigherRankBarrington.psmul
#print axioms HigherRankBarrington.pmul
#print axioms HigherRankBarrington.peval_padd
#print axioms HigherRankBarrington.peval_psmul
#print axioms HigherRankBarrington.peval_pmul
#print axioms HigherRankBarrington.hev
#print axioms HigherRankBarrington.mulLin
#print axioms HigherRankBarrington.dpow
#print axioms HigherRankBarrington.bform
#print axioms HigherRankBarrington.length_psmul
#print axioms HigherRankBarrington.length_padd
#print axioms HigherRankBarrington.length_snoc
#print axioms HigherRankBarrington.length_mulLin
#print axioms HigherRankBarrington.length_dpow
#print axioms HigherRankBarrington.length_bform
#print axioms HigherRankBarrington.hev_psmul
#print axioms HigherRankBarrington.hev_padd
#print axioms HigherRankBarrington.hev_snoc
#print axioms HigherRankBarrington.hev_mulLin
#print axioms HigherRankBarrington.hev_dpow
#print axioms HigherRankBarrington.hev_bform
#print axioms HigherRankBarrington.allPos
#print axioms HigherRankBarrington.posOn
#print axioms HigherRankBarrington.npow_nonneg
#print axioms HigherRankBarrington.npow_pos
#print axioms HigherRankBarrington.allPos_cons
#print axioms HigherRankBarrington.hev_nonneg
#print axioms HigherRankBarrington.hev_pos
#print axioms HigherRankBarrington.ic_pos
#print axioms HigherRankBarrington.ic_lt
#print axioms HigherRankBarrington.posOn_sound
#print axioms HigherRankBarrington.posChain
#print axioms HigherRankBarrington.lastOf
#print axioms HigherRankBarrington.posChain_sound
#print axioms HigherRankBarrington.peval_neg_of
#print axioms HigherRankBarrington.pdd
#print axioms HigherRankBarrington.peval_sub
#print axioms HigherRankBarrington.loMul
#print axioms HigherRankBarrington.hiMul
#print axioms HigherRankBarrington.pevalBox
#print axioms HigherRankBarrington.pddBox
#print axioms HigherRankBarrington.ic_le
#print axioms HigherRankBarrington.loMul_le
#print axioms HigherRankBarrington.hiMul_ge
#print axioms HigherRankBarrington.pevalBox_sound
#print axioms HigherRankBarrington.pddBox_sound
#print axioms HigherRankBarrington.incOn
#print axioms HigherRankBarrington.incOn_sound
#print axioms HigherRankBarrington.pflip
#print axioms HigherRankBarrington.peval_pflip

/-! ### Mat3 -/

#print axioms HigherRankBarrington.Ops
#print axioms HigherRankBarrington.Ops.casesOn
#print axioms HigherRankBarrington.Ops.noConfusion
#print axioms HigherRankBarrington.Ops.recOn
#print axioms HigherRankBarrington.Ops.mk
#print axioms HigherRankBarrington.Ops.mk.noConfusion
#print axioms HigherRankBarrington.Ops.toAdd
#print axioms HigherRankBarrington.Ops.toMul
#print axioms HigherRankBarrington.Ops.toNeg
#print axioms HigherRankBarrington.Ops.toSub
#print axioms HigherRankBarrington.Ops.num
#print axioms HigherRankBarrington.opsOfCRing
#print axioms HigherRankBarrington.opsEx
#print axioms HigherRankBarrington.M3
#print axioms HigherRankBarrington.M3.casesOn
#print axioms HigherRankBarrington.M3.noConfusion
#print axioms HigherRankBarrington.M3.recOn
#print axioms HigherRankBarrington.M3.mk
#print axioms HigherRankBarrington.M3.mk.noConfusion
#print axioms HigherRankBarrington.M3.a11
#print axioms HigherRankBarrington.M3.a12
#print axioms HigherRankBarrington.M3.a13
#print axioms HigherRankBarrington.M3.a21
#print axioms HigherRankBarrington.M3.a22
#print axioms HigherRankBarrington.M3.a23
#print axioms HigherRankBarrington.M3.a31
#print axioms HigherRankBarrington.M3.a32
#print axioms HigherRankBarrington.M3.a33
#print axioms HigherRankBarrington.M3.mul
#print axioms HigherRankBarrington.M3.add
#print axioms HigherRankBarrington.M3.sub
#print axioms HigherRankBarrington.M3.tr
#print axioms HigherRankBarrington.M3.trace
#print axioms HigherRankBarrington.M3.second
#print axioms HigherRankBarrington.M3.det
#print axioms HigherRankBarrington.M3.normSq
#print axioms HigherRankBarrington.M3.cols
#print axioms HigherRankBarrington.cross
#print axioms HigherRankBarrington.rotXY
#print axioms HigherRankBarrington.rotZ
#print axioms HigherRankBarrington.M3.c1
#print axioms HigherRankBarrington.M3.c2
#print axioms HigherRankBarrington.M3.c3
#print axioms HigherRankBarrington.M3.ev
#print axioms HigherRankBarrington.M3.ev_mul
#print axioms HigherRankBarrington.M3.ev_add
#print axioms HigherRankBarrington.M3.ev_sub
#print axioms HigherRankBarrington.M3.ev_tr

/-! ### Nilpotent3 -/

#print axioms HigherRankBarrington.M3.ext'
#print axioms HigherRankBarrington.M3.zero
#print axioms HigherRankBarrington.M3.smul
#print axioms HigherRankBarrington.M3.det_mul
#print axioms HigherRankBarrington.M3.cayley_hamilton
#print axioms HigherRankBarrington.M3.trace_cube
#print axioms HigherRankBarrington.eq_zero_or
#print axioms HigherRankBarrington.mul_eq_zero
#print axioms HigherRankBarrington.M3.cube_zero_iff

/-! ### Complex -/

#print axioms HigherRankBarrington.Cx
#print axioms HigherRankBarrington.Cx.casesOn
#print axioms HigherRankBarrington.Cx.noConfusion
#print axioms HigherRankBarrington.Cx.recOn
#print axioms HigherRankBarrington.Cx.mk
#print axioms HigherRankBarrington.Cx.mk.noConfusion
#print axioms HigherRankBarrington.Cx.re
#print axioms HigherRankBarrington.Cx.im
#print axioms HigherRankBarrington.Cx.ext'
#print axioms HigherRankBarrington.instCRingCx
#print axioms HigherRankBarrington.Cx.normSq
#print axioms HigherRankBarrington.Cx.conj
#print axioms HigherRankBarrington.Cx.ofK
#print axioms HigherRankBarrington.Cx.normSq_mul
#print axioms HigherRankBarrington.Cx.normSq_neg
#print axioms HigherRankBarrington.Cx.ic_eq
#print axioms HigherRankBarrington.mulRoot
#print axioms HigherRankBarrington.fromRoots
#print axioms HigherRankBarrington.padZeros
#print axioms HigherRankBarrington.mulRoot_zero
#print axioms HigherRankBarrington.mulRoot_pad
#print axioms HigherRankBarrington.prodNeg
#print axioms HigherRankBarrington.head_fromRoots
#print axioms HigherRankBarrington.Cx.normSq_nonneg
#print axioms HigherRankBarrington.Cx.eq_zero_or
#print axioms HigherRankBarrington.split_zero_roots
#print axioms HigherRankBarrington.prodNeg_small
#print axioms HigherRankBarrington.int_sq_ge_one
#print axioms HigherRankBarrington.mem_map_ic
#print axioms HigherRankBarrington.mem_padC
#print axioms HigherRankBarrington.kronecker_obstruction

/-! ### Extension -/

#print axioms HigherRankBarrington.QE
#print axioms HigherRankBarrington.QE.casesOn
#print axioms HigherRankBarrington.QE.noConfusion
#print axioms HigherRankBarrington.QE.recOn
#print axioms HigherRankBarrington.QE.mk
#print axioms HigherRankBarrington.QE.mk.noConfusion
#print axioms HigherRankBarrington.QE.c0
#print axioms HigherRankBarrington.QE.c1
#print axioms HigherRankBarrington.QE.c2
#print axioms HigherRankBarrington.QE.c3
#print axioms HigherRankBarrington.QE.ext'
#print axioms HigherRankBarrington.QE.mul
#print axioms HigherRankBarrington.QE.instCRingQE
#print axioms HigherRankBarrington.QE.beq
#print axioms HigherRankBarrington.QE.beq_iff
#print axioms HigherRankBarrington.QE.instDecEqQE
#print axioms HigherRankBarrington.rowComb
#print axioms HigherRankBarrington.mmulL
#print axioms HigherRankBarrington.maddL
#print axioms HigherRankBarrington.msubL
#print axioms HigherRankBarrington.msmulL
#print axioms HigherRankBarrington.kronL
#print axioms HigherRankBarrington.diagL
#print axioms HigherRankBarrington.transL
#print axioms HigherRankBarrington.traceL
#print axioms HigherRankBarrington.subL
#print axioms HigherRankBarrington.detL
#print axioms HigherRankBarrington.HasRank

/-! ### Depth -/

#print axioms HigherRankBarrington.gateL
#print axioms HigherRankBarrington.Q8
#print axioms HigherRankBarrington.htA
#print axioms HigherRankBarrington.htB
#print axioms HigherRankBarrington.htP
#print axioms HigherRankBarrington.htQ
#print axioms HigherRankBarrington.htS
#print axioms HigherRankBarrington.half_turn_closed
#print axioms HigherRankBarrington.half_turn_index_four
#print axioms HigherRankBarrington.Q12
#print axioms HigherRankBarrington.swA
#print axioms HigherRankBarrington.swA'
#print axioms HigherRankBarrington.swW
#print axioms HigherRankBarrington.rational_swap_closed
#print axioms HigherRankBarrington.rational_swap_linked
#print axioms HigherRankBarrington.swCore
#print axioms HigherRankBarrington.rational_swap_core
#print axioms HigherRankBarrington.rational_swap_rank
#print axioms HigherRankBarrington.rtA
#print axioms HigherRankBarrington.rtA'
#print axioms HigherRankBarrington.rtW
#print axioms HigherRankBarrington.rtB
#print axioms HigherRankBarrington.rtB'
#print axioms HigherRankBarrington.rtP
#print axioms HigherRankBarrington.rtP'
#print axioms HigherRankBarrington.rtQ
#print axioms HigherRankBarrington.rtQ'
#print axioms HigherRankBarrington.rank_two_gate_closed
#print axioms HigherRankBarrington.rank_two_gate_linked
#print axioms HigherRankBarrington.rtS
#print axioms HigherRankBarrington.rank_two_gate_operator
#print axioms HigherRankBarrington.rank_two_first_power
#print axioms HigherRankBarrington.rank_two_square

/-! ### Su2Gate -/

#print axioms HigherRankBarrington.dAx
#print axioms HigherRankBarrington.rotA
#print axioms HigherRankBarrington.rotB
#print axioms HigherRankBarrington.axY
#print axioms HigherRankBarrington.axZ
#print axioms HigherRankBarrington.frameG
#print axioms HigherRankBarrington.frameA
#print axioms HigherRankBarrington.gateU
#print axioms HigherRankBarrington.gateV
#print axioms HigherRankBarrington.gateS
#print axioms HigherRankBarrington.qmul
#print axioms HigherRankBarrington.commQ
#print axioms HigherRankBarrington.closedU
#print axioms HigherRankBarrington.closedV
#print axioms HigherRankBarrington.Su2Gate
#print axioms HigherRankBarrington.Su2Gate.casesOn
#print axioms HigherRankBarrington.Su2Gate.recOn
#print axioms HigherRankBarrington.Su2Gate.mk
#print axioms HigherRankBarrington.Su2Gate.circle
#print axioms HigherRankBarrington.Su2Gate.axes
#print axioms HigherRankBarrington.Su2Gate.closure
#print axioms HigherRankBarrington.Su2Gate.inv
#print axioms HigherRankBarrington.prod4
#print axioms HigherRankBarrington.gateU_ev
#print axioms HigherRankBarrington.gateV_ev
#print axioms HigherRankBarrington.commutator_axis
#print axioms HigherRankBarrington.axis_unit

/-! ### Su2RawU -/

#print axioms HigherRankBarrington.gateU_a11
#print axioms HigherRankBarrington.gateU_a12
#print axioms HigherRankBarrington.gateU_a13
#print axioms HigherRankBarrington.gateU_a21
#print axioms HigherRankBarrington.gateU_a22
#print axioms HigherRankBarrington.gateU_a23
#print axioms HigherRankBarrington.gateU_a31
#print axioms HigherRankBarrington.gateU_a32
#print axioms HigherRankBarrington.gateU_a33
#print axioms HigherRankBarrington.gateU_closed

/-! ### Su2RawV -/

#print axioms HigherRankBarrington.gateV_a11
#print axioms HigherRankBarrington.gateV_a12
#print axioms HigherRankBarrington.gateV_a13
#print axioms HigherRankBarrington.gateV_a21
#print axioms HigherRankBarrington.gateV_a22
#print axioms HigherRankBarrington.gateV_a23
#print axioms HigherRankBarrington.gateV_a31
#print axioms HigherRankBarrington.gateV_a32
#print axioms HigherRankBarrington.gateV_a33
#print axioms HigherRankBarrington.gateV_closed

/-! ### Su2Det -/

#print axioms HigherRankBarrington.det3
#print axioms HigherRankBarrington.det_gauge_split
#print axioms HigherRankBarrington.det_same
#print axioms HigherRankBarrington.det_cosine
#print axioms HigherRankBarrington.det_sine
#print axioms HigherRankBarrington.su2_det_law

/-! ### Su2Trace -/

#print axioms HigherRankBarrington.trace_gauge_split
#print axioms HigherRankBarrington.trace_C
#print axioms HigherRankBarrington.trace_S
#print axioms HigherRankBarrington.trace_K
#print axioms HigherRankBarrington.trace_L
#print axioms HigherRankBarrington.trace_0
#print axioms HigherRankBarrington.su2_trace_law

/-! ### Su2Second -/

#print axioms HigherRankBarrington.minC
#print axioms HigherRankBarrington.minS
#print axioms HigherRankBarrington.min2
#print axioms HigherRankBarrington.second_gauge_split
#print axioms HigherRankBarrington.second_C
#print axioms HigherRankBarrington.second_S
#print axioms HigherRankBarrington.second_K
#print axioms HigherRankBarrington.second_L
#print axioms HigherRankBarrington.second_sine
#print axioms HigherRankBarrington.second_same
#print axioms HigherRankBarrington.second_cosine
#print axioms HigherRankBarrington.su2_second_law

/-! ### Su2Nil -/

#print axioms HigherRankBarrington.n9
#print axioms HigherRankBarrington.brA
#print axioms HigherRankBarrington.brB
#print axioms HigherRankBarrington.windowP
#print axioms HigherRankBarrington.traceF
#print axioms HigherRankBarrington.secondF
#print axioms HigherRankBarrington.gaugeB
#print axioms HigherRankBarrington.su2_trace_form
#print axioms HigherRankBarrington.su2_second_form
#print axioms HigherRankBarrington.one_ne_zero
#print axioms HigherRankBarrington.gate_nonzero
#print axioms HigherRankBarrington.unit_parallel
#print axioms HigherRankBarrington.closure_d
#print axioms HigherRankBarrington.su2_nilpotent_iff
#print axioms HigherRankBarrington.su2_nilpotent_exists
#print axioms HigherRankBarrington.branch_forces_n9
#print axioms HigherRankBarrington.c0_forms
#print axioms HigherRankBarrington.su2_nilpotent_c0

/-! ### N9 -/

#print axioms HigherRankBarrington.gate_window
#print axioms HigherRankBarrington.InBracket
#print axioms HigherRankBarrington.outside_nonzero
#print axioms HigherRankBarrington.n9_roots_bracketed
#print axioms HigherRankBarrington.unique_of_inc
#print axioms HigherRankBarrington.neg_bracket
#print axioms HigherRankBarrington.n9_root_unique
#print axioms HigherRankBarrington.pos_on_bracket
#print axioms HigherRankBarrington.neg_of_mul
#print axioms HigherRankBarrington.branch_signs
#print axioms HigherRankBarrington.n9_sign_changes
#print axioms HigherRankBarrington.su2_nilpotent_locus

/-! ### Elimination -/

#print axioms HigherRankBarrington.curve12
#print axioms HigherRankBarrington.curve13
#print axioms HigherRankBarrington.quintic
#print axioms HigherRankBarrington.quartic
#print axioms HigherRankBarrington.gapNum
#print axioms HigherRankBarrington.gapDen
#print axioms HigherRankBarrington.bezoutA
#print axioms HigherRankBarrington.bezoutB
#print axioms HigherRankBarrington.InWindow
#print axioms HigherRankBarrington.curve13_nonzero
#print axioms HigherRankBarrington.curve12_bracket
#print axioms HigherRankBarrington.gap_signs
#print axioms HigherRankBarrington.curve12_sign_change
#print axioms HigherRankBarrington.swap_curve_closure
#print axioms HigherRankBarrington.swap_curve_gap
#print axioms HigherRankBarrington.swap_curve_third
#print axioms HigherRankBarrington.swapClosure
#print axioms HigherRankBarrington.quintic_closure
#print axioms HigherRankBarrington.quintic_bezout
#print axioms HigherRankBarrington.swap_curve_excluded
#print axioms HigherRankBarrington.quintic_coprime

/-! ### NRing -/

#print axioms HigherRankBarrington.NRing
#print axioms HigherRankBarrington.NRing.casesOn
#print axioms HigherRankBarrington.NRing.noConfusion
#print axioms HigherRankBarrington.NRing.recOn
#print axioms HigherRankBarrington.NRing.mk
#print axioms HigherRankBarrington.NRing.mk.noConfusion
#print axioms HigherRankBarrington.NRing.toAdd
#print axioms HigherRankBarrington.NRing.toMul
#print axioms HigherRankBarrington.NRing.toNeg
#print axioms HigherRankBarrington.NRing.toSub
#print axioms HigherRankBarrington.NRing.zero
#print axioms HigherRankBarrington.NRing.one
#print axioms HigherRankBarrington.NRing.add_assoc
#print axioms HigherRankBarrington.NRing.add_comm
#print axioms HigherRankBarrington.NRing.zero_add
#print axioms HigherRankBarrington.NRing.add_neg
#print axioms HigherRankBarrington.NRing.sub_eq
#print axioms HigherRankBarrington.NRing.mul_assoc
#print axioms HigherRankBarrington.NRing.one_mul
#print axioms HigherRankBarrington.NRing.mul_one
#print axioms HigherRankBarrington.NRing.mul_add
#print axioms HigherRankBarrington.NRing.add_mul
#print axioms HigherRankBarrington.NRing.add_zero
#print axioms HigherRankBarrington.NRing.add_right_cancel
#print axioms HigherRankBarrington.NRing.neg_add
#print axioms HigherRankBarrington.NRing.zero_mul
#print axioms HigherRankBarrington.NRing.mul_zero
#print axioms HigherRankBarrington.NRing.neg_mul
#print axioms HigherRankBarrington.NRing.mul_neg
#print axioms HigherRankBarrington.NRing.neg_neg
#print axioms HigherRankBarrington.NRing.add_add_comm
#print axioms HigherRankBarrington.NRing.neg_add_rev
#print axioms HigherRankBarrington.NRing.mul_sub
#print axioms HigherRankBarrington.NRing.sub_mul
#print axioms HigherRankBarrington.NRing.conj
#print axioms HigherRankBarrington.NRing.gateOp
#print axioms HigherRankBarrington.NRing.gate_factorisation
#print axioms HigherRankBarrington.NRing.transport_first
#print axioms HigherRankBarrington.NRing.transport_second

/-! ### Norm -/

#print axioms HigherRankBarrington.short_arc_bound
#print axioms HigherRankBarrington.wide_arc_bound
#print axioms HigherRankBarrington.closure_margin
#print axioms HigherRankBarrington.endpoint_value
#print axioms HigherRankBarrington.hMat
#print axioms HigherRankBarrington.hMat_normSq
#print axioms HigherRankBarrington.tiltM
#print axioms HigherRankBarrington.displacement_law

/-! ### PointwiseSU3 -/

#print axioms HigherRankBarrington.M3.one
#print axioms HigherRankBarrington.M3.neg
#print axioms HigherRankBarrington.M3.mul_assoc'
#print axioms HigherRankBarrington.M3.mul_add'
#print axioms HigherRankBarrington.M3.add_mul''
#print axioms HigherRankBarrington.M3.one_mul'
#print axioms HigherRankBarrington.M3.mul_one''
#print axioms HigherRankBarrington.instNRingM3
#print axioms HigherRankBarrington.row_isometry
#print axioms HigherRankBarrington.M3.normSq_mul_right
#print axioms HigherRankBarrington.M3.normSq_tr
#print axioms HigherRankBarrington.M3.tr_mul
#print axioms HigherRankBarrington.M3.normSq_conj
#print axioms HigherRankBarrington.M3.normSq_sub_comm
#print axioms HigherRankBarrington.displace_A
#print axioms HigherRankBarrington.rotA_orth
#print axioms HigherRankBarrington.displace_B
#print axioms HigherRankBarrington.rotB_orth
#print axioms HigherRankBarrington.adjointU
#print axioms HigherRankBarrington.adjointV
#print axioms HigherRankBarrington.transported
#print axioms HigherRankBarrington.transported_norms
#print axioms HigherRankBarrington.su3_pointwise_failure

/-! ### MinorTables -/

#print axioms HigherRankBarrington.sel3
#print axioms HigherRankBarrington.offPair
#print axioms HigherRankBarrington.outPair
#print axioms HigherRankBarrington.delta
#print axioms HigherRankBarrington.blockEntry
#print axioms HigherRankBarrington.det2
#print axioms HigherRankBarrington.det3'
#print axioms HigherRankBarrington.det4
#print axioms HigherRankBarrington.det5
#print axioms HigherRankBarrington.M3.at
#print axioms HigherRankBarrington.swapD
#print axioms HigherRankBarrington.swapD'
#print axioms HigherRankBarrington.swapM
#print axioms HigherRankBarrington.cycD
#print axioms HigherRankBarrington.cycM
#print axioms HigherRankBarrington.cycTrace
#print axioms HigherRankBarrington.minorTab1
#print axioms HigherRankBarrington.minorTab2
#print axioms HigherRankBarrington.minorTab3
#print axioms HigherRankBarrington.minorTab4
#print axioms HigherRankBarrington.minorTab5
#print axioms HigherRankBarrington.tabl
#print axioms HigherRankBarrington.tabCheck
#print axioms HigherRankBarrington.all_mem
#print axioms HigherRankBarrington.det5_congr
#print axioms HigherRankBarrington.det5_table
#print axioms HigherRankBarrington.swapD_square
#print axioms HigherRankBarrington.sel3_scale
#print axioms HigherRankBarrington.blockEntry_scale
#print axioms HigherRankBarrington.det2_scale
#print axioms HigherRankBarrington.det3_scale
#print axioms HigherRankBarrington.det4_scale
#print axioms HigherRankBarrington.det5_scale
#print axioms HigherRankBarrington.cycD_square

/-! ### MinorSwapOne -/

#print axioms HigherRankBarrington.transposition_minor_one

/-! ### MinorSwapTwo -/

#print axioms HigherRankBarrington.transposition_minor_two

/-! ### MinorSwapThree -/

#print axioms HigherRankBarrington.transposition_minor_three
#print axioms HigherRankBarrington.transposition_minor_scale

/-! ### MinorCycle -/

#print axioms HigherRankBarrington.three_cycle_minor_one
#print axioms HigherRankBarrington.three_cycle_minor_two

/-! ### Exclusion -/

#print axioms HigherRankBarrington.Cx.mul_eq_zero
#print axioms HigherRankBarrington.Cx.mul_ne_zero
#print axioms HigherRankBarrington.Cx.lit_ne
#print axioms HigherRankBarrington.Cx.cancel
#print axioms HigherRankBarrington.Cx.pow_ne
#print axioms HigherRankBarrington.swap_elim_one
#print axioms HigherRankBarrington.swap_elim_two
#print axioms HigherRankBarrington.swap_elim_three
#print axioms HigherRankBarrington.swap_mixing
#print axioms HigherRankBarrington.swap_ratio_one
#print axioms HigherRankBarrington.swap_ratio_two
#print axioms HigherRankBarrington.swap_forced
#print axioms HigherRankBarrington.unit_ne
#print axioms HigherRankBarrington.cycle_rearranged
#print axioms HigherRankBarrington.cycle_one_split
#print axioms HigherRankBarrington.cycle_one_sum
#print axioms HigherRankBarrington.cycle_two_split
#print axioms HigherRankBarrington.cycle_two_sum
#print axioms HigherRankBarrington.cycle_cubic
#print axioms HigherRankBarrington.inverse_unique
#print axioms HigherRankBarrington.eq_of_sub
#print axioms HigherRankBarrington.cycTrace_value
#print axioms HigherRankBarrington.transposition_excluded
#print axioms HigherRankBarrington.unit_sum_rigid
#print axioms HigherRankBarrington.three_cycle_excluded

/-! ### FiniteGate -/

#print axioms HigherRankBarrington.SchurStable
#print axioms HigherRankBarrington.schur_small
#print axioms HigherRankBarrington.doublet_first
#print axioms HigherRankBarrington.doublet_second
#print axioms HigherRankBarrington.spin2Contracting
#print axioms HigherRankBarrington.spin1Nilpotent
#print axioms HigherRankBarrington.spin2_root_modulus
#print axioms HigherRankBarrington.a5_dichotomy

/-! ### Swap -/

#print axioms HigherRankBarrington.M2
#print axioms HigherRankBarrington.M2.casesOn
#print axioms HigherRankBarrington.M2.noConfusion
#print axioms HigherRankBarrington.M2.recOn
#print axioms HigherRankBarrington.M2.mk
#print axioms HigherRankBarrington.M2.mk.noConfusion
#print axioms HigherRankBarrington.M2.a11
#print axioms HigherRankBarrington.M2.a12
#print axioms HigherRankBarrington.M2.a21
#print axioms HigherRankBarrington.M2.a22
#print axioms HigherRankBarrington.M2.mul
#print axioms HigherRankBarrington.M2.add
#print axioms HigherRankBarrington.M2.scalar
#print axioms HigherRankBarrington.M2.ext'
#print axioms HigherRankBarrington.planeH
#print axioms HigherRankBarrington.planeJ
#print axioms HigherRankBarrington.plane_relations
#print axioms HigherRankBarrington.planeComb
#print axioms HigherRankBarrington.plane_square
#print axioms HigherRankBarrington.plane_invertible
#print axioms HigherRankBarrington.offDiag
#print axioms HigherRankBarrington.commuting_proportional
#print axioms HigherRankBarrington.commutant_scalar
#print axioms HigherRankBarrington.sixtyQ
#print axioms HigherRankBarrington.sixty
#print axioms HigherRankBarrington.diagUV
#print axioms HigherRankBarrington.sixtyTrace
#print axioms HigherRankBarrington.sixty_closure
#print axioms HigherRankBarrington.sixty_cosine
#print axioms HigherRankBarrington.repeatedTrace
#print axioms HigherRankBarrington.repeated_identity
#print axioms HigherRankBarrington.repeatedQ
#print axioms HigherRankBarrington.repeated_quartic_pos
#print axioms HigherRankBarrington.repeated_excluded
