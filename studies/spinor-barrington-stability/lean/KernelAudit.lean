import Lean
import SpinorBarrington
import CheckSignatures
import VerifyAxioms

/-!
Kernel-level environment audit for `SpinorBarrington`.

Directly inspects the Lean 4.36.0 kernel environment via `Lean.collectAxioms` and `eqExprExact`:
1. Verifies that `SpinorBarrington`, its 6 submodules, `CheckSignatures`, and `VerifyAxioms`
   import ONLY `Init` and sibling `SpinorBarrington.*` modules (strict pure-`Init` isolation).
2. Verifies exact structural equality (`eqExprExact`, checking AST structure, binder names modulo
   macro scopes, binder infos, and universe level parameters) on all 11 core prerequisite
   definitions (`adMat`, `gateU`, `gateV`, `gateS`, `schurStable2`, `schurStable3`, `winPoly`,
   `SchurReject`, `schurReject3`, `Iv.Mem`, `Iv.ivSchurReject`) AND on all constructor types of
   the 6 core prerequisite classes, structures, and inductives (`CSemi`, `CRing`, `ORing`,
   `IsRot`, `IsGate`, `RootsInDisk`), defeating any proof-preserving rename or weakening of
   prerequisite axioms or hypotheses (e.g., weakening `ORing.zero_lt_one`, `IsGate.nontriv`, or
   `RootsInDisk.real` to `True`). Also pins exact field counts of all 9 core structures.
3. Iterates over EVERY constant in all 7 `SpinorBarrington` modules (`3,059` total constants =
   `3,017` fresh-replay-eligible + `3` compiler-generated `*.ctorIdx._impl` + `39` compiler-generated
   `*._unsafe_rec`; `2,109` theorem constants + `837` definition constants = `2,946` thm/def
   constants), forbidding declared postulates, opaques, user non-safe definitions, and user
   non-total definitions, and proving EVERY SINGLE ONE of all `3,059` constants has strictly
   EMPTY kernel dependencies (`[]` — zero `propext`, zero `Classical.choice`, zero `Quot.sound`,
   zero `sorryAx`, zero `Lean.ofReduceBool`).
-/

namespace H1KernelAudit

open SpinorBarrington Lean Meta

universe u

-- Shadow prerequisite classes, structures, and inductives for exact constructor-type pinning
class Exp_CSemi (K : Type u) extends Add K, Mul K where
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

class Exp_CRing (K : Type u) extends CSemi K, Neg K, Sub K where
  add_neg : ∀ a : K, a + -a = CSemi.nat 0
  sub_eq : ∀ a b : K, a - b = a + -b

class Exp_ORing (K : Type u) extends CRing K, LT K where
  zero_lt_one : (CSemi.nat 0 : K) < CSemi.nat 1
  lt_irrefl : ∀ a : K, ¬ a < a
  lt_trans : ∀ a b c : K, a < b → b < c → a < c
  lt_tri : ∀ a b : K, a < b ∨ a = b ∨ b < a
  add_lt : ∀ a b c : K, a < b → a + c < b + c
  mul_pos : ∀ a b : K, CSemi.nat 0 < a → CSemi.nat 0 < b → CSemi.nat 0 < a * b

structure Exp_IsRot {K : Type u} [CRing K] (M : Mat3 K) : Prop where
  orth : M.T ⬝ M = Mat3.one
  det : det3 M = 1

structure Exp_IsGate {K : Type u} [CRing K] (a b g : Quat K) (P Q : Mat3 K) : Prop where
  ha : a.nrm = 1
  hb : b.nrm = 1
  hP : IsRot P
  hQ : IsRot Q
  closed : Quat.comm a b = g
  aw : a.w = g.w
  bw : b.w = g.w
  av : P ⬝ᵥ g.vec = a.vec
  bv : Q ⬝ᵥ g.vec = b.vec
  nontriv : g.vec ≠ V3.zero

inductive Exp_RootsInDisk {K : Type u} [ORing K] (ρ T E D : K) : Prop where
  | real (r1 r2 r3 : K) (h1 : r1 * r1 ≤ ρ * ρ) (h2 : r2 * r2 ≤ ρ * ρ) (h3 : r3 * r3 ≤ ρ * ρ)
      (hT : T = r1 + r2 + r3) (hE : E = r1 * r2 + r2 * r3 + r3 * r1) (hD : D = r1 * r2 * r3)
  | pair (r u v : K) (h1 : r * r ≤ ρ * ρ) (h2 : u * u + v * v ≤ ρ * ρ)
      (hT : T = r + 2 * u) (hE : E = 2 * r * u + (u * u + v * v)) (hD : D = r * (u * u + v * v))

-- Shadow prerequisite definitions for exact type + body pinning
def Exp_adMat {K : Type u} [CRing K] (q : Quat K) : Mat3 K :=
  ⟨q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z, 2 * (q.x * q.y - q.w * q.z),
   2 * (q.x * q.z + q.w * q.y),
   2 * (q.x * q.y + q.w * q.z), q.w * q.w - q.x * q.x + q.y * q.y - q.z * q.z,
   2 * (q.y * q.z - q.w * q.x),
   2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x),
   q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z⟩

def Exp_gateU {K : Type u} [CRing K] (a b : Quat K) (P : Mat3 K) : Mat3 K :=
  adMat (b ⋆ a) ⬝ (adMat b.conj).sub (Mat3.one.smul b.nrm) ⬝ P

def Exp_gateV {K : Type u} [CRing K] (a b : Quat K) (Q : Mat3 K) : Mat3 K :=
  (adMat b ⬝ (adMat a).sub (Mat3.one.smul a.nrm) ⬝ Q).smul a.nrm

def Exp_gateS {K : Type u} [CRing K] (a b : Quat K) (P Q : Mat3 K) : Mat3 K :=
  (gateU a b P).add (gateV a b Q)

def Exp_schurStable3 {K : Type u} [ORing K] (T E D : K) : Prop :=
  (-1 ≤ D ∧ D ≤ 1) ∧ (-(1 + E) ≤ T + D ∧ T + D ≤ 1 + E) ∧ E + D * D - T * D ≤ 1

def Exp_schurStable2 {K : Type u} [ORing K] (T E : K) : Prop :=
  (-1 ≤ E ∧ E ≤ 1) ∧ (-(1 + E) ≤ T ∧ T ≤ 1 + E)

def Exp_winPoly {K : Type u} [ORing K] (c : K) : K :=
  2 * (c * c * c) + 2 * (c * c) - 2 * c - 1

def Exp_SchurReject {K : Type u} [ORing K] (ρ T E D : K) : Prop :=
  (ρ * ρ * ρ < D ∨ D < -(ρ * ρ * ρ)) ∨
  (ρ * ρ * ρ + E * ρ < T * (ρ * ρ) + D ∨ T * (ρ * ρ) + D < -(ρ * ρ * ρ + E * ρ)) ∨
  ρ * ρ * ρ * ρ * ρ * ρ < E * (ρ * ρ * ρ * ρ) + D * D - T * D * (ρ * ρ)

def Exp_schurReject3 {K : Type u} [ORing K] (T E D : K) : Prop :=
  (1 < D ∨ D < -1) ∨ (1 + E < T + D ∨ T + D < -(1 + E)) ∨ 1 < E + D * D - T * D ∨
  (D = 0 ∧ ((1 < E ∨ E < -1) ∨ (1 + E < T ∨ T < -(1 + E))))

def Exp_IvMem {K : Type u} [ORing K] (k : Nat) (X : K) (I : Iv) : Prop :=
  0 ≤ CSemi.nat (Iv.p2n k) * X - zc I.lo ∧ 0 ≤ zc I.hi - CSemi.nat (Iv.p2n k) * X

def Exp_ivSchurReject (k : Nat) (T E D : Iv) : Bool :=
  let o := Iv.one k
  let t := Iv.ivAdd T D
  let e := Iv.ivAdd o E
  decide (0 < (Iv.ivSub D o).lo) || (decide (0 < (Iv.ivSub (Iv.ivSub (Iv.ivSub D D) D) o).lo) ||
  (decide (0 < (Iv.ivSub t e).lo) || (decide (0 < (Iv.ivSub (Iv.ivSub (Iv.ivSub t t) t) e).lo) ||
  decide (0 < (Iv.ivSub (Iv.ivSub (Iv.ivAdd E (Iv.ivMul k D D)) (Iv.ivMul k T D)) o).lo))))

private def substConstName (oldName newName : Name) : Expr → Expr
  | .const n ls => .const (if n == oldName then newName else n) ls
  | .app f a => .app (substConstName oldName newName f) (substConstName oldName newName a)
  | .lam n t b bi => .lam n (substConstName oldName newName t) (substConstName oldName newName b) bi
  | .forallE n t b bi => .forallE n (substConstName oldName newName t) (substConstName oldName newName b) bi
  | .letE n t v b nd => .letE n (substConstName oldName newName t) (substConstName oldName newName v) (substConstName oldName newName b) nd
  | .mdata m e => .mdata m (substConstName oldName newName e)
  | .proj n i s => .proj (if n == oldName then newName else n) i (substConstName oldName newName s)
  | e => e

private def eqExprExact : Expr → Expr → Bool
  | .bvar i, .bvar j => i == j
  | .fvar i, .fvar j => i == j
  | .mvar i, .mvar j => i == j
  | .sort u, .sort v => u == v
  | .const n1 ls1, .const n2 ls2 => n1 == n2 && ls1 == ls2
  | .app f1 a1, .app f2 a2 => eqExprExact f1 f2 && eqExprExact a1 a2
  | .lam n1 t1 b1 bi1, .lam n2 t2 b2 bi2 =>
      n1.eraseMacroScopes == n2.eraseMacroScopes && bi1 == bi2
      && eqExprExact t1 t2 && eqExprExact b1 b2
  | .forallE n1 t1 b1 bi1, .forallE n2 t2 b2 bi2 =>
      n1.eraseMacroScopes == n2.eraseMacroScopes && bi1 == bi2
      && eqExprExact t1 t2 && eqExprExact b1 b2
  | .letE n1 t1 v1 b1 nd1, .letE n2 t2 v2 b2 nd2 =>
      n1.eraseMacroScopes == n2.eraseMacroScopes && nd1 == nd2
      && eqExprExact t1 t2 && eqExprExact v1 v2 && eqExprExact b1 b2
  | .lit l1, .lit l2 => l1 == l2
  | .mdata _ e1, e2 => eqExprExact e1 e2
  | e1, .mdata _ e2 => eqExprExact e1 e2
  | .proj n1 i1 s1, .proj n2 i2 s2 => n1 == n2 && i1 == i2 && eqExprExact s1 s2
  | _, _ => false

#eval show MetaM Unit from do
  let env ← getEnv

  let proofMods : List Name := [
    `SpinorBarrington,
    `SpinorBarrington.Algebra,
    `SpinorBarrington.WindowAndFormula,
    `SpinorBarrington.RefreshAndDepth2,
    `SpinorBarrington.TreeContraction,
    `SpinorBarrington.Discrete2I,
    `SpinorBarrington.IntervalSchur
  ]
  let auditMods : List Name := proofMods ++ [`CheckSignatures, `VerifyAxioms]

  -- 1. Pure-Init import isolation across all 9 non-meta modules
  for mod in auditMods do
    let some idx := env.getModuleIdx? mod
      | throwError "missing module {mod}"
    let mdata := env.header.moduleData[idx.toNat]!
    for imp in mdata.imports do
      let impMod := imp.module
      if impMod != `Init && !proofMods.contains impMod then
        throwError "unauthorized import {impMod} in {mod}"

  -- 2a. Exact structural check on all 11 core prerequisite definitions
  let defPairs : List (Name × Name) := [
    (`SpinorBarrington.adMat, `H1KernelAudit.Exp_adMat),
    (`SpinorBarrington.gateU, `H1KernelAudit.Exp_gateU),
    (`SpinorBarrington.gateV, `H1KernelAudit.Exp_gateV),
    (`SpinorBarrington.gateS, `H1KernelAudit.Exp_gateS),
    (`SpinorBarrington.schurStable3, `H1KernelAudit.Exp_schurStable3),
    (`SpinorBarrington.schurStable2, `H1KernelAudit.Exp_schurStable2),
    (`SpinorBarrington.winPoly, `H1KernelAudit.Exp_winPoly),
    (`SpinorBarrington.SchurReject, `H1KernelAudit.Exp_SchurReject),
    (`SpinorBarrington.schurReject3, `H1KernelAudit.Exp_schurReject3),
    (`SpinorBarrington.Iv.Mem, `H1KernelAudit.Exp_IvMem),
    (`SpinorBarrington.Iv.ivSchurReject, `H1KernelAudit.Exp_ivSchurReject)
  ]
  for (dName, expName) in defPairs do
    let some (.defnInfo d1) := env.find? dName
      | throwError "missing definition {dName}"
    let some (.defnInfo d2) := env.find? expName
      | throwError "missing expected definition {expName}"
    if d1.levelParams != d2.levelParams || !eqExprExact d1.type d2.type || !eqExprExact d1.value d2.value then
      throwError "prerequisite definition drift for {dName}"

  -- 2b. Exact structural check on ALL constructor types of prerequisite classes, structures, and inductives
  let indPairs : List (Name × Name) := [
    (`SpinorBarrington.CSemi, `H1KernelAudit.Exp_CSemi),
    (`SpinorBarrington.CRing, `H1KernelAudit.Exp_CRing),
    (`SpinorBarrington.ORing, `H1KernelAudit.Exp_ORing),
    (`SpinorBarrington.IsRot, `H1KernelAudit.Exp_IsRot),
    (`SpinorBarrington.IsGate, `H1KernelAudit.Exp_IsGate),
    (`SpinorBarrington.RootsInDisk, `H1KernelAudit.Exp_RootsInDisk)
  ]
  for (iName, expName) in indPairs do
    let some (.inductInfo i1) := env.find? iName
      | throwError "missing inductive/class {iName}"
    let some (.inductInfo i2) := env.find? expName
      | throwError "missing expected inductive/class {expName}"
    if i1.levelParams != i2.levelParams || i1.numParams != i2.numParams || i1.numIndices != i2.numIndices
        || i1.ctors.length != i2.ctors.length || !eqExprExact i1.type i2.type then
      throwError "prerequisite inductive header drift for {iName}"
    for (c1Name, c2Name) in i1.ctors.zip i2.ctors do
      let some (.ctorInfo c1) := env.find? c1Name
        | throwError "missing ctor {c1Name}"
      let some (.ctorInfo c2) := env.find? c2Name
        | throwError "missing expected ctor {c2Name}"
      let c1Leaf := c1Name.replacePrefix iName .anonymous
      let c2Leaf := c2Name.replacePrefix expName .anonymous
      let expType := substConstName expName iName c2.type
      if c1Leaf != c2Leaf || c1.levelParams != c2.levelParams || c1.numFields != c2.numFields || !eqExprExact c1.type expType then
        throwError "prerequisite constructor drift for {c1Name} (expected leaf {c2Leaf})"

  -- 3. Pin exact field counts on all 9 core structures
  let structChecks : List (Name × Nat) := [
    (`SpinorBarrington.Quat, 4),
    (`SpinorBarrington.V3, 3),
    (`SpinorBarrington.Mat3, 9),
    (`SpinorBarrington.IsRot, 2),
    (`SpinorBarrington.IsGate, 10),
    (`SpinorBarrington.ZSqrt5, 2),
    (`SpinorBarrington.ZPhi, 2),
    (`SpinorBarrington.Quartic, 4),
    (`SpinorBarrington.Iv, 2)
  ]
  for (sName, expFields) in structChecks do
    let some (.inductInfo ii) := env.find? sName
      | throwError "missing structure {sName}"
    let some ctorName := ii.ctors.head?
      | throwError "missing constructor for {sName}"
    let some (.ctorInfo ci) := env.find? ctorName
      | throwError "missing ctorInfo for {ctorName}"
    if ci.numFields != expFields then
      throwError "structure {sName} field count mismatch: got {ci.numFields}, expected {expFields}"

  -- 4. Full-environment zero-axiom audit across ALL 3,059 constants
  let mut totalConsts : Nat := 0
  let mut replayEligible : Nat := 0
  let mut implHelpers : Nat := 0
  let mut recHelpers : Nat := 0
  let mut theoremConsts : Nat := 0
  let mut defnConsts : Nat := 0

  for mod in proofMods do
    let some idx := env.getModuleIdx? mod
      | throwError "missing module {mod}"
    let mdata := env.header.moduleData[idx.toNat]!
    for n in mdata.constNames do
      totalConsts := totalConsts + 1
      let some ci := env.find? n
        | throwError "missing constant {n}"
      if ci matches .axiomInfo _ then
        throwError "declared postulate forbidden: {n}"
      if ci matches .opaqueInfo _ then
        throwError "opaque constant forbidden: {n}"
      if ci.isUnsafe then
        if !n.toString.endsWith ".ctorIdx._impl" then
          throwError "user non-safe constant forbidden: {n}"
        implHelpers := implHelpers + 1
      else if ci.isPartial then
        if !n.toString.endsWith "._unsafe_rec" then
          throwError "user non-total constant forbidden: {n}"
        recHelpers := recHelpers + 1
      else
        replayEligible := replayEligible + 1
      match ci with
      | .thmInfo _ => theoremConsts := theoremConsts + 1
      | .defnInfo _ => defnConsts := defnConsts + 1
      | _ => pure ()
      let deps ← Lean.collectAxioms n
      if !deps.isEmpty then
        throwError "non-empty kernel dependencies {deps} on {n}"

  if totalConsts != 3059 || replayEligible != 3017 || implHelpers != 3 || recHelpers != 39
      || theoremConsts != 2109 || defnConsts != 837 then
    throwError "unexpected inventory: total={totalConsts} replay={replayEligible} impl={implHelpers} rec={recHelpers} thms={theoremConsts} defns={defnConsts}"

  IO.println "H1_KERNEL_AUDIT_ALL_3059_ZERO_AXIOMS_OK=1"

end H1KernelAudit
