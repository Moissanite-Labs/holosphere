import SpinorBarrington.TreeContraction
import SpinorBarrington.IntervalSchur
/-
Theorem H1.5: the exact atlas of commutator gates in the binary icosahedral group `2I`.

The `120` elements are stored as `2 q` with `q` a unit icosian, so every coordinate is in `Z[φ]`.
For stored `P, Q, g` the commutator equation reads `[P g P̄, Q g Q̄] = 2048 g` and the Jacobians carry
the factor `2²⁰`. All enumerations run in the kernel; `icos` is proved to be closed under the
product, so it is the group `2I`. The final section transports the enumerations to unit quaternions
and rotations over any ordered ring containing the golden ratio and `1/2`.

The copy of `2I` used here is the one containing `P₀, Q₀, τ₀, g_a, g_b` below.
-/
universe u
set_option genInjectivity false
set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 4000000
set_option maxHeartbeats 40000000
set_option maxRecDepth 1000000

namespace SpinorBarrington
open V3 Mat3

/-! ## Evaluation-friendly combinators and their specifications -/

/-- `p` holds on the whole list. -/
def allL {α : Type} (p : α → Bool) : List α → Bool
  | [] => true
  | x :: l => cond (p x) (allL p l) false
/-- `p` holds somewhere. -/
def anyL {α : Type} (p : α → Bool) : List α → Bool
  | [] => false
  | x :: l => cond (p x) true (anyL p l)
/-- Number of list entries satisfying `p`. -/
def countL {α : Type} (p : α → Bool) : List α → Nat
  | [] => 0
  | x :: l => cond (p x) (countL p l + 1) (countL p l)
/-- Number of pairs in `l × r` satisfying `p`. -/
def countPairs {α β : Type} (p : α → β → Bool) (l : List α) (r : List β) : Nat :=
  match l with
  | [] => 0
  | x :: l => countL (p x) r + countPairs p l r
/-- Sublist of entries satisfying `p`. -/
def filterL {α : Type} (p : α → Bool) : List α → List α
  | [] => []
  | x :: l => cond (p x) (x :: filterL p l) (filterL p l)

theorem cond_true {a b : Bool} (h : cond a b false = true) : a = true ∧ b = true := by
  cases a with
  | true => exact ⟨rfl, h⟩
  | false => exact nomatch h
theorem allL_sound {α : Type} {p : α → Bool} : ∀ {l : List α}, allL p l = true → ∀ x ∈ l, p x = true
  | [], _, _, hx => nomatch hx
  | _ :: _, h, x, hx => by
    have k := cond_true h
    cases hx with
    | head => exact k.1
    | tail _ hx => exact allL_sound k.2 x hx
theorem anyL_sound {α : Type} {p : α → Bool} : ∀ {l : List α}, anyL p l = true → ∃ x ∈ l, p x = true
  | [], h => nomatch h
  | y :: l, h => by
    cases hy : p y with
    | true => exact ⟨y, .head _, hy⟩
    | false =>
      have h : cond (p y) true (anyL p l) = true := h
      rw [hy] at h
      obtain ⟨x, hx, hp⟩ := anyL_sound (l := l) h
      exact ⟨x, .tail _ hx, hp⟩
theorem anyL_complete {α : Type} {p : α → Bool} : ∀ {l : List α} {x : α}, x ∈ l → p x = true →
    anyL p l = true
  | y :: l, x, hx, hp => by
    show cond (p y) true (anyL p l) = true
    cases hx with
    | head => rw [hp]; rfl
    | tail _ hx => rw [anyL_complete hx hp]; cases p y <;> rfl

theorem dec_of {p : Prop} [d : Decidable p] (h : decide p = true) : p := by
  cases d with
  | isTrue k => exact k
  | isFalse _ => exact nomatch h
theorem dec_to {p : Prop} [d : Decidable p] (h : p) : decide p = true := by
  cases d with
  | isTrue _ => rfl
  | isFalse k => exact absurd h k
theorem dec_eq {p : Prop} [Decidable p] {b : Bool} (h1 : b = true → p) (h2 : p → b = true) :
    b = decide p := by
  cases b with
  | true => exact (dec_to (h1 rfl)).symm
  | false => cases h : decide p with
    | false => rfl
    | true => exact h2 (dec_of h)

/-- Fast equality test on `Z[φ]`. -/
def zeq (x y : ZPhi) : Bool := cond (decide (x.a = y.a)) (decide (x.b = y.b)) false
/-- Fast equality test on quaternions. -/
def qeq (p q : Quat ZPhi) : Bool :=
  cond (zeq p.w q.w) (cond (zeq p.x q.x) (cond (zeq p.y q.y) (zeq p.z q.z) false) false) false
theorem zeq_eq (x y : ZPhi) : zeq x y = decide (x = y) := by
  refine dec_eq (fun h => ?_) (fun h => ?_)
  · have k := cond_true h
    exact ZPhi.ext' (dec_of k.1) (dec_of k.2)
  · rw [h]; unfold zeq; rw [dec_to (rfl : y.a = y.a), dec_to (rfl : y.b = y.b)]; rfl
theorem zeq_sound {x y : ZPhi} (h : zeq x y = true) : x = y := dec_of (zeq_eq x y ▸ h)
theorem zeq_refl (x : ZPhi) : zeq x x = true := (zeq_eq x x).trans (dec_to rfl)
theorem qeq_eq (p q : Quat ZPhi) : qeq p q = decide (p = q) := by
  refine dec_eq (fun h => ?_) (fun h => ?_)
  · have k := cond_true h
    have k1 := cond_true k.2
    have k2 := cond_true k1.2
    exact Quat.ext' (zeq_sound k.1) (zeq_sound k1.1) (zeq_sound k2.1) (zeq_sound k2.2)
  · rw [h]; unfold qeq; rw [zeq_refl, zeq_refl, zeq_refl, zeq_refl]; rfl
theorem qeq_sound {p q : Quat ZPhi} (h : qeq p q = true) : p = q := dec_of (qeq_eq p q ▸ h)

/-- Evaluate a natural number before continuing. -/
def fN {α : Sort u} (n : Nat) (k : Nat → α) : α := Nat.rec (k 0) (fun m _ => k (m + 1)) n
/-- Evaluate an integer before continuing. -/
def fI {α : Sort u} : Int → (Int → α) → α
  | .ofNat n, k => fN n fun n => k (.ofNat n)
  | .negSucc n, k => fN n fun n => k (.negSucc n)
/-- Evaluate an element of `Z[φ]` before continuing. -/
def fZ {α : Sort u} (z : ZPhi) (k : ZPhi → α) : α := fI z.a fun a => fI z.b fun b => k ⟨a, b⟩
/-- Evaluate a quaternion before continuing. -/
def fQ {α : Sort u} (q : Quat ZPhi) (k : Quat ZPhi → α) : α :=
  fZ q.w fun w => fZ q.x fun x => fZ q.y fun y => fZ q.z fun z => k ⟨w, x, y, z⟩
/-- Evaluate a matrix before continuing. -/
def fM {α : Sort u} (A : Mat3 ZPhi) (k : Mat3 ZPhi → α) : α :=
  fZ A.a11 fun a => fZ A.a12 fun b => fZ A.a13 fun c => fZ A.a21 fun d => fZ A.a22 fun e =>
  fZ A.a23 fun f => fZ A.a31 fun g => fZ A.a32 fun h => fZ A.a33 fun i => k ⟨a, b, c, d, e, f, g, h, i⟩
theorem fN_eq {α : Sort u} (n : Nat) (k : Nat → α) : fN n k = k n := by cases n <;> rfl
theorem fI_eq {α : Sort u} (n : Int) (k : Int → α) : fI n k = k n := by
  cases n with
  | ofNat n => exact fN_eq n fun n => k (.ofNat n)
  | negSucc n => exact fN_eq n fun n => k (.negSucc n)
theorem fZ_eq {α : Sort u} (z : ZPhi) (k : ZPhi → α) : fZ z k = k z := by
  unfold fZ; rw [fI_eq, fI_eq]
theorem fQ_eq {α : Sort u} (q : Quat ZPhi) (k : Quat ZPhi → α) : fQ q k = k q := by
  unfold fQ; rw [fZ_eq, fZ_eq, fZ_eq, fZ_eq]
theorem fM_eq {α : Sort u} (A : Mat3 ZPhi) (k : Mat3 ZPhi → α) : fM A k = k A := by
  unfold fM; rw [fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq]

/-! ## The group `2I` -/

/-- The `120` icosians, each multiplied by `2`; `⟨a, b⟩` is `a + b φ`. -/
def icos : List (Quat ZPhi) := [
  ⟨⟨2, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩, ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨-1, 1⟩, ⟨0, 0⟩, ⟨0, 1⟩⟩, ⟨⟨1, 0⟩, ⟨0, 1⟩, ⟨1, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, 1⟩, ⟨0, 0⟩⟩, ⟨⟨-2, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨-1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨1, -1⟩, ⟨0, 1⟩, ⟨0, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨-1, 1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨1, -1⟩, ⟨1, 0⟩, ⟨0, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 1⟩, ⟨0, 1⟩, ⟨0, 0⟩, ⟨1, 0⟩⟩, ⟨⟨-1, 1⟩, ⟨0, 1⟩, ⟨0, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨1, -1⟩, ⟨1, 0⟩, ⟨0, 1⟩, ⟨0, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨0, -1⟩, ⟨1, -1⟩, ⟨-1, 0⟩, ⟨0, 0⟩⟩, ⟨⟨0, -1⟩, ⟨0, 0⟩, ⟨-1, 1⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨-1, 0⟩, ⟨1, -1⟩, ⟨0, 1⟩⟩, ⟨⟨0, -1⟩, ⟨1, 0⟩, ⟨0, 0⟩, ⟨1, -1⟩⟩,
  ⟨⟨-1, 0⟩, ⟨-1, 1⟩, ⟨0, 0⟩, ⟨0, 1⟩⟩, ⟨⟨0, 0⟩, ⟨0, 1⟩, ⟨1, 0⟩, ⟨-1, 1⟩⟩,
  ⟨⟨0, 0⟩, ⟨1, -1⟩, ⟨0, 1⟩, ⟨1, 0⟩⟩, ⟨⟨0, 0⟩, ⟨-1, 1⟩, ⟨0, -1⟩, ⟨1, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, 1⟩, ⟨1, -1⟩, ⟨0, 0⟩⟩, ⟨⟨0, 0⟩, ⟨1, 0⟩, ⟨-1, 1⟩, ⟨0, 1⟩⟩,
  ⟨⟨0, 0⟩, ⟨-1, 1⟩, ⟨0, -1⟩, ⟨-1, 0⟩⟩, ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨1, 0⟩, ⟨-1, 1⟩, ⟨0, -1⟩⟩, ⟨⟨0, -1⟩, ⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨1, -1⟩, ⟨0, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, -1⟩, ⟨-1, 1⟩, ⟨0, 0⟩⟩, ⟨⟨1, -1⟩, ⟨-1, 0⟩, ⟨0, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, 0⟩, ⟨0, 1⟩, ⟨1, -1⟩⟩, ⟨⟨0, -1⟩, ⟨-1, 0⟩, ⟨0, 0⟩, ⟨-1, 1⟩⟩,
  ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨-1, 1⟩, ⟨0, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, -1⟩, ⟨-1, 1⟩, ⟨-1, 0⟩, ⟨0, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨1, -1⟩, ⟨0, 0⟩, ⟨0, 1⟩⟩,
  ⟨⟨1, -1⟩, ⟨0, 1⟩, ⟨0, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨1, -1⟩, ⟨-1, 0⟩, ⟨0, 1⟩, ⟨0, 0⟩⟩, ⟨⟨0, -1⟩, ⟨0, 0⟩, ⟨1, -1⟩, ⟨1, 0⟩⟩,
  ⟨⟨-1, 1⟩, ⟨0, 0⟩, ⟨-1, 0⟩, ⟨0, 1⟩⟩, ⟨⟨0, -1⟩, ⟨0, 0⟩, ⟨1, -1⟩, ⟨-1, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, 1⟩, ⟨-1, 1⟩, ⟨0, 0⟩⟩, ⟨⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨-1, 1⟩, ⟨0, 0⟩, ⟨-1, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, -1⟩⟩, ⟨⟨-1, 1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨-1, 1⟩, ⟨0, -1⟩, ⟨0, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨-1, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨-1, 1⟩, ⟨-1, 0⟩, ⟨0, 1⟩, ⟨0, 0⟩⟩, ⟨⟨1, -1⟩, ⟨0, -1⟩, ⟨0, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨1, -1⟩, ⟨0, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩⟩, ⟨⟨-1, 1⟩, ⟨-1, 0⟩, ⟨0, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, -1⟩, ⟨0, 0⟩, ⟨-1, 1⟩, ⟨-1, 0⟩⟩, ⟨⟨-1, 0⟩, ⟨0, -1⟩, ⟨1, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩, ⟨⟨1, 0⟩, ⟨0, -1⟩, ⟨-1, 1⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, -1⟩, ⟨-1, 0⟩, ⟨0, 0⟩, ⟨1, -1⟩⟩, ⟨⟨-1, 0⟩, ⟨0, 0⟩, ⟨0, -1⟩, ⟨-1, 1⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, 0⟩, ⟨0, 1⟩, ⟨-1, 1⟩⟩, ⟨⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨0, 0⟩, ⟨0, 1⟩, ⟨1, -1⟩⟩, ⟨⟨0, -1⟩, ⟨1, -1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨-1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩, ⟨⟨1, 0⟩, ⟨1, -1⟩, ⟨0, 0⟩, ⟨0, 1⟩⟩,
  ⟨⟨-1, 0⟩, ⟨0, 0⟩, ⟨0, -1⟩, ⟨1, -1⟩⟩, ⟨⟨-1, 0⟩, ⟨-1, 1⟩, ⟨0, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨0, -1⟩, ⟨1, 0⟩, ⟨0, 0⟩, ⟨-1, 1⟩⟩, ⟨⟨-1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨1, 0⟩, ⟨1, -1⟩, ⟨0, 0⟩, ⟨0, -1⟩⟩,
  ⟨⟨0, 1⟩, ⟨0, 0⟩, ⟨1, -1⟩, ⟨-1, 0⟩⟩, ⟨⟨0, 1⟩, ⟨-1, 0⟩, ⟨0, 0⟩, ⟨-1, 1⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, -1⟩, ⟨-1, 0⟩, ⟨1, -1⟩⟩, ⟨⟨0, 0⟩, ⟨1, -1⟩, ⟨0, 1⟩, ⟨-1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨-1, 0⟩, ⟨1, -1⟩, ⟨0, -1⟩⟩, ⟨⟨0, 0⟩, ⟨-2, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨1, -1⟩, ⟨-1, 0⟩, ⟨0, 0⟩⟩, ⟨⟨0, 0⟩, ⟨-1, 0⟩, ⟨-1, 1⟩, ⟨0, -1⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, -1⟩, ⟨1, 0⟩, ⟨-1, 1⟩⟩, ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨0, 0⟩, ⟨-1, 1⟩, ⟨1, 0⟩⟩, ⟨⟨0, 0⟩, ⟨0, -1⟩, ⟨1, 0⟩, ⟨1, -1⟩⟩,
  ⟨⟨0, 0⟩, ⟨1, -1⟩, ⟨0, -1⟩, ⟨1, 0⟩⟩, ⟨⟨0, 0⟩, ⟨-1, 1⟩, ⟨0, 1⟩, ⟨-1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨-2, 0⟩⟩, ⟨⟨0, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩, ⟨1, -1⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, -1⟩, ⟨-1, 0⟩, ⟨-1, 1⟩⟩, ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨-2, 0⟩, ⟨0, 0⟩⟩, ⟨⟨0, 0⟩, ⟨1, -1⟩, ⟨0, -1⟩, ⟨-1, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨-1, 1⟩, ⟨0, 0⟩, ⟨0, -1⟩⟩, ⟨⟨1, 0⟩, ⟨0, 0⟩, ⟨0, -1⟩, ⟨-1, 1⟩⟩,
  ⟨⟨0, 1⟩, ⟨1, -1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩, ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨0, 0⟩, ⟨-1, 1⟩, ⟨-1, 0⟩⟩, ⟨⟨1, 0⟩, ⟨0, -1⟩, ⟨1, -1⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨-1, 0⟩, ⟨0, 0⟩, ⟨1, -1⟩⟩, ⟨⟨1, 0⟩, ⟨0, 0⟩, ⟨0, 1⟩, ⟨-1, 1⟩⟩,
  ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩⟩, ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨1, 0⟩, ⟨1, -1⟩, ⟨0, -1⟩⟩, ⟨⟨1, 0⟩, ⟨0, 1⟩, ⟨-1, 1⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨-1, 0⟩, ⟨-1, 1⟩, ⟨0, 1⟩⟩, ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩,
  ⟨⟨1, 0⟩, ⟨0, 0⟩, ⟨0, -1⟩, ⟨1, -1⟩⟩, ⟨⟨0, 1⟩, ⟨0, 0⟩, ⟨1, -1⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩, ⟨-1, 1⟩⟩, ⟨⟨0, 1⟩, ⟨-1, 1⟩, ⟨-1, 0⟩, ⟨0, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, 1⟩, ⟨1, 0⟩, ⟨1, -1⟩⟩, ⟨⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩, ⟨2, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨0, 1⟩, ⟨-1, 0⟩, ⟨1, -1⟩⟩, ⟨⟨0, 0⟩, ⟨-1, 1⟩, ⟨0, 1⟩, ⟨1, 0⟩⟩,
  ⟨⟨0, 0⟩, ⟨1, 0⟩, ⟨1, -1⟩, ⟨0, 1⟩⟩, ⟨⟨0, 0⟩, ⟨0, 1⟩, ⟨-1, 0⟩, ⟨-1, 1⟩⟩]

/-- `2 · 1`. -/
def one2 : Quat ZPhi := ⟨2, 0, 0, 0⟩
/-- First generator (`2 Q₀`). -/
def gen1 : Quat ZPhi := ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩
/-- Second generator (`2 τ₀`). -/
def gen2 : Quat ZPhi := ⟨⟨0, 1⟩, ⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩

/-- `|2I| = 120`. -/
theorem icos_length : icos.length = 120 := by decide +kernel
/-- Pairwise distinctness test. -/
def nodupB : List (Quat ZPhi) → Bool
  | [] => true
  | q :: l => cond (anyL (qeq q) l) false (nodupB l)
theorem nodupB_sound : ∀ {l : List (Quat ZPhi)}, nodupB l = true → l.Nodup
  | [], _ => .nil
  | q :: l, h => by
    have h : cond (anyL (qeq q) l) false (nodupB l) = true := h
    cases k : anyL (qeq q) l with
    | true => rw [k] at h; exact nomatch h
    | false =>
      rw [k] at h
      refine .cons (fun x hx e => ?_) (nodupB_sound h)
      have t := anyL_complete (p := qeq q) hx ((qeq_eq q x).trans (dec_to e))
      rw [k] at t; exact nomatch t
theorem icos_nodup : icos.Nodup := nodupB_sound (by decide +kernel)
/-- Every stored element is twice a unit quaternion. -/
theorem icos_nrm : ∀ q ∈ icos, q.nrm = 4 := fun q hq =>
  zeq_sound (allL_sound (p := fun q : Quat ZPhi => zeq q.nrm 4) (l := icos) (by decide +kernel) q hq)
theorem icos_one : one2 ∈ icos := .head _
/-- Closed under inverses. -/
theorem icos_conj : ∀ q ∈ icos, q.conj ∈ icos := fun q hq => by
  obtain ⟨r, hr, e⟩ := anyL_sound (allL_sound (p := fun q : Quat ZPhi =>
    fQ q.conj fun c => anyL (qeq c) icos) (l := icos) (by decide +kernel) q hq |>.symm.trans
      (fQ_eq _ _) |>.symm)
  rw [qeq_sound e]; exact hr

/-- Doubled copy of a list, evaluated. -/
def dblL {α : Sort u} : List (Quat ZPhi) → (List (Quat ZPhi) → α) → α
  | [], k => k []
  | q :: l, k => fQ (q.smul 2) fun q' => dblL l fun t => k (q' :: t)
/-- Doubled copy of a list. -/
def dbls : List (Quat ZPhi) → List (Quat ZPhi)
  | [] => []
  | q :: l => q.smul 2 :: dbls l
theorem dblL_eq {α : Sort u} : ∀ (l : List (Quat ZPhi)) (k : List (Quat ZPhi) → α),
    dblL l k = k (dbls l)
  | [], _ => rfl
  | q :: l, k => by
    show fQ (q.smul 2) (fun q' => dblL l fun t => k (q' :: t)) = _
    rw [fQ_eq, dblL_eq l]; rfl
theorem mem_dbls : ∀ {l : List (Quat ZPhi)} {q}, q ∈ dbls l → ∃ r ∈ l, q = r.smul 2
  | p :: l, q, h => by
    have h : q ∈ p.smul 2 :: dbls l := h
    cases h with
    | head => exact ⟨p, .head _, rfl⟩
    | tail _ h => obtain ⟨r, hr, e⟩ := mem_dbls h; exact ⟨r, .tail _ hr, e⟩

/-- Right multiplication by the generators maps the list into itself. -/
theorem icos_gen : ∀ q ∈ icos, (∃ r ∈ icos, q ⋆ gen1 = r.smul 2) ∧ ∃ r ∈ icos, q ⋆ gen2 = r.smul 2 := by
  have h : dblL icos (fun D => allL (fun q => fQ (q ⋆ gen1) fun r => cond (anyL (qeq r) D)
      (fQ (q ⋆ gen2) fun r => anyL (qeq r) D) false) icos) = true := by decide +kernel
  rw [dblL_eq] at h
  intro q hq
  have k := allL_sound h q hq
  rw [fQ_eq, fQ_eq] at k
  have k := cond_true k
  obtain ⟨x, hx, ex⟩ := anyL_sound k.1
  obtain ⟨y, hy, ey⟩ := anyL_sound k.2
  obtain ⟨r, hr, er⟩ := mem_dbls hx
  obtain ⟨t, ht, et⟩ := mem_dbls hy
  exact ⟨⟨r, hr, (qeq_sound ex).trans er⟩, ⟨t, ht, (qeq_sound ey).trans et⟩⟩

/-- Every element of the list, in order, is an earlier element times a generator. -/
def chain : List (Quat ZPhi) → List (Quat ZPhi) → Bool
  | _, [] => true
  | d, q :: l => cond (fQ (q.smul 2) fun q' => anyL (fun r => cond (qeq (r ⋆ gen1) q') true
      (qeq (r ⋆ gen2) q')) d) (chain (q :: d) l) false

theorem two_cancel {p q : Quat ZPhi} (h : p.smul 2 = q.smul 2) : p = q :=
  qsmul_cancel (ne_of_pos (lit_pos 2)) h

theorem chain_sound {G : Quat ZPhi → Prop} (g1 : ∀ r q, G r → r ⋆ gen1 = q.smul 2 → G q)
    (g2 : ∀ r q, G r → r ⋆ gen2 = q.smul 2 → G q) :
    ∀ {l d : List (Quat ZPhi)}, (∀ q ∈ d, G q) → chain d l = true → ∀ q ∈ l, G q
  | [], _, _, _, _, hq => nomatch hq
  | p :: l, d, hd, h, q, hq => by
    have k := cond_true h
    have hp : G p := by
      have k1 := k.1
      rw [fQ_eq] at k1
      obtain ⟨r, hr, e⟩ := anyL_sound k1
      cases e1 : qeq (r ⋆ gen1) (p.smul 2) with
      | true => exact g1 r p (hd r hr) (qeq_sound e1)
      | false => rw [e1] at e; exact g2 r p (hd r hr) (qeq_sound e)
    cases hq with
    | head => exact hp
    | tail _ hq =>
      refine chain_sound g1 g2 (d := p :: d) (fun x hx => ?_) k.2 q hq
      cases hx with
      | head => exact hp
      | tail _ hx => exact hd x hx

/-- **Exact group closure**: the product of two icosians is an icosian. -/
theorem icos_closed : ∀ p ∈ icos, ∀ q ∈ icos, ∃ r ∈ icos, p ⋆ q = r.smul 2 := by
  have sm : ∀ (p q : Quat ZPhi), p ⋆ q.smul 2 = (p ⋆ q).smul 2 := fun p q => by
    qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
  have ms : ∀ (p q : Quat ZPhi), p.smul 2 ⋆ q = (p ⋆ q).smul 2 := fun p q => by
    qring [p.w, p.x, p.y, p.z, q.w, q.x, q.y, q.z]
  have step : ∀ s : Quat ZPhi, (∀ q ∈ icos, ∃ r ∈ icos, q ⋆ s = r.smul 2) → ∀ r q : Quat ZPhi,
      (∀ p ∈ icos, ∃ t ∈ icos, p ⋆ r = t.smul 2) → r ⋆ s = q.smul 2 →
      ∀ p ∈ icos, ∃ t ∈ icos, p ⋆ q = t.smul 2 := fun s hs r q hr e p hp => by
    obtain ⟨t, ht, et⟩ := hr p hp
    obtain ⟨v, hv, ev⟩ := hs t ht
    refine ⟨v, hv, two_cancel ?_⟩
    rw [← sm, ← e, ← quat_assoc, et, ms, ev]
  intro p hp q hq
  have b1 : ∀ x ∈ [one2], ∀ p ∈ icos, ∃ r ∈ icos, p ⋆ x = r.smul 2 := fun x hx p hp => by
    cases hx with
    | head => exact ⟨p, hp, by unfold one2; qring [p.w, p.x, p.y, p.z]⟩
    | tail _ hx => exact nomatch hx
  have G := chain_sound (G := fun q => ∀ p ∈ icos, ∃ r ∈ icos, p ⋆ q = r.smul 2)
    (step gen1 fun q hq => (icos_gen q hq).1) (step gen2 fun q hq => (icos_gen q hq).2)
    (l := icos.tail) (d := [one2]) b1 (by decide +kernel)
  have hq : q ∈ one2 :: icos.tail := hq
  cases hq with
  | head => exact b1 one2 (.head _) p hp
  | tail _ hq => exact G q hq p hp

/-! ## Classes -/

/-- The trace class: stored real part `w`, i.e. `Re q = w / 2`. -/
def cls (w : ZPhi) : List (Quat ZPhi) := filterL (fun q => zeq q.w w) icos
/-- Representative of order `3`. -/
def g3 : Quat ZPhi := ⟨⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩
/-- Representative of order `4`. -/
def g4 : Quat ZPhi := ⟨⟨0, 0⟩, ⟨2, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩⟩
/-- Order `5`, `c = cos 144° = -φ/2`. -/
def g5m : Quat ZPhi := ⟨⟨0, -1⟩, ⟨1, -1⟩, ⟨-1, 0⟩, ⟨0, 0⟩⟩
/-- Order `5`, `c = cos 72° = (φ - 1)/2`. -/
def g5p : Quat ZPhi := ⟨⟨-1, 1⟩, ⟨0, 0⟩, ⟨-1, 0⟩, ⟨0, -1⟩⟩
/-- Order `6`, `c = 1/2`; this is `2 g` of the order-six witness. -/
def g6 : Quat ZPhi := ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩, ⟨-1, 0⟩⟩
/-- Order `10`, `c = cos 36° = φ/2`; this is `2 τ₀`. -/
def g10p : Quat ZPhi := ⟨⟨0, 1⟩, ⟨-1, 1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩
/-- Order `10`, `c = cos 108° = (1 - φ)/2`; this is `2 P₀`. -/
def g10m : Quat ZPhi := ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, 1⟩⟩

/-- `q` (stored doubled) has order exactly `n`: the powers `q², …, qⁿ⁻¹` are not `1` and `qⁿ = 1`. -/
def ordB (q : Quat ZPhi) : Nat → Quat ZPhi → ZPhi → Bool
  | 0, _, _ => false
  | 1, r, s => qeq r ⟨s, 0, 0, 0⟩
  | n + 1, r, s => cond (qeq r ⟨s, 0, 0, 0⟩) false
      (fQ (r ⋆ q) fun r' => fZ (s * 2) fun s' => ordB q n r' s')
/-- Size, order of the elements, and transitivity of conjugation, for one class. -/
def classB (g : Quat ZPhi) (size ord : Nat) : Bool :=
  cond (Nat.beq (countL (fun q => zeq q.w g.w) icos) size)
    (allL (fun q => cond (zeq q.w g.w) (cond (ordB q ord q 2)
      (fQ (q.smul 4) fun q' => anyL (fun p => qeq (Quat.ad p g) q') icos) false) true) icos) false
/-- The seven non-central classes: sizes, element orders, and each trace class is a single conjugacy
class of `2I`. -/
theorem class_table : classB g3 20 3 = true ∧ classB g4 30 4 = true ∧ classB g5m 12 5 = true ∧
    classB g5p 12 5 = true ∧ classB g6 20 6 = true ∧ classB g10p 12 10 = true ∧
    classB g10m 12 10 = true := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- The number of ordered pairs `(a, b)` in the class of `g` with `[a, b] = s g`, `s = ±1`
(scaled: `[2a, 2b] = 8 s (2g)`). -/
def commCount (s : Int) (g : Quat ZPhi) : Nat :=
  countPairs (fun a b => decide (Quat.comm a b = g.smul ⟨8 * s, 0⟩)) (cls g.w) (cls g.w)

/-- One evaluated pass computing both signs. -/
def scan2 (t t' a : Quat ZPhi) : List (Quat ZPhi) → Nat → Nat → (Nat → Nat → Bool) → Bool
  | [], n, m, k => k n m
  | b :: l, n, m, k => fQ (a ⋆ b) fun p => fQ (b ⋆ a) fun q => fQ (p ⋆ q.conj) fun c =>
      scan2 t t' a l (cond (qeq c t) (n + 1) n) (cond (qeq c t') (m + 1) m) k
/-- Outer loop. -/
def scanP (t t' : Quat ZPhi) (r : List (Quat ZPhi)) :
    List (Quat ZPhi) → Nat → Nat → (Nat → Nat → Bool) → Bool
  | [], n, m, k => k n m
  | a :: l, n, m, k => scan2 t t' a r n m fun n m => scanP t t' r l n m k

theorem comm_eq (a b : Quat ZPhi) : (a ⋆ b) ⋆ (b ⋆ a).conj = Quat.comm a b := by
  rw [quat_conj_mul]; rfl
theorem cond_add (c : Bool) (n m : Nat) : cond c (n + 1) n + m = n + cond c (m + 1) m := by
  cases c with
  | true => exact Nat.succ_add n m
  | false => rfl
theorem scan2_eq (t t' a : Quat ZPhi) : ∀ (l : List (Quat ZPhi)) (n m : Nat) (k : Nat → Nat → Bool),
    scan2 t t' a l n m k = k (n + countL (fun b => decide (Quat.comm a b = t)) l)
      (m + countL (fun b => decide (Quat.comm a b = t')) l)
  | [], _, _, _ => rfl
  | b :: l, n, m, k => by
    show fQ (a ⋆ b) _ = _
    rw [fQ_eq, fQ_eq, fQ_eq, scan2_eq t t' a l, comm_eq, qeq_eq, qeq_eq, cond_add, cond_add]; rfl
theorem scanP_eq (t t' : Quat ZPhi) (r : List (Quat ZPhi)) :
    ∀ (l : List (Quat ZPhi)) (n m : Nat) (k : Nat → Nat → Bool), scanP t t' r l n m k =
      k (n + countPairs (fun a b => decide (Quat.comm a b = t)) l r)
        (m + countPairs (fun a b => decide (Quat.comm a b = t')) l r)
  | [], _, _, _ => rfl
  | a :: l, n, m, k => by
    show scan2 t t' a r n m _ = _
    rw [scan2_eq, scanP_eq t t' r l, Nat.add_assoc, Nat.add_assoc]; rfl
/-- Both counts from one pass. -/
theorem counts_of_scan {g : Quat ZPhi} {n m : Nat}
    (h : fQ (g.smul 8) (fun t => fQ (g.smul ⟨-8, 0⟩) fun t' => scanP t t' (cls g.w) (cls g.w) 0 0
      fun x y => cond (Nat.beq x n) (Nat.beq y m) false) = true) :
    commCount 1 g = n ∧ commCount (-1) g = m := by
  rw [fQ_eq, fQ_eq, scanP_eq] at h
  have k := cond_true h
  have z : ∀ x : Nat, 0 + x = x := fun x => Nat.zero_add x
  rw [z, z] at k
  exact ⟨Nat.eq_of_beq_eq_true k.1, Nat.eq_of_beq_eq_true k.2⟩

/-- **Exact class counts.** For the representative `g` of each class `C`, the number of
`(a, b) ∈ C × C` with `[a, b] = +g` and with `[a, b] = -g`. (By `class_table` and
`comm_ad` the counts do not depend on the representative.) -/
theorem count_ord3 : commCount 1 g3 = 0 ∧ commCount (-1) g3 = 6 := counts_of_scan (by decide +kernel)
theorem count_ord4 : commCount 1 g4 = 0 ∧ commCount (-1) g4 = 0 := counts_of_scan (by decide +kernel)
theorem count_ord5m : commCount 1 g5m = 0 ∧ commCount (-1) g5m = 10 := counts_of_scan (by decide +kernel)
theorem count_ord5p : commCount 1 g5p = 0 ∧ commCount (-1) g5p = 10 := counts_of_scan (by decide +kernel)
theorem count_ord6 : commCount 1 g6 = 6 ∧ commCount (-1) g6 = 0 := counts_of_scan (by decide +kernel)
theorem count_ord10p : commCount 1 g10p = 10 ∧ commCount (-1) g10p = 0 := counts_of_scan (by decide +kernel)
theorem count_ord10m : commCount 1 g10m = 10 ∧ commCount (-1) g10m = 0 := counts_of_scan (by decide +kernel)

/-- Conjugation carries solutions of `[a, b] = s g` to solutions for the conjugate of `g`. -/
theorem comm_ad {K : Type u} [CRing K] {p : Quat K} (hp : p.nrm = 1) (a b : Quat K) :
    Quat.comm (Quat.ad p a) (Quat.ad p b) = Quat.ad p (Quat.comm a b) := by
  have aa : p.conj ⋆ p = Quat.mk' 1 V3.zero := by rw [quat_conj_mul_self, hp]
  have cc : p.conj.conj = p := by qring [p.w, p.x, p.y, p.z]
  have ka : ∀ q : Quat K, p.conj ⋆ (p ⋆ q) = q := fun q => by
    rw [← quat_assoc, aa]; qring [q.w, q.x, q.y, q.z]
  unfold Quat.comm Quat.ad
  rw [quat_conj_mul, quat_conj_mul, quat_conj_mul, quat_conj_mul, cc]
  repeat rw [quat_assoc]
  repeat rw [ka]

/-! ## Exclusion theorems over `Z[φ]` -/

/-- Scaled window inequality: `|a|² = |b|² = 4`, `Re a = Re b = w` and `Re [a, b] = 8 s w` force
`16 - 8 s w ≤ 2 (4 - w²)²`; with `w = 2c` and `s = 1` this is `1 ≤ 2 (1 - c)(1 + c)²` times `1 - c`. -/
theorem window_scaled {K : Type u} [ORing K] {a b : Quat K} {w v : K} (ha : a.nrm = 4)
    (hb : b.nrm = 4) (aw : a.w = w) (bw : b.w = w) (h : (Quat.comm a b).w = v) :
    16 - v ≤ 2 * ((4 - w * w) * (4 - w * w)) := by
  have e1 : dot a.vec a.vec = 4 - w * w := by
    rw [← ha, ← aw]; sring [a.w, a.x, a.y, a.z]
  have e2 : dot b.vec b.vec = 4 - w * w := by
    rw [← hb, ← bw]; sring [b.w, b.x, b.y, b.z]
  have l : nsq (cross a.vec b.vec) = dot a.vec a.vec * dot b.vec b.vec -
      dot a.vec b.vec * dot a.vec b.vec := by
    sring [a.x, a.y, a.z, b.x, b.y, b.z]
  rw [comm_re_hom, ha, hb, l, e1, e2] at h
  refine le_of_diff (nn_mul (.inl (lit_pos 2)) (sq_nn (dot a.vec b.vec))) ?_
  exact lc1 [w, v, dot a.vec b.vec] (-1) h

/-- **Window exclusion.** No icosians (indeed no `a, b` of stored norm `4` over `Z[φ]`) with
`Re = -φ/2` satisfy `[a, b] = +g`, `Re g = -φ/2`; likewise for `Re = -1/2`. -/
theorem window_exclusion {a b : Quat ZPhi} (ha : a.nrm = 4) (hb : b.nrm = 4) :
    (a.w = -ZPhi.phi → b.w = -ZPhi.phi → (Quat.comm a b).w ≠ 8 * -ZPhi.phi) ∧
    (a.w = -1 → b.w = -1 → (Quat.comm a b).w ≠ 8 * -1) := by
  refine ⟨fun aw bw h => ?_, fun aw bw h => ?_⟩ <;>
    exact not_lt_of_le (window_scaled ha hb aw bw h) (by decide +kernel)

/-- **Galois exclusion.** `σ(φ) = 1 - φ` is a ring automorphism, so a solution of `[a, b] = +g` in
the class `Re g = (φ - 1)/2` (order `5+`) would give one in the class `Re g = -φ/2` (order `5-`),
which violates the window. -/
theorem galois_exclusion {a b : Quat ZPhi} (ha : a.nrm = 4) (hb : b.nrm = 4)
    (aw : a.w = ZPhi.phi - 1) (bw : b.w = ZPhi.phi - 1) :
    (Quat.comm a b).w ≠ 8 * (ZPhi.phi - 1) := by
  intro h
  have H := ZPhi.conj_hom
  have n : ∀ {q : Quat ZPhi}, q.nrm = 4 → (q.map ZPhi.conj).nrm = 4 := fun {q} h => by
    rw [← map_qnrm H, h]; decide +kernel
  have v : ∀ {q : Quat ZPhi}, q.w = ZPhi.phi - 1 → (q.map ZPhi.conj).w = -ZPhi.phi := fun {q} h => by
    show ZPhi.conj q.w = _
    rw [h]; decide +kernel
  refine (window_exclusion (n ha) (n hb)).1 (v aw) (v bw) ?_
  rw [← map_comm H]
  show ZPhi.conj (Quat.comm a b).w = _
  rw [h]; decide +kernel

/-- `[-a, -b] = [a, b]`. -/
theorem comm_neg {K : Type u} [CRing K] (a b : Quat K) : Quat.comm a.neg b.neg = Quat.comm a b := by
  qring [a.w, a.x, a.y, a.z, b.w, b.x, b.y, b.z]
/-- **`-I` exclusion.** `[a, b] = -g` in the classes of order `10+`, `10-`, `6` is `[-a, -b] = -g`
in the classes of order `5-`, `5+`, `3`, which the window and its Galois conjugate exclude. -/
theorem minus_one_exclusion {a b : Quat ZPhi} (ha : a.nrm = 4) (hb : b.nrm = 4) :
    (a.w = ZPhi.phi → b.w = ZPhi.phi → (Quat.comm a b).w ≠ 8 * -ZPhi.phi) ∧
    (a.w = 1 - ZPhi.phi → b.w = 1 - ZPhi.phi → (Quat.comm a b).w ≠ 8 * -(1 - ZPhi.phi)) ∧
    (a.w = 1 → b.w = 1 → (Quat.comm a b).w ≠ 8 * -1) := by
  have n : ∀ {q : Quat ZPhi}, q.nrm = 4 → q.neg.nrm = 4 := fun {q} h => by
    rw [← h]; sring [q.w, q.x, q.y, q.z]
  have v : ∀ {q : Quat ZPhi} {x : ZPhi}, q.w = x → q.neg.w = -x := fun {q x} h => congrArg (fun t => -t) h
  have e : -(1 - ZPhi.phi) = ZPhi.phi - 1 := by decide +kernel
  refine ⟨fun aw bw => ?_, fun aw bw => ?_, fun aw bw => ?_⟩ <;> rw [← comm_neg]
  · exact (window_exclusion (n ha) (n hb)).1 (v aw) (v bw)
  · rw [e]; exact galois_exclusion (n ha) (n hb) ((v aw).trans e) ((v bw).trans e)
  · exact (window_exclusion (n ha) (n hb)).2 (v aw) (v bw)

theorem mem_filterL {α : Type} {p : α → Bool} : ∀ {l : List α} {x : α}, x ∈ l → p x = true →
    x ∈ filterL p l
  | y :: l, x, hx, h => by
    show x ∈ cond (p y) (y :: filterL p l) (filterL p l)
    cases hx with
    | head => rw [h]; exact .head _
    | tail _ hx =>
      have ih := mem_filterL hx h
      cases p y with
      | true => exact .tail _ ih
      | false => exact ih
/-- Two elements of order `4` never have a commutator of order `4`. -/
theorem order4_exclusion : ∀ a ∈ icos, ∀ b ∈ icos, a.w = 0 → b.w = 0 → (Quat.comm a b).w ≠ 0 := by
  have h : allL (fun a => allL (fun b => fQ (a ⋆ b) fun p => fQ (b ⋆ a) fun q =>
      cond (zeq (p ⋆ q.conj).w 0) false true) (cls 0)) (cls 0) = true := by decide +kernel
  intro a ha b hb a0 b0 e
  have k := allL_sound (allL_sound h a (mem_filterL ha ((zeq_eq _ _).trans (dec_to a0)))) b
    (mem_filterL hb ((zeq_eq _ _).trans (dec_to b0)))
  rw [fQ_eq, fQ_eq, comm_eq, e] at k
  exact nomatch k
/-- The nine real parts occurring in `2I`. -/
theorem icos_re : ∀ q ∈ icos, q.w = 2 ∨ q.w = -2 ∨ q.w = 0 ∨ q.w = -1 ∨ q.w = -ZPhi.phi ∨
    q.w = ZPhi.phi - 1 ∨ q.w = 1 ∨ q.w = ZPhi.phi ∨ q.w = 1 - ZPhi.phi := by
  have h : allL (fun q : Quat ZPhi => decide (q.w = 2 ∨ q.w = -2 ∨ q.w = 0 ∨ q.w = -1 ∨
    q.w = -ZPhi.phi ∨ q.w = ZPhi.phi - 1 ∨ q.w = 1 ∨ q.w = ZPhi.phi ∨ q.w = 1 - ZPhi.phi)) icos =
    true := by decide +kernel
  exact fun q hq => dec_of (allL_sound h q hq)
/-- **Classification.** If `a, b ∈ 2I` and `g ≠ ±1` have equal real parts and `[a, b] = g`, then `g`
has order `6` or `10`. -/
theorem gate_classes : ∀ a ∈ icos, ∀ b ∈ icos, ∀ g : Quat ZPhi, a.w = b.w → a.w = g.w →
    g.w ≠ 2 → g.w ≠ -2 → Quat.comm a b = g.smul 8 →
    g.w = 1 ∨ g.w = ZPhi.phi ∨ g.w = 1 - ZPhi.phi := by
  intro a ha b hb g ab ga n1 n2 e
  have na := icos_nrm a ha
  have nb := icos_nrm b hb
  have ew : (Quat.comm a b).w = 8 * g.w := congrArg Quat.w e
  have k := icos_re a ha
  have o4 := order4_exclusion a ha b hb
  rw [← ab] at o4
  have x1 := window_exclusion na nb
  have x2 := galois_exclusion na nb
  rw [← ab] at x1 x2
  rw [ga] at k o4 x1 x2
  cases k with
  | inl k => exact absurd k n1
  | inr k => cases k with
    | inl k => exact absurd k n2
    | inr k => cases k with
      | inl k => exact (o4 k k (by rw [ew, k]; decide +kernel)).elim
      | inr k => cases k with
        | inl k => exact (x1.2 k k (by rw [ew, k])).elim
        | inr k => cases k with
          | inl k => exact (x1.1 k k (by rw [ew, k])).elim
          | inr k => cases k with
            | inl k => exact (x2 k k (by rw [ew, k])).elim
            | inr k => exact k

/-! ## Named witnesses -/

/-- `2 P₀ = (-1/φ, 0, 1, φ)`. -/
def P₀ : Quat ZPhi := ⟨⟨1, -1⟩, ⟨0, 0⟩, ⟨1, 0⟩, ⟨0, 1⟩⟩
/-- `2 Q₀ = (1, 1, -1, 1)`. -/
def Q₀ : Quat ZPhi := ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩⟩
/-- `2 g_a = ((1+√5)/2, (1-√5)/2, 1, 0)`. -/
def gₐ : Quat ZPhi := ⟨⟨0, 1⟩, ⟨1, -1⟩, ⟨1, 0⟩, ⟨0, 0⟩⟩
/-- `2 g_b = (1, -1, 1, 1)`. -/
def g_b : Quat ZPhi := ⟨⟨1, 0⟩, ⟨-1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩⟩
/-- The diagonal Jacobian of the gate `(P, Q)` at `g`, scaled by `2²⁰`. -/
def jac (g P Q : Quat ZPhi) : Mat3 ZPhi :=
  gateS (Quat.ad P g) (Quat.ad Q g) (adMat P) (adMat Q)
/-- `(P, Q)` solves `[P g P⁻¹, Q g Q⁻¹] = g`. -/
def isGate (g P Q : Quat ZPhi) : Bool :=
  decide (Quat.comm (Quat.ad P g) (Quat.ad Q g) = g.smul 2048)

/-- **Order-six witness.** `g = (1,-1,-1,-1)/2`, `P₀ = (-1/φ,0,1,φ)/2`, `Q₀ = (1,1,-1,1)/2` are unit
icosians, `[P₀ g P₀⁻¹, Q₀ g Q₀⁻¹] = g`, and `(T, E, D) = (-1/φ, 0, 0)`, so `S` has characteristic
polynomial `X² (X + 1/φ)`. -/
theorem orderSixAudit : (g6 ∈ icos ∧ P₀ ∈ icos ∧ Q₀ ∈ icos) ∧
    (g6.nrm = 4 ∧ P₀.nrm = 4 ∧ Q₀.nrm = 4) ∧
    Quat.comm (Quat.ad P₀ g6) (Quat.ad Q₀ g6) = g6.smul 2048 ∧
    tr3 (jac g6 P₀ Q₀) = 1048576 * (1 - ZPhi.phi) ∧ e2_3 (jac g6 P₀ Q₀) = 0 ∧
    det3 (jac g6 P₀ Q₀) = 0 ∧ ZPhi.phi * (1 - ZPhi.phi) = -1 := by
  have m : ∀ q : Quat ZPhi, anyL (qeq q) icos = true → q ∈ icos := fun q h => by
    obtain ⟨r, hr, e⟩ := anyL_sound h
    rw [qeq_sound e]; exact hr
  refine ⟨⟨m _ ?_, m _ ?_, m _ ?_⟩, ⟨?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- **`S119` witness.** `τ₀ = ((1+√5)/4, (√5-1)/4, 1/2, 0)` with gauges `g_a, g_b`:
`[g_a τ₀ g_a⁻¹, g_b τ₀ g_b⁻¹] = τ₀`, and the characteristic polynomial of `S` is
`(X - φ)(X² - (√5 - 1) X + 3 - √5)`, stated with `√5 = 2φ - 1`. -/
theorem s119Audit : (g10p ∈ icos ∧ gₐ ∈ icos ∧ g_b ∈ icos) ∧
    (g10p.nrm = 4 ∧ gₐ.nrm = 4 ∧ g_b.nrm = 4) ∧
    Quat.comm (Quat.ad gₐ g10p) (Quat.ad g_b g10p) = g10p.smul 2048 ∧
    (2 * ZPhi.phi - 1) * (2 * ZPhi.phi - 1) = 5 ∧
    (∃ T E D : ZPhi, tr3 (jac g10p gₐ g_b) = 1048576 * T ∧
      e2_3 (jac g10p gₐ g_b) = 1048576 * 1048576 * E ∧
      det3 (jac g10p gₐ g_b) = 1048576 * 1048576 * 1048576 * D ∧
      ∀ X : ZPhi, X * X * X - T * (X * X) + E * X - D =
        (X - ZPhi.phi) * (X * X - ((2 * ZPhi.phi - 1) - 1) * X + (3 - (2 * ZPhi.phi - 1)))) := by
  have m : ∀ q : Quat ZPhi, anyL (qeq q) icos = true → q ∈ icos := fun q h => by
    obtain ⟨r, hr, e⟩ := anyL_sound h
    rw [qeq_sound e]; exact hr
  refine ⟨⟨m _ ?_, m _ ?_, m _ ?_⟩, ⟨?_, ?_, ?_⟩, ?_, ?_, 3 * ZPhi.phi - 2, 6 - 2 * ZPhi.phi,
    2 * ZPhi.phi - 2, ?_, ?_, ?_, fun X => ?_⟩
  case refine_12 => exact lc1 [X, ZPhi.phi] (-(2 * X + 2)) ZPhi.phi_sq
  all_goals decide +kernel

/-! ## Exhaustive gate enumeration -/

/-- Table rows `P`, `P g P̄`, `R_P`, shared by all pairs. -/
inductive Tab where
  | nil
  | cons (P a : Quat ZPhi) (R : Mat3 ZPhi) (t : Tab)
/-- The table of a list. -/
def tab (g : Quat ZPhi) : List (Quat ZPhi) → Tab
  | [] => .nil
  | P :: l => .cons P (Quat.ad P g) (adMat P) (tab g l)
/-- The evaluated table. -/
def tabF {α : Sort u} (g : Quat ZPhi) : List (Quat ZPhi) → (Tab → α) → α
  | [], k => k .nil
  | P :: l, k => fQ (Quat.ad P g) fun a => fM (adMat P) fun R => tabF g l fun t => k (.cons P a R t)
theorem tabF_eq {α : Sort u} (g : Quat ZPhi) : ∀ (l : List (Quat ZPhi)) (k : Tab → α),
    tabF g l k = k (tab g l)
  | [], _ => rfl
  | P :: l, k => by
    show fQ (Quat.ad P g) _ = _
    rw [fQ_eq, fM_eq, tabF_eq g l]; rfl

/-- Property test and target test on a gate, given `a, b, R_P, R_Q`. -/
abbrev Test := Quat ZPhi → Quat ZPhi → Mat3 ZPhi → Mat3 ZPhi → Bool
/-- Inner loop: count gates, count targets, and fail unless the property holds at each gate. -/
def scanIn (g : Quat ZPhi) (q t : Test) (a : Quat ZPhi) (R : Mat3 ZPhi) :
    Tab → Nat → Nat → (Nat → Nat → Bool) → Bool
  | .nil, n, m, k => k n m
  | .cons _ b R' l, n, m, k =>
    cond (fQ (a ⋆ b) fun x => fQ (b ⋆ a) fun y => qeq (x ⋆ y.conj) g)
      (cond (q a b R R') (cond (t a b R R') (scanIn g q t a R l (n + 1) (m + 1) k)
        (scanIn g q t a R l (n + 1) m k)) false)
      (scanIn g q t a R l n m k)
/-- Outer loop. -/
def scanOut (g : Quat ZPhi) (q t : Test) (r : Tab) : Tab → Nat → Nat → (Nat → Nat → Bool) → Bool
  | .nil, n, m, k => k n m
  | .cons _ a R l, n, m, k => scanIn g q t a R r n m fun n m => scanOut g q t r l n m k

/-- A test at the pair `(P, Q)`. -/
def atP (g : Quat ZPhi) (q : Test) (P Q : Quat ZPhi) : Bool :=
  q (Quat.ad P g) (Quat.ad Q g) (adMat P) (adMat Q)
/-- Conjunction. -/
def andB (a b : Bool) : Bool := cond a b false

theorem scanIn_sound (g : Quat ZPhi) (q t : Test) (P : Quat ZPhi) :
    ∀ (l : List (Quat ZPhi)) (n m : Nat) (k : Nat → Nat → Bool),
    scanIn (g.smul 2048) q t (Quat.ad P g) (adMat P) (tab g l) n m k = true →
    k (n + countL (isGate g P) l) (m + countL (fun Q => andB (isGate g P Q) (atP g t P Q)) l) = true ∧
    ∀ Q ∈ l, isGate g P Q = true → atP g q P Q = true
  | [], _, _, _, h => ⟨h, fun _ hQ => nomatch hQ⟩
  | Q :: l, n, m, k, h => by
    have h : cond (fQ (Quat.ad P g ⋆ Quat.ad Q g) fun x => fQ (Quat.ad Q g ⋆ Quat.ad P g) fun y =>
        qeq (x ⋆ y.conj) (g.smul 2048))
      (cond (atP g q P Q) (cond (atP g t P Q)
        (scanIn (g.smul 2048) q t (Quat.ad P g) (adMat P) (tab g l) (n + 1) (m + 1) k)
        (scanIn (g.smul 2048) q t (Quat.ad P g) (adMat P) (tab g l) (n + 1) m k)) false)
      (scanIn (g.smul 2048) q t (Quat.ad P g) (adMat P) (tab g l) n m k) = true := h
    rw [fQ_eq, fQ_eq, comm_eq, qeq_eq] at h
    have h : cond (isGate g P Q) _ _ = true := h
    show k (n + cond (isGate g P Q) _ _) (m + cond (andB (isGate g P Q) (atP g t P Q)) _ _) = true ∧ _
    cases e : isGate g P Q with
    | false =>
      rw [e] at h
      have ih := scanIn_sound g q t P l _ _ _ h
      refine ⟨ih.1, fun x hx gx => ?_⟩
      cases hx with
      | head => rw [e] at gx; exact nomatch gx
      | tail _ hx => exact ih.2 x hx gx
    | true =>
      rw [e] at h
      have h := cond_true h
      have fin : ∀ {n' m' : Nat}, (∀ Q ∈ l, isGate g P Q = true → atP g q P Q = true) →
          k n' m' = true → k n' m' = true ∧ ∀ x ∈ Q :: l, isGate g P x = true → atP g q P x = true :=
        fun ih hk => ⟨hk, fun x hx gx => by
          cases hx with
          | head => exact h.1
          | tail _ hx => exact ih x hx gx⟩
      cases et : atP g t P Q with
      | true =>
        have h2 := h.2
        rw [et] at h2
        have ih := scanIn_sound g q t P l _ _ _ h2
        rw [Nat.succ_add, Nat.succ_add] at ih
        exact fin ih.2 ih.1
      | false =>
        have h2 := h.2
        rw [et] at h2
        have ih := scanIn_sound g q t P l _ _ _ h2
        rw [Nat.succ_add] at ih
        exact fin ih.2 ih.1

theorem scanOut_sound (g : Quat ZPhi) (q t : Test) (r : List (Quat ZPhi)) :
    ∀ (l : List (Quat ZPhi)) (n m : Nat) (k : Nat → Nat → Bool),
    scanOut (g.smul 2048) q t (tab g r) (tab g l) n m k = true →
    k (n + countPairs (isGate g) l r)
      (m + countPairs (fun P Q => andB (isGate g P Q) (atP g t P Q)) l r) = true ∧
    ∀ P ∈ l, ∀ Q ∈ r, isGate g P Q = true → atP g q P Q = true
  | [], _, _, _, h => ⟨h, fun _ hQ => nomatch hQ⟩
  | P :: l, n, m, k, h => by
    have i := scanIn_sound g q t P r n m _ h
    have o := scanOut_sound g q t r l _ _ _ i.1
    rw [Nat.add_assoc, Nat.add_assoc] at o
    refine ⟨o.1, fun x hx => ?_⟩
    cases hx with
    | head => exact i.2
    | tail _ hx => exact o.2 x hx

/-- One kernel pass certifies: `n` gates, `m` of them on target, and the property at every gate. -/
theorem scan_sound {g : Quat ZPhi} {q t : Test} {n m : Nat}
    (h : tabF g icos (fun T => fQ (g.smul 2048) fun g' => scanOut g' q t T T 0 0 fun x y =>
      cond (Nat.beq x n) (Nat.beq y m) false) = true) :
    countPairs (isGate g) icos icos = n ∧
    countPairs (fun P Q => andB (isGate g P Q) (atP g t P Q)) icos icos = m ∧
    ∀ P ∈ icos, ∀ Q ∈ icos, isGate g P Q = true → atP g q P Q = true := by
  rw [tabF_eq, fQ_eq] at h
  have s := scanOut_sound g q t icos icos _ _ _ h
  have k := cond_true s.1
  rw [Nat.zero_add, Nat.zero_add] at k
  exact ⟨Nat.eq_of_beq_eq_true k.1, Nat.eq_of_beq_eq_true k.2, s.2⟩

theorem countL_congr {α : Type} {p q : α → Bool} (h : ∀ x, p x = q x) :
    ∀ l : List α, countL p l = countL q l
  | [] => rfl
  | x :: l => by
    show cond (p x) (countL p l + 1) (countL p l) = cond (q x) (countL q l + 1) (countL q l)
    rw [h, countL_congr h l]
theorem countPairs_congr {α β : Type} {p q : α → β → Bool} (h : ∀ x y, p x y = q x y) (r : List β) :
    ∀ l : List α, countPairs p l r = countPairs q l r
  | [] => rfl
  | x :: l => by
    show countL (p x) r + countPairs p l r = countL (q x) r + countPairs q l r
    rw [countL_congr (h x), countPairs_congr h r l]
theorem atP_fM (g : Quat ZPhi) (F : Quat ZPhi → Quat ZPhi → Mat3 ZPhi → Mat3 ZPhi → Mat3 ZPhi)
    (f : Mat3 ZPhi → Bool) (P Q : Quat ZPhi) : atP g (fun a b R R' => fM (F a b R R') f) P Q =
      f (F (Quat.ad P g) (Quat.ad Q g) (adMat P) (adMat Q)) := fM_eq _ _

/-- `(T, E, D) = 2^(20 i) (-1/φ, 0, 0)`: the characteristic polynomial is `X² (X + 1/φ)`. -/
def onTarget (S : Mat3 ZPhi) : Bool :=
  cond (zeq (tr3 S) ⟨1048576, -1048576⟩) (cond (zeq (e2_3 S) 0) (zeq (det3 S) 0) false) false
theorem onTarget_iff (S : Mat3 ZPhi) : onTarget S = true ↔
    tr3 S = 1048576 * (1 - ZPhi.phi) ∧ e2_3 S = 0 ∧ det3 S = 0 := by
  have e : (1048576 * (1 - ZPhi.phi) : ZPhi) = ⟨1048576, -1048576⟩ := by decide +kernel
  rw [e]
  constructor
  · intro h
    have k := cond_true h
    have k' := cond_true k.2
    exact ⟨zeq_sound k.1, zeq_sound k'.1, zeq_sound k'.2⟩
  · intro ⟨h1, h2, h3⟩
    unfold onTarget; rw [h1, h2, h3]; decide +kernel
/-- `2⁴⁰`. -/
def two40 : ZPhi := ⟨1099511627776, 0⟩
/-- `D = 0` and `E ∈ {1, -1, √5, -√5}`, scaled by `2⁶⁰`, `2⁴⁰`; `√5 = 2φ - 1`. -/
def unitE (U : Mat3 ZPhi) : Bool :=
  cond (zeq (det3 U) 0) (fZ (e2_3 U) fun e => cond (zeq e ⟨1099511627776, 0⟩) true
    (cond (zeq e ⟨-1099511627776, 0⟩) true (cond (zeq e ⟨-1099511627776, 2199023255552⟩) true
      (zeq e ⟨1099511627776, -2199023255552⟩)))) false
theorem unitE_sound {U : Mat3 ZPhi} (h : unitE U = true) : det3 U = 0 ∧
    (e2_3 U = two40 * 1 ∨ e2_3 U = two40 * -1 ∨ e2_3 U = two40 * (2 * ZPhi.phi - 1) ∨
      e2_3 U = two40 * -(2 * ZPhi.phi - 1)) := by
  have k := cond_true h
  have k2 := k.2
  rw [fZ_eq] at k2
  refine ⟨zeq_sound k.1, ?_⟩
  have v1 : two40 * 1 = ⟨1099511627776, 0⟩ := by decide +kernel
  have v2 : two40 * -1 = ⟨-1099511627776, 0⟩ := by decide +kernel
  have v3 : two40 * (2 * ZPhi.phi - 1) = ⟨-1099511627776, 2199023255552⟩ := by decide +kernel
  have v4 : two40 * -(2 * ZPhi.phi - 1) = ⟨1099511627776, -2199023255552⟩ := by decide +kernel
  rw [v1, v2, v3, v4]
  cases e1 : zeq (e2_3 U) ⟨1099511627776, 0⟩ with
  | true => exact .inl (zeq_sound e1)
  | false => rw [e1] at k2; cases e2 : zeq (e2_3 U) ⟨-1099511627776, 0⟩ with
    | true => exact .inr (.inl (zeq_sound e2))
    | false => rw [e2] at k2; cases e3 : zeq (e2_3 U) ⟨-1099511627776, 2199023255552⟩ with
      | true => exact .inr (.inr (.inl (zeq_sound e3)))
      | false => rw [e3] at k2; exact .inr (.inr (.inr (zeq_sound k2)))
/-- Violation of a Schur-Cohn inequality at radius `129/100`, over `Z[φ]`, with `T, E, D` cleared by
`(100 · 2²⁰)ⁱ`; the radius becomes `R = 129 · 2²⁰`. -/
def rejB (S : Mat3 ZPhi) : Bool :=
  fZ (100 * tr3 S) fun T => fZ (10000 * e2_3 S) fun E => fZ (1000000 * det3 S) fun D =>
  fZ ⟨135266304, 0⟩ fun r => fZ (r * r) fun r2 => fZ (r2 * r) fun r3 =>
  cond (decide (r3 < D)) true (cond (decide (D < -r3)) true
    (fZ (r3 + E * r) fun x => fZ (T * r2 + D) fun y => cond (decide (x < y)) true
      (cond (decide (y < -x)) true
        (decide (r2 * r * r * r * r < E * (r2 * r * r) + D * D - T * D * r2)))))
theorem rejB_sound {S : Mat3 ZPhi} (h : rejB S = true) :
    SchurReject (135266304 : ZPhi) (100 * tr3 S) (10000 * e2_3 S) (1000000 * det3 S) := by
  unfold rejB at h
  rw [fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq, fZ_eq] at h
  unfold SchurReject
  revert h
  show cond (decide ((135266304 * 135266304 * 135266304 : ZPhi) < _)) _ _ = true → _
  generalize 100 * tr3 S = T
  generalize 10000 * e2_3 S = E
  generalize 1000000 * det3 S = D
  show cond (decide ((135266304 * 135266304 * 135266304 : ZPhi) < D)) true
    (cond (decide (D < -(135266304 * 135266304 * 135266304 : ZPhi))) true
      (cond (decide ((135266304 * 135266304 * 135266304 : ZPhi) + E * 135266304 <
          T * (135266304 * 135266304) + D)) true
        (cond (decide (T * (135266304 * 135266304) + D <
            -((135266304 * 135266304 * 135266304 : ZPhi) + E * 135266304))) true
          (decide ((135266304 * 135266304 * 135266304 * 135266304 * 135266304 * 135266304 : ZPhi) <
            E * (135266304 * 135266304 * 135266304 * 135266304) + D * D -
              T * D * (135266304 * 135266304)))))) = true → _
  intro h
  have c : ∀ {p : Prop} [Decidable p] {b : Bool}, cond (decide p) true b = true → p ∨ b = true :=
    fun {p _ b} h => by
      cases e : decide p with
      | true => exact .inl (dec_of e)
      | false => rw [e] at h; exact .inr h
  exact (c h).elim (fun h => .inl (.inl h)) fun h => (c h).elim (fun h => .inl (.inr h)) fun h =>
    (c h).elim (fun h => .inr (.inl (.inl h))) fun h => (c h).elim (fun h => .inr (.inl (.inr h)))
      fun h => .inr (.inr (dec_of h))

/-- **Order six (`C6`), all `216` gates.** Exactly `12` have characteristic polynomial
`X² (X + 1/φ)`, and at every gate `det U = det V = 0` and `E(U), E(V) ∈ {±1, ±√5}`. -/
theorem order6_enumeration : countPairs (isGate g6) icos icos = 216 ∧
    countPairs (fun P Q => andB (isGate g6 P Q) (onTarget (jac g6 P Q))) icos icos = 12 ∧
    ∀ P ∈ icos, ∀ Q ∈ icos, isGate g6 P Q = true →
      unitE (gateU (Quat.ad P g6) (Quat.ad Q g6) (adMat P)) = true ∧
      unitE (gateV (Quat.ad P g6) (Quat.ad Q g6) (adMat Q)) = true := by
  have s := scan_sound (g := g6) (n := 216) (m := 12)
    (q := fun a b R R' => cond (fM (gateU a b R) unitE) (fM (gateV a b R') unitE) false)
    (t := fun a b R R' => fM (gateS a b R R') onTarget) (by decide +kernel)
  refine ⟨s.1, Eq.trans ?_ s.2.1, fun P hP Q hQ h => ?_⟩
  · exact countPairs_congr (fun P Q => by rw [atP_fM]; rfl) _ _
  · have k := cond_true (s.2.2 P hP Q hQ h)
    exact ⟨(fM_eq _ _).symm.trans k.1, (fM_eq _ _).symm.trans k.2⟩

/-- **`C10+`, all `1000` gates** violate a Schur-Cohn inequality at radius `129/100`. -/
theorem order10p_enumeration : countPairs (isGate g10p) icos icos = 1000 ∧
    ∀ P ∈ icos, ∀ Q ∈ icos, isGate g10p P Q = true → rejB (jac g10p P Q) = true := by
  have s := scan_sound (g := g10p) (n := 1000) (m := 0)
    (q := fun a b R R' => fM (gateS a b R R') rejB) (t := fun _ _ _ _ => false) (by decide +kernel)
  refine ⟨s.1, fun P hP Q hQ h => ?_⟩
  have k := s.2.2 P hP Q hQ h
  rw [atP_fM] at k; exact k

/-- **`C10-`, all `1000` gates**: exactly `20` have characteristic polynomial `X² (X + 1/φ)`. -/
theorem order10m_enumeration : countPairs (isGate g10m) icos icos = 1000 ∧
    countPairs (fun P Q => andB (isGate g10m P Q) (onTarget (jac g10m P Q))) icos icos = 20 := by
  have s := scan_sound (g := g10m) (n := 1000) (m := 20) (q := fun _ _ _ _ => true)
    (t := fun a b R R' => fM (gateS a b R R') onTarget) (by decide +kernel)
  refine ⟨s.1, Eq.trans ?_ s.2.1⟩
  exact countPairs_congr (fun P Q => by rw [atP_fM]; rfl) _ _

/-! ## Transport to unit quaternions and rotations over an ordered ring with `φ` and `1/2` -/

section Real
variable {K : Type u}
/-- The unit quaternion stored as `q`: evaluate `φ` at `p` and divide by `2` (`h = 1/2`). -/
def unitQ [CRing K] (h p : K) (q : Quat ZPhi) : Quat K := (q.map (ZPhi.ev p)).smul h

theorem RootsInDisk.scale [ORing K] {ρ T E D c : K} (h : RootsInDisk ρ T E D) :
    RootsInDisk (c * ρ) (c * T) (c * c * E) (c * c * c * D) := by
  have sq : ∀ x : K, x ≤ ρ * ρ → c * c * x ≤ c * ρ * (c * ρ) := fun x hx =>
    le_of_diff (nn_mul (sq_nn c) (sub_nonneg hx)) (ring_eq [c, ρ, x])
  have e : ∀ x y : K, c * x * (c * x) + c * y * (c * y) = c * c * (x * x + y * y) := fun x y =>
    ring_eq [c, x, y]
  have e1 : ∀ x : K, c * x * (c * x) = c * c * (x * x) := fun x => ring_eq [c, x]
  cases h with
  | real r1 r2 r3 h1 h2 h3 hT hE hD =>
    refine .real (c * r1) (c * r2) (c * r3) (e1 r1 ▸ sq _ h1) (e1 r2 ▸ sq _ h2) (e1 r3 ▸ sq _ h3)
      ?_ ?_ ?_
    · rw [hT]; exact ring_eq [c, r1, r2, r3]
    · rw [hE]; exact ring_eq [c, r1, r2, r3]
    · rw [hD]; exact ring_eq [c, r1, r2, r3]
  | pair r a b h1 h2 hT hE hD =>
    refine .pair (c * r) (c * a) (c * b) (e1 r ▸ sq _ h1) (e a b ▸ sq _ h2) ?_ ?_ ?_
    · rw [hT]; exact ring_eq [c, r, a, b]
    · rw [hE]; exact ring_eq [c, r, a, b]
    · rw [hD]; exact ring_eq [c, r, a, b]
theorem RootsInDisk.mono [ORing K] {ρ σ T E D : K} (h0 : 0 ≤ ρ) (hs : ρ ≤ σ)
    (h : RootsInDisk ρ T E D) : RootsInDisk σ T E D := by
  have k : ρ * ρ ≤ σ * σ := le_of_diff (nn_mul (sub_nonneg hs) (nn_add (sub_nonneg hs)
    (nn_mul (.inl (lit_pos 2)) h0))) (ring_eq [ρ, σ])
  cases h with
  | real r1 r2 r3 h1 h2 h3 hT hE hD =>
    exact .real r1 r2 r3 (le_trans h1 k) (le_trans h2 k) (le_trans h3 k) hT hE hD
  | pair r a b h1 h2 hT hE hD => exact .pair r a b (le_trans h1 k) (le_trans h2 k) hT hE hD

theorem inv_smul3 [CRing K] (c : K) (A : Mat3 K) : tr3 (A.smul c) = c * tr3 A ∧
    e2_3 (A.smul c) = c * c * e2_3 A ∧ det3 (A.smul c) = c * c * c * det3 A := by
  refine ⟨?_, ?_, ?_⟩ <;>
    sring [c, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33]
theorem ad_smul [CRing K] (h : K) (x y : Quat K) :
    Quat.ad (x.smul h) (y.smul h) = (Quat.ad x y).smul (h * h * h) := by
  qring [h, x.w, x.x, x.y, x.z, y.w, y.x, y.y, y.z]

section Ring
variable [CRing K] {h p : K} (hh : 2 * h = 1) (hp : p * p = p + 1)
include hh hp
theorem unitQ_nrm {q : Quat ZPhi} (hq : q.nrm = 4) : (unitQ h p q).nrm = 1 := by
  have H := ZPhi.ev_hom hp
  have e := congrArg (ZPhi.ev p) hq
  rw [map_qnrm H, map_lit H] at e
  unfold unitQ
  revert e
  generalize q.map (ZPhi.ev p) = x
  intro e
  have s : (x.smul h).nrm = h * h * x.nrm := by sring [h, x.w, x.x, x.y, x.z]
  rw [s, e]; exact lc1 [h] (2 * h + 1) hh
theorem unitQ_ad (P g : Quat ZPhi) :
    (Quat.ad (unitQ h p P) (unitQ h p g)).smul 8 = (Quat.ad P g).map (ZPhi.ev p) := by
  rw [map_ad (ZPhi.ev_hom hp)]
  unfold unitQ
  rw [ad_smul]
  generalize Quat.ad (P.map (ZPhi.ev p)) (g.map (ZPhi.ev p)) = x
  have k : 8 * (h * h * h) = 1 := lc1 [h] (4 * h * h + 2 * h + 1) hh
  have s : (x.smul (h * h * h)).smul 8 = x.smul (8 * (h * h * h)) := by
    qring [h, x.w, x.x, x.y, x.z]
  rw [s, k]; qring [x.w, x.x, x.y, x.z]
theorem unitQ_adMat (P : Quat ZPhi) :
    (adMat (unitQ h p P)).smul 4 = (adMat P).map (ZPhi.ev p) := by
  rw [map_adMat (ZPhi.ev_hom hp)]
  unfold unitQ
  rw [adMat_smul]
  generalize adMat (P.map (ZPhi.ev p)) = x
  have k : 4 * (h * h) = 1 := lc1 [h] (2 * h + 1) hh
  have s : (x.smul (h * h)).smul 4 = x.smul (4 * (h * h)) := by
    mring [h, x.a11, x.a12, x.a13, x.a21, x.a22, x.a23, x.a31, x.a32, x.a33]
  rw [s, k, one_smul3]
/-- The Jacobians of the unit-quaternion gate, cleared by `2²⁰`, are the stored ones. -/
theorem unitQ_jac (g P Q : Quat ZPhi) :
    (gateU (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (adMat (unitQ h p P))).smul 1048576 =
      (gateU (Quat.ad P g) (Quat.ad Q g) (adMat P)).map (ZPhi.ev p) ∧
    (gateV (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (adMat (unitQ h p Q))).smul 1048576 =
      (gateV (Quat.ad P g) (Quat.ad Q g) (adMat Q)).map (ZPhi.ev p) ∧
    (gateS (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (adMat (unitQ h p P)) (adMat (unitQ h p Q))).smul 1048576 = (jac g P Q).map (ZPhi.ev p) := by
  have H := ZPhi.ev_hom hp
  have k : (8 * 8 * 8 * 8 * (8 * 8) * 4 : K) = 1048576 := ring_eq []
  have u : (gateU (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (adMat (unitQ h p P))).smul 1048576 =
      (gateU (Quat.ad P g) (Quat.ad Q g) (adMat P)).map (ZPhi.ev p) := by
    rw [map_gateU H, ← unitQ_ad hh hp, ← unitQ_ad hh hp, ← unitQ_adMat hh hp,
      (gateUV_smul _ _ _ _ _).1, k]
  have v : (gateV (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (adMat (unitQ h p Q))).smul 1048576 =
      (gateV (Quat.ad P g) (Quat.ad Q g) (adMat Q)).map (ZPhi.ev p) := by
    rw [map_gateV H, ← unitQ_ad hh hp, ← unitQ_ad hh hp, ← unitQ_adMat hh hp,
      (gateUV_smul _ _ _ _ _).2, k]
  refine ⟨u, v, ?_⟩
  have s : ∀ (c : K) (A B : Mat3 K), (A.add B).smul c = (A.smul c).add (B.smul c) := fun c A B => by
    mring [c, A.a11, A.a12, A.a13, A.a21, A.a22, A.a23, A.a31, A.a32, A.a33,
      B.a11, B.a12, B.a13, B.a21, B.a22, B.a23, B.a31, B.a32, B.a33]
  unfold jac gateS
  rw [s, u, v, map_add3 H]
end Ring

variable [ORing K] {h p : K} (hh : 2 * h = 1) (hp : p * p = p + 1)
include hh hp
/-- Every enumerated pair is a commutator gate in the sense of `IsGate`. -/
theorem isGate_unitQ {g P Q : Quat ZPhi} (hg : g.nrm = 4) (hP : P.nrm = 4) (hQ : Q.nrm = 4)
    (hy : g.y * g.y = 1) (hc : isGate g P Q = true) :
    IsGate (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
      (unitQ h p g) (adMat (unitQ h p P)) (adMat (unitQ h p Q)) := by
  have H := ZPhi.ev_hom hp
  refine IsGate.of_quat (unitQ_nrm hh hp hP) (unitQ_nrm hh hp hQ) (unitQ_nrm hh hp hg) ?_ ?_
  · have e := congrArg (Quat.map (ZPhi.ev p)) (dec_of hc)
    rw [map_comm H, map_qsmul H, map_lit H, ← unitQ_ad hh hp, ← unitQ_ad hh hp, comm_smul] at e
    refine qsmul_cancel (c := 8 * 8 * (8 * 8)) (ne_of_pos (pos_mul (pos_mul (lit_pos 8) (lit_pos 8))
      (pos_mul (lit_pos 8) (lit_pos 8)))) (e.trans ?_)
    unfold unitQ
    generalize g.map (ZPhi.ev p) = x
    have k : (8 * 8 * (8 * 8)) * h = 2048 := lc1 [h] 2048 hh
    have s : (x.smul h).smul (8 * 8 * (8 * 8)) = x.smul (8 * 8 * (8 * 8) * h) := by
      qring [h, x.w, x.x, x.y, x.z]
    rw [s, k]
  · intro e
    have e1 : h * ZPhi.ev p g.y = 0 := congrArg V3.y e
    have e2 := congrArg (ZPhi.ev p) hy
    rw [H.mul, map_lit H] at e2
    revert e1 e2
    generalize ZPhi.ev p g.y = y
    intro e1 e2
    exact ne_of_pos (K := K) one_pos (lc3 [h, y] (2 * y) e1 (-(y * y)) hh (-1) e2)

/-- **`C10+` over the reals (any ordered ring with `φ`, `1/2`).** At each of the `1000` gates the
diagonal Jacobian `S` has an eigenvalue of modulus greater than `129/100`: its characteristic
polynomial does not have all roots in any disk of radius `ρ ≤ 129/100`. -/
theorem order10p_unstable (h0 : 0 < p) {P Q : Quat ZPhi} (hP : P ∈ icos) (hQ : Q ∈ icos)
    (hc : isGate g10p P Q = true) :
    ∃ S : Mat3 K, S = gateS (Quat.ad (unitQ h p P) (unitQ h p g10p))
        (Quat.ad (unitQ h p Q) (unitQ h p g10p)) (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
      IsGate (Quat.ad (unitQ h p P) (unitQ h p g10p)) (Quat.ad (unitQ h p Q) (unitQ h p g10p))
        (unitQ h p g10p) (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
      ∀ ρ : K, 0 ≤ ρ → 100 * ρ ≤ 129 → ¬ RootsInDisk ρ (tr3 S) (e2_3 S) (det3 S) := by
  have H := ZPhi.ev_hom hp
  refine ⟨_, rfl, isGate_unitQ hh hp (by decide +kernel) (icos_nrm P hP) (icos_nrm Q hQ)
    (by decide +kernel) hc, fun ρ hρ hle hr => ?_⟩
  have j := (unitQ_jac hh hp g10p P Q).2.2
  have r := rejB_sound (order10p_enumeration.2 P hP Q hQ hc)
  revert j r hr
  generalize jac g10p P Q = J
  generalize gateS (Quat.ad (unitQ h p P) (unitQ h p g10p))
        (Quat.ad (unitQ h p Q) (unitQ h p g10p)) (adMat (unitQ h p P)) (adMat (unitQ h p Q)) = S
  intro hr j r
  have i := inv_smul3 1048576 S
  rw [j, ← map_tr3 H, ← map_e2_3 H, ← map_det3 H] at i
  have hr2 := (hr.scale (c := 104857600)).mono (nn_mul (.inl (lit_pos 104857600)) hρ)
    (show 104857600 * ρ ≤ 135266304 from le_of_diff (nn_mul (.inl (lit_pos 1048576)) (sub_nonneg hle))
      (ring_eq [ρ]))
  have L : ∀ {x y : ZPhi}, x < y → ZPhi.ev p x < ZPhi.ev p y := fun {x y} l => by
    have k := ZPhi.ev_pos hp h0 (sub_pos l)
    rw [H.sub] at k; exact lt_of_sub_pos k
  have eT : 104857600 * tr3 S = ZPhi.ev p (100 * tr3 J) := by
    rw [H.mul, map_lit H, i.1]; generalize tr3 S = x; exact ring_eq [x]
  have eE : 104857600 * 104857600 * e2_3 S = ZPhi.ev p (10000 * e2_3 J) := by
    rw [H.mul, map_lit H, i.2.1]; generalize e2_3 S = x; exact ring_eq [x]
  have eD : 104857600 * 104857600 * 104857600 * det3 S = ZPhi.ev p (1000000 * det3 J) := by
    rw [H.mul, map_lit H, i.2.2]; generalize det3 S = x; exact ring_eq [x]
  rw [eT, eE, eD] at hr2
  refine schurReject_sound (.inl (lit_pos 135266304)) ?_ hr2
  revert r
  generalize 100 * tr3 J = T
  generalize 10000 * e2_3 J = E
  generalize 1000000 * det3 J = D
  intro r
  have lr : ZPhi.ev p 135266304 = 135266304 := H.nat 135266304
  cases r with
  | inl r => cases r with
    | inl r => have k := L r; rw [H.mul, H.mul, lr] at k; exact .inl (.inl k)
    | inr r => have k := L r; rw [H.neg, H.mul, H.mul, lr] at k; exact .inl (.inr k)
  | inr r => cases r with
    | inl r => cases r with
      | inl r =>
        have k := L r
        rw [H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, lr] at k; exact .inr (.inl (.inl k))
      | inr r =>
        have k := L r
        rw [H.neg, H.add, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, lr] at k
        exact .inr (.inl (.inr k))
    | inr r =>
      have k := L r
      rw [H.sub, H.add, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul, H.mul,
        H.mul, H.mul, lr] at k
      exact .inr (.inr k)

/-- **Order six over the reals.** At each of the `216` gates `U` and `V` have spectral radius at
least `1`: no disk of radius `r < 1` contains all roots of either characteristic polynomial. -/
theorem order6_letters_not_contracting (h0 : 0 < p) {P Q : Quat ZPhi} (hP : P ∈ icos) (hQ : Q ∈ icos)
    (hc : isGate g6 P Q = true) :
    ∃ U V : Mat3 K,
      U = gateU (Quat.ad (unitQ h p P) (unitQ h p g6)) (Quat.ad (unitQ h p Q) (unitQ h p g6))
        (adMat (unitQ h p P)) ∧
      V = gateV (Quat.ad (unitQ h p P) (unitQ h p g6)) (Quat.ad (unitQ h p Q) (unitQ h p g6))
        (adMat (unitQ h p Q)) ∧
      IsGate (Quat.ad (unitQ h p P) (unitQ h p g6)) (Quat.ad (unitQ h p Q) (unitQ h p g6))
        (unitQ h p g6) (adMat (unitQ h p P)) (adMat (unitQ h p Q)) ∧
      ∀ r : K, 0 ≤ r → r < 1 → ¬ RootsInDisk r (tr3 U) (e2_3 U) (det3 U) ∧
        ¬ RootsInDisk r (tr3 V) (e2_3 V) (det3 V) := by
  have H := ZPhi.ev_hom hp
  have j := unitQ_jac hh hp g6 P Q
  have r := order6_enumeration.2.2 P hP Q hQ hc
  have h1 : 0 < p * (p - 1) := pos_of_eq one_pos (lc1 [p] 1 hp)
  have h2 : 0 < p - 1 := pos_of_mul_pos h0 h1
  have go : ∀ {A : Mat3 K} {A' : Mat3 ZPhi}, A.smul 1048576 = A'.map (ZPhi.ev p) → unitE A' = true →
      ∀ r : K, 0 ≤ r → r < 1 → ¬ RootsInDisk r (tr3 A) (e2_3 A) (det3 A) :=
    fun {A A'} j u r r0 r1 hr => by
      have i := inv_smul3 1048576 A
      rw [j, ← map_tr3 H, ← map_e2_3 H, ← map_det3 H] at i
      have s := unitE_sound u
      have d0 : det3 A = 0 := by
        have k := i.2.2
        rw [s.1, map_lit H] at k
        refine cancel (c := 1048576 * 1048576 * 1048576) (ne_of_pos (pos_mul (pos_mul
          (lit_pos 1048576) (lit_pos 1048576)) (lit_pos 1048576))) (k.symm.trans (ring_eq []))
      have t40 : ZPhi.ev p two40 = 1048576 * 1048576 := by
        show CSemi.nat 1099511627776 + CSemi.nat 0 * p = _
        exact ring_eq [p]
      have c40 : (1048576 * 1048576 : K) ≠ 0 := ne_of_pos (pos_mul (lit_pos 1048576) (lit_pos 1048576))
      have ev1 : ∀ {z : ZPhi}, e2_3 A' = two40 * z → e2_3 A = ZPhi.ev p z := fun {z} e => by
        have k := i.2.1
        rw [e, H.mul, t40] at k
        exact cancel c40 k.symm
      have l1 : ZPhi.ev p 1 = 1 := H.nat 1
      have s5 : ZPhi.ev p (2 * ZPhi.phi - 1) = 2 * p - 1 := by
        rw [H.sub, H.mul, ZPhi.ev_phi, map_lit H, map_lit H]
      rw [d0] at hr
      refine rank2_product_bound r0 r1 ?_ hr
      cases s.2 with
      | inl e => refine .inl (.inr ?_); rw [ev1 e, l1]; exact ring_eq []
      | inr e => cases e with
        | inl e => refine .inr (.inr ?_); rw [ev1 e, H.neg, l1]; exact ring_eq []
        | inr e => cases e with
          | inl e =>
            refine .inl (.inl (lt_of_diff (pos_mul (lit_pos 2) h2) ?_))
            rw [ev1 e, s5]; exact ring_eq [p]
          | inr e =>
            refine .inr (.inl (lt_of_diff (pos_mul (lit_pos 2) h2) ?_))
            rw [ev1 e, H.neg, s5]; exact ring_eq [p]
  exact ⟨_, _, rfl, rfl, isGate_unitQ hh hp (by decide +kernel) (icos_nrm P hP) (icos_nrm Q hQ)
    (by decide +kernel) hc, fun ρ h1 h2 => ⟨go j.1 r.1 ρ h1 h2, go j.2.1 r.2 ρ h1 h2⟩⟩

/-- At an on-target gate the characteristic polynomial of `S` is exactly `X² (X + 1/φ)`, with
`1/φ = p - 1`; in particular `S` contracts at the rate `1/φ < 1`. -/
theorem onTarget_charpoly {g P Q : Quat ZPhi} (ht : onTarget (jac g P Q) = true) (X : K) :
    det3 ((Mat3.one.smul X).sub (gateS (Quat.ad (unitQ h p P) (unitQ h p g))
      (Quat.ad (unitQ h p Q) (unitQ h p g)) (adMat (unitQ h p P)) (adMat (unitQ h p Q)))) =
      X * X * (X + (p - 1)) ∧ p * (p - 1) = 1 := by
  refine ⟨?_, lc1 [p] 1 hp⟩
  have H := ZPhi.ev_hom hp
  have j := (unitQ_jac hh hp g P Q).2.2
  have t := (onTarget_iff _).1 ht
  revert j t
  generalize jac g P Q = J
  generalize gateS (Quat.ad (unitQ h p P) (unitQ h p g)) (Quat.ad (unitQ h p Q) (unitQ h p g))
    (adMat (unitQ h p P)) (adMat (unitQ h p Q)) = S
  intro j t
  have i := inv_smul3 1048576 S
  rw [j, ← map_tr3 H, ← map_e2_3 H, ← map_det3 H, t.1, t.2.1, t.2.2, H.mul, H.sub, ZPhi.ev_phi,
    map_lit H, map_lit H, map_lit H] at i
  have n : (1048576 : K) ≠ 0 := ne_of_pos (lit_pos 1048576)
  have n2 : (1048576 * 1048576 : K) ≠ 0 := ne_of_pos (pos_mul (lit_pos 1048576) (lit_pos 1048576))
  have eT : tr3 S = 1 - p := (cancel n i.1).symm
  have eE : e2_3 S = 0 := cancel n2 (i.2.1.symm.trans (ring_eq []))
  have eD : det3 S = 0 := cancel (c := 1048576 * 1048576 * 1048576)
    (ne_of_pos (pos_mul (pos_mul (lit_pos 1048576) (lit_pos 1048576)) (lit_pos 1048576)))
    (i.2.2.symm.trans (ring_eq []))
  rw [charpoly3, eT, eE, eD]; exact ring_eq [X, p]
end Real

end SpinorBarrington
