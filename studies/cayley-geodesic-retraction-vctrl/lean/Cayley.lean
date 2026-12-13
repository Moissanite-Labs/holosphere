prelude
import Init.Data.Int.Basic
import Init.Tactics
import Init.RCases
import Init.NotationExtra

/- Integer laws from differences of naturals. Keeping only the small Init
   imports also lets the fresh checker replay the entire dependency graph. -/
namespace Cayley
open Nat Int

abbrev diff := Int.subNatNat

theorem cancel (m n k : Nat) : diff (m+k) (n+k) = diff m n := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change subNatNat (m+k).succ (n+k).succ = _
    unfold subNatNat
    rw [Nat.succ_sub_succ_eq_sub, Nat.succ_sub_succ_eq_sub]
    exact ih

theorem dz (m : Nat) : diff m 0 = ofNat m := by
  unfold diff subNatNat
  rw [Nat.zero_sub]
  rfl

theorem pairInd (P : Nat → Nat → Prop)
    (p : ∀ n, P n 0) (q : ∀ n, P 0 (succ n))
    (step : ∀ m n, P m n → P (succ m) (succ n)) (m n : Nat) : P m n := by
  induction m generalizing n with
  | zero => cases n with
    | zero => exact p 0
    | succ n => exact q n
  | succ m ih => cases n with
    | zero => exact p _
    | succ n => exact step m n (ih n)

theorem dadd (m n k l : Nat) : diff m n + diff k l = diff (m+k) (n+l) := by
  induction m, n using pairInd with
  | step m n ih =>
    rw [Nat.succ_add, Nat.succ_add]
    exact (congrArg (· + diff k l) (cancel m n 1)).trans
      (ih.trans (cancel (m+k) (n+l) 1).symm)
  | p m =>
    induction k, l using pairInd with
    | p k => rw [dz, dz, dz]; rfl
    | q l => rw [dz, Nat.zero_add]; rfl
    | step k l ih =>
      exact (congrArg (diff m 0 + ·) (cancel k l 1)).trans
        (ih.trans (cancel (m+k) (0+l) 1).symm)
  | q m =>
    induction k, l using pairInd with
    | p k => rw [dz, Nat.zero_add]; rfl
    | q l => rw [Nat.succ_add]; rfl
    | step k l ih =>
      exact (congrArg (diff 0 (succ m) + ·) (cancel k l 1)).trans
        (ih.trans (cancel (0+k) (succ m+l) 1).symm)

theorem dneg (m n : Nat) : -diff m n = diff n m := by
  induction m, n using pairInd with
  | p m => rw [dz]; cases m <;> rfl
  | q n => rw [dz]; rfl
  | step m n ih =>
    exact (congrArg Neg.neg (cancel m n 1)).trans (ih.trans (cancel n m 1).symm)

theorem dscale (m k l : Nat) : ofNat m * diff k l = diff (m*k) (m*l) := by
  induction k, l using pairInd with
  | p k => rw [dz, Nat.mul_zero, dz]; rfl
  | q l => rw [Nat.mul_zero]; change -ofNat (m * succ l) = _
           rw [← dz, dneg]
  | step k l ih =>
    rw [Nat.mul_succ, Nat.mul_succ, cancel]
    exact (congrArg (ofNat m * ·) (cancel k l 1)).trans ih

theorem dmul (m n k l : Nat) :
    diff m n * diff k l = diff (m*k + n*l) (m*l + n*k) := by
  induction m, n using pairInd with
  | p m => rw [dz, Nat.zero_mul, Nat.zero_mul, Nat.add_zero, Nat.add_zero, dscale]
  | q n =>
    rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_add, Nat.zero_add]
    induction k, l using pairInd with
    | p k =>
      rw [dz, Nat.mul_zero]
      change -ofNat (succ n * k) = _
      rw [← dz, dneg]
    | q l => rw [Nat.mul_zero, dz]; rfl
    | step k l ih =>
      rw [Nat.mul_succ, Nat.mul_succ, cancel]
      exact (congrArg (diff 0 (succ n) * ·) (cancel k l 1)).trans ih
  | step m n ih =>
    rw [Nat.succ_mul, Nat.succ_mul, Nat.succ_mul, Nat.succ_mul,
      Nat.add_assoc, Nat.add_left_comm k, Nat.add_assoc (m*l), Nat.add_left_comm l,
      Nat.add_comm l k, ← Nat.add_assoc (m*k), ← Nat.add_assoc (m*l), cancel]
    exact (congrArg (· * diff k l) (cancel m n 1)).trans ih

theorem reprInt (x : Int) : ∃ m n, x = diff m n := by
  cases x with
  | ofNat m => exact ⟨m, 0, (dz m).symm⟩
  | negSucc n => exact ⟨0, n+1, rfl⟩

theorem ac (x y : Int) : x+y = y+x := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  obtain ⟨c,d,rfl⟩ := reprInt y
  rw [dadd, dadd, Nat.add_comm a, Nat.add_comm b]

theorem aa (x y z : Int) : x+y+z = x+(y+z) := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  obtain ⟨c,d,rfl⟩ := reprInt y
  obtain ⟨e,f,rfl⟩ := reprInt z
  rw [dadd, dadd, dadd, dadd, Nat.add_assoc, Nat.add_assoc]

theorem mc (x y : Int) : x*y = y*x := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  obtain ⟨c,d,rfl⟩ := reprInt y
  rw [dmul, dmul, Nat.mul_comm a c, Nat.mul_comm b d, Nat.mul_comm a d,
    Nat.mul_comm b c, Nat.add_comm (d*a)]

theorem maNat (a b c : Nat) : a*b*c = a*(b*c) := by
  induction c with
  | zero => rfl
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_add, ih]

theorem ma (x y z : Int) : x*y*z = x*(y*z) := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  obtain ⟨c,d,rfl⟩ := reprInt y
  obtain ⟨e,f,rfl⟩ := reprInt z
  have dist (p q r : Nat) : (p+q)*r = p*r+q*r := by
    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm r, Nat.mul_comm r]
  simp only [-eq_self, dmul, dist, Nat.mul_add, maNat, Nat.add_assoc]
  rw [Nat.add_left_comm (b*(d*e)), Nat.add_left_comm (b*(d*f)),
      Nat.add_comm (b*(d*e)), Nat.add_comm (b*(d*f))]

theorem md (x y z : Int) : x*(y+z) = x*y+x*z := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  obtain ⟨c,d,rfl⟩ := reprInt y
  obtain ⟨e,f,rfl⟩ := reprInt z
  simp only [-eq_self, dadd, dmul, Nat.mul_add, Nat.add_assoc]
  rw [Nat.add_left_comm (a*e), Nat.add_left_comm (a*f)]
theorem az (x : Int) : x+0 = x := by cases x <;> rfl
theorem za (x : Int) : 0+x = x := (ac ..).trans (az x)
theorem mz (x : Int) : x*0 = 0 := by cases x <;> rfl
theorem zm (x : Int) : 0*x = 0 := (mc ..).trans (mz x)
theorem mo (x : Int) : x*1 = x := by
  cases x with
  | ofNat n => exact congrArg ofNat (Nat.mul_one n)
  | negSucc n => exact congrArg negOfNat (Nat.mul_one (n+1))
theorem an (x : Int) : x + -x = 0 := by
  obtain ⟨a,b,rfl⟩ := reprInt x
  rw [dneg, dadd, Nat.add_comm b]
  have h := cancel 0 0 (a+b)
  rw [Nat.zero_add] at h
  exact h
theorem mn (x y : Int) : x*(-y) = -(x*y) := by
  have h : x*y+x*(-y) = 0 := by rw [← md, an, mz]
  calc
    _ = x*(-y)+(x*y + -(x*y)) := by rw [an, az]
    _ = _ := by rw [← aa, ac (x*(-y)), h, za]
theorem dm (x y z : Int) : (x+y)*z = x*z+y*z := by
  rw [mc, md, mc z, mc z]
theorem swap (x y z : Int) : x+(y+z) = y+(x+z) := by rw [← aa, ac x, aa]
theorem mswap (x y z : Int) : x*(y*z) = y*(x*z) := by rw [← ma, mc x, ma]

/- Sparse Horner form. A node represents X_i * p + q. The checker needs
   sound evaluation only. The order of insertion affects speed, not soundness. -/
inductive Poly where
  | num (n : Int)
  | node (i : Nat) (p q : Poly)

abbrev Env := List Int
def get (v : Env) (i : Nat) : Int :=
  match v, i with
  | [], _ => 0
  | a::_, 0 => a
  | _::t, n+1 => get t n

noncomputable section
namespace Poly
def val (v : Env) : Poly → Int
  | num n => n
  | node i p q => get v i * val v p + val v q

def join (i : Nat) (p q : Poly) : Poly :=
  match p with
  | num n => match n with
    | ofNat m => match m with
      | 0 => q
      | succ _ => node i p q
    | negSucc _ => node i p q
  | node _ _ _ => node i p q

theorem joinVal (v : Env) (i : Nat) (p q : Poly) :
    val v (join i p q) = get v i * val v p + val v q := by
  cases p with
  | node => rfl
  | num n => cases n with
    | negSucc _ => rfl
    | ofNat n => cases n with
      | zero => change val v q = get v i * 0 + val v q; rw [mz, za]
      | succ _ => rfl

def plusK (n : Int) : Poly → Poly :=
  Poly.rec (motive := fun _ => Poly) (fun m => num (n+m)) (fun j r _ _ b => node j r b)

theorem plusKVal (v : Env) (n : Int) (q : Poly) :
    val v (plusK n q) = n + val v q := by
  induction q with
  | num => rfl
  | node j r s _ ih => change get v j * val v r + val v (plusK n s) = _; rw [ih, val, swap n]

def merge (i : Nat) (p : Poly) (f g : Poly → Poly) : Poly → Poly :=
  Poly.rec (motive := fun _ => Poly) (fun n => node i p (g (num n)))
    (fun j r s _ b => bif i.beq j then join i (f r) (g s)
      else bif i.ble j then node i p (g (node j r s)) else node j r b)

def plus : Poly → Poly → Poly :=
  Poly.rec (motive := fun _ => Poly → Poly) plusK (fun i p _ => merge i p)

theorem plusVal (v : Env) (p q : Poly) :
    val v (plus p q) = val v p + val v q := by
  induction p generalizing q with
  | num => exact plusKVal ..
  | node i p t hp ht =>
    change val v (merge i p (plus p) (plus t) q) = _
    induction q with
    | num n => change val v (node i p (plus t (num n))) = _; simp only [-eq_self, val, ht, aa]; rfl
    | node j r s _ ih =>
      change val v (bif i.beq j then join i (plus p r) (plus t s)
        else bif i.ble j then node i p (plus t (node j r s))
        else node j r (merge i p (plus p) (plus t) s)) = _
      cases h : i.beq j with
      | true =>
        have e := Nat.eq_of_beq_eq_true h
        subst j
        change val v (join i (plus p r) (plus t s)) = _
        rw [joinVal, hp, ht, md, val, val, aa, aa, swap (get v i * val v r)]
      | false =>
        cases i.ble j with
        | true =>
          change val v (node i p (plus t (node j r s))) = _
          simp only [-eq_self, val, ht, aa]; rfl
        | false =>
          change val v (node j r (merge i p (plus p) (plus t) s)) = _
          simp only [-eq_self, val, ih]; rw [swap (get v j * val v r)]

def scale (n : Int) : Poly → Poly :=
  Poly.rec (motive := fun _ => Poly) (fun m => num (n*m))
    (fun j _ _ a b => join j a b)

theorem scaleVal (v : Env) (n : Int) (q : Poly) :
    val v (scale n q) = n * val v q := by
  induction q with
  | num => rfl
  | node j r s hr hs =>
    change val v (join j (scale n r) (scale n s)) = _
    rw [joinVal, hr, hs, val, md, mswap]

def timesX (i : Nat) : Poly → Poly :=
  Poly.rec (motive := fun _ => Poly) (fun n => join i (num n) (num 0))
    (fun j r s a b => bif i.ble j then node i (node j r s) (num 0) else join j a b)

theorem timesXVal (v : Env) (i : Nat) (q : Poly) :
    val v (timesX i q) = get v i * val v q := by
  induction q with
  | num n => exact (joinVal v i (num n) (num 0)).trans (az _)
  | node j r s hr hs =>
    change val v (bif i.ble j then node i (node j r s) (num 0)
      else join j (timesX i r) (timesX i s)) = _
    cases i.ble j with
    | true => exact az _
    | false =>
      change val v (join j (timesX i r) (timesX i s)) = _
      simp only [-eq_self, joinVal, hr, hs, val, md]; rw [mswap]

def times : Poly → Poly → Poly :=
  Poly.rec (motive := fun _ => Poly → Poly) scale
    (fun i _ _ a b r => plus (timesX i (a r)) (b r))

theorem timesVal (v : Env) (p q : Poly) :
    val v (times p q) = val v p * val v q := by
  induction p with
  | num => exact scaleVal ..
  | node i p t hp ht =>
    change val v (plus (timesX i (times p q)) (times t q)) = _
    rw [plusVal, timesXVal, hp, ht, val, dm, ma]
end Poly

inductive Expr where
  | x (i : Nat)
  | k (n : Int)
  | add (p q : Expr)
  | mul (p q : Expr)
  | neg (p : Expr)

namespace Expr
instance : Add Expr := ⟨add⟩
instance : Mul Expr := ⟨mul⟩
instance : Neg Expr := ⟨neg⟩
instance : Sub Expr := ⟨fun p q => add p (neg q)⟩
instance : OfNat Expr n := ⟨k (ofNat n)⟩

def eval (v : Env) : Expr → Int
  | x i => get v i
  | k n => n
  | add p q => eval v p + eval v q
  | mul p q => eval v p * eval v q
  | neg p => -(eval v p)

def norm : Expr → Poly
  | x i => .node i (.num 1) (.num 0)
  | k n => .num n
  | add p q => .plus (norm p) (norm q)
  | mul p q => .times (norm p) (norm q)
  | neg p => .scale (-1) (norm p)

theorem sound (v : Env) (p : Expr) : (norm p).val v = eval v p := by
  induction p with
  | x => simp only [-eq_self, norm, Poly.val, mo, az, eval]; rfl
  | k => rfl
  | add => simp only [-eq_self, norm, Poly.plusVal, *, eval]; rfl
  | mul => simp only [-eq_self, norm, Poly.timesVal, *, eval]; rfl
  | neg => simp only [-eq_self, norm, Poly.scaleVal, *, eval]; rw [mc, mn, mo]

theorem certify (v : Env) (p q : Expr) (h : norm p = norm q) :
    eval v p = eval v q := (sound v p).symm.trans ((congrArg (Poly.val v) h).trans (sound v q))
end Expr

open Expr

/- The same formulas specialize both to integers and to syntax for reduction. -/
section Formulas
variable {R : Type} [Add R] [Sub R] [Neg R] [Mul R] [OfNat R 1] [OfNat R 2]

structure V3 (T : Type) where
  i : T
  j : T
  k : T

structure V4 (T : Type) where
  i : T
  j : T
  k : T
  l : T

def dot3 (u v : V3 R) := u.i*v.i + u.j*v.j + u.k*v.k
def dot4 (u v : V4 R) := u.i*v.i + u.j*v.j + u.k*v.k + u.l*v.l

def det3 (a b c : V3 R) :=
  a.i*(b.j*c.k-b.k*c.j) - a.j*(b.i*c.k-b.k*c.i) + a.k*(b.i*c.j-b.j*c.i)

def det4 (a b c d : V4 R) :=
  a.i * det3 ⟨b.j,b.k,b.l⟩ ⟨c.j,c.k,c.l⟩ ⟨d.j,d.k,d.l⟩ -
  a.j * det3 ⟨b.i,b.k,b.l⟩ ⟨c.i,c.k,c.l⟩ ⟨d.i,d.k,d.l⟩ +
  a.k * det3 ⟨b.i,b.j,b.l⟩ ⟨c.i,c.j,c.l⟩ ⟨d.i,d.j,d.l⟩ -
  a.l * det3 ⟨b.i,b.j,b.k⟩ ⟨c.i,c.j,c.k⟩ ⟨d.i,d.j,d.k⟩

def den3 (s a b c : R) := s*s+a*a+b*b+c*c
def C3 (s a b c : R) : V3 (V3 R) :=
  ⟨⟨s*s+a*a-b*b-c*c, 2*(a*b+s*c), 2*(a*c-s*b)⟩,
   ⟨2*(a*b-s*c), s*s-a*a+b*b-c*c, 2*(b*c+s*a)⟩,
   ⟨2*(a*c+s*b), 2*(b*c-s*a), s*s-a*a-b*b+c*c⟩⟩

def A3 (s a b c : R) : V3 (V3 R) := ⟨⟨s,-c,b⟩,⟨c,s,-a⟩,⟨-b,a,s⟩⟩
def tr3 (m : V3 (V3 R)) : V3 (V3 R) :=
  ⟨⟨m.i.i,m.j.i,m.k.i⟩,⟨m.i.j,m.j.j,m.k.j⟩,⟨m.i.k,m.j.k,m.k.k⟩⟩

-- In row order the upper triangle is a,b,c,d,e,f.
def pf (a b c d e f : R) := a*f-b*e+c*d
def sum4 (a b c d e f : R) := 1+a*a+b*b+c*c+d*d+e*e+f*f
def denom (a b c d e f p : R) := sum4 a b c d e f + p*p
def den4 (a b c d e f : R) := denom a b c d e f (pf a b c d e f)
def A4 (a b c d e f : R) : V4 (V4 R) :=
  ⟨⟨1,a,b,c⟩,⟨-a,1,d,e⟩,⟨-b,-d,1,f⟩,⟨-c,-e,-f,1⟩⟩

def tr4 (m : V4 (V4 R)) : V4 (V4 R) :=
  ⟨⟨m.i.i,m.j.i,m.k.i,m.l.i⟩,⟨m.i.j,m.j.j,m.k.j,m.l.j⟩,
   ⟨m.i.k,m.j.k,m.k.k,m.l.k⟩,⟨m.i.l,m.j.l,m.k.l,m.l.l⟩⟩

-- Keeping p free gives a stronger law with a squared Pfaffian residual.
def numerator (a b c d e f p : R) : V4 (V4 R) :=
  let h := sum4 a b c d e f - p*p
  ⟨⟨h-2*(a*a+b*b+c*c), 2*(-b*d-c*e-a-p*f), 2*(a*d-c*f-b+p*e), 2*(a*e+b*f-c-p*d)⟩,
   ⟨2*(-b*d-c*e+a+p*f), h-2*(a*a+d*d+e*e), 2*(-a*b-e*f-d-p*c), 2*(-a*c+d*f-e+p*b)⟩,
   ⟨2*(a*d-c*f+b-p*e), 2*(-a*b-e*f+d+p*c), h-2*(b*b+d*d+f*f), 2*(-b*c-d*e-f-p*a)⟩,
   ⟨2*(a*e+b*f+c+p*d), 2*(-a*c+d*f+e-p*b), 2*(-b*c-d*e+f+p*a), h-2*(c*c+e*e+f*f)⟩⟩

def C4 (a b c d e f : R) := numerator a b c d e f (pf a b c d e f)
end Formulas
set_option maxHeartbeats 4000000

theorem detPlus3 (s a b c : Int) :
    det3 (A3 s a b c).i (A3 s a b c).j (A3 s a b c).k = s * den3 s a b c :=
  certify [s,a,b,c]
    (det3 (A3 (x 0) (x 1) (x 2) (x 3)).i (A3 (x 0) (x 1) (x 2) (x 3)).j (A3 (x 0) (x 1) (x 2) (x 3)).k)
    ((x 0) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem orientation3 (s a b c : Int) :
    det3 (C3 s a b c).i (C3 s a b c).j (C3 s a b c).k = den3 s a b c * den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (det3 (C3 (x 0) (x 1) (x 2) (x 3)).i (C3 (x 0) (x 1) (x 2) (x 3)).j (C3 (x 0) (x 1) (x 2) (x 3)).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem axis_i (s a b c : Int) :
    dot3 (C3 s a b c).i ⟨a,b,c⟩ = den3 s a b c * a :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).i ⟨(x 1),(x 2),(x 3)⟩)
    (den3 (x 0) (x 1) (x 2) (x 3) * (x 1)) rfl

theorem inverse3_ii (s a b c : Int) :
    dot3 (A3 s a b c).i (tr3 (C3 s a b c)).i = den3 s a b c * (A3 s a b c).i.i :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).i.i) rfl

theorem row3_ii (s a b c : Int) :
    dot3 (C3 s a b c).i (C3 s a b c).i = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).i (C3 (x 0) (x 1) (x 2) (x 3)).i)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem gram3_ii (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).i (tr3 (C3 s a b c)).i = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem inverse3_ij (s a b c : Int) :
    dot3 (A3 s a b c).i (tr3 (C3 s a b c)).j = den3 s a b c * (A3 s a b c).j.i :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).j.i) rfl

theorem row3_ij (s a b c : Int) :
    dot3 (C3 s a b c).i (C3 s a b c).j = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).i (C3 (x 0) (x 1) (x 2) (x 3)).j)
    (0) rfl

theorem gram3_ij (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).i (tr3 (C3 s a b c)).j = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (0) rfl

theorem inverse3_ik (s a b c : Int) :
    dot3 (A3 s a b c).i (tr3 (C3 s a b c)).k = den3 s a b c * (A3 s a b c).k.i :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).k.i) rfl

theorem row3_ik (s a b c : Int) :
    dot3 (C3 s a b c).i (C3 s a b c).k = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).i (C3 (x 0) (x 1) (x 2) (x 3)).k)
    (0) rfl

theorem gram3_ik (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).i (tr3 (C3 s a b c)).k = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (0) rfl

theorem axis_j (s a b c : Int) :
    dot3 (C3 s a b c).j ⟨a,b,c⟩ = den3 s a b c * b :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).j ⟨(x 1),(x 2),(x 3)⟩)
    (den3 (x 0) (x 1) (x 2) (x 3) * (x 2)) rfl

theorem inverse3_ji (s a b c : Int) :
    dot3 (A3 s a b c).j (tr3 (C3 s a b c)).i = den3 s a b c * (A3 s a b c).i.j :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).i.j) rfl

theorem row3_ji (s a b c : Int) :
    dot3 (C3 s a b c).j (C3 s a b c).i = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).j (C3 (x 0) (x 1) (x 2) (x 3)).i)
    (0) rfl

theorem gram3_ji (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).j (tr3 (C3 s a b c)).i = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (0) rfl

theorem inverse3_jj (s a b c : Int) :
    dot3 (A3 s a b c).j (tr3 (C3 s a b c)).j = den3 s a b c * (A3 s a b c).j.j :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).j.j) rfl

theorem row3_jj (s a b c : Int) :
    dot3 (C3 s a b c).j (C3 s a b c).j = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).j (C3 (x 0) (x 1) (x 2) (x 3)).j)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem gram3_jj (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).j (tr3 (C3 s a b c)).j = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem inverse3_jk (s a b c : Int) :
    dot3 (A3 s a b c).j (tr3 (C3 s a b c)).k = den3 s a b c * (A3 s a b c).k.j :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).k.j) rfl

theorem row3_jk (s a b c : Int) :
    dot3 (C3 s a b c).j (C3 s a b c).k = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).j (C3 (x 0) (x 1) (x 2) (x 3)).k)
    (0) rfl

theorem gram3_jk (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).j (tr3 (C3 s a b c)).k = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (0) rfl

theorem axis_k (s a b c : Int) :
    dot3 (C3 s a b c).k ⟨a,b,c⟩ = den3 s a b c * c :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).k ⟨(x 1),(x 2),(x 3)⟩)
    (den3 (x 0) (x 1) (x 2) (x 3) * (x 3)) rfl

theorem inverse3_ki (s a b c : Int) :
    dot3 (A3 s a b c).k (tr3 (C3 s a b c)).i = den3 s a b c * (A3 s a b c).i.k :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).i.k) rfl

theorem row3_ki (s a b c : Int) :
    dot3 (C3 s a b c).k (C3 s a b c).i = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).k (C3 (x 0) (x 1) (x 2) (x 3)).i)
    (0) rfl

theorem gram3_ki (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).k (tr3 (C3 s a b c)).i = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).i)
    (0) rfl

theorem inverse3_kj (s a b c : Int) :
    dot3 (A3 s a b c).k (tr3 (C3 s a b c)).j = den3 s a b c * (A3 s a b c).j.k :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).j.k) rfl

theorem row3_kj (s a b c : Int) :
    dot3 (C3 s a b c).k (C3 s a b c).j = 0 :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).k (C3 (x 0) (x 1) (x 2) (x 3)).j)
    (0) rfl

theorem gram3_kj (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).k (tr3 (C3 s a b c)).j = 0 :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).j)
    (0) rfl

theorem inverse3_kk (s a b c : Int) :
    dot3 (A3 s a b c).k (tr3 (C3 s a b c)).k = den3 s a b c * (A3 s a b c).k.k :=
  certify [s,a,b,c]
    (dot3 (A3 (x 0) (x 1) (x 2) (x 3)).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * (A3 (x 0) (x 1) (x 2) (x 3)).k.k) rfl

theorem row3_kk (s a b c : Int) :
    dot3 (C3 s a b c).k (C3 s a b c).k = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (C3 (x 0) (x 1) (x 2) (x 3)).k (C3 (x 0) (x 1) (x 2) (x 3)).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem gram3_kk (s a b c : Int) :
    dot3 (tr3 (C3 s a b c)).k (tr3 (C3 s a b c)).k = den3 s a b c * den3 s a b c :=
  certify [s,a,b,c]
    (dot3 (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k (tr3 (C3 (x 0) (x 1) (x 2) (x 3))).k)
    (den3 (x 0) (x 1) (x 2) (x 3) * den3 (x 0) (x 1) (x 2) (x 3)) rfl

theorem detPlus4 (a b c d e f : Int) :
    det4 (A4 a b c d e f).i (A4 a b c d e f).j (A4 a b c d e f).k (A4 a b c d e f).l = den4 a b c d e f :=
  certify [a,b,c,d,e,f]
    (det4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)) rfl

theorem inverse4_ii (a b c d e f : Int) :
    dot4 (A4 a b c d e f).i (tr4 (C4 a b c d e f)).i = den4 a b c d e f * (A4 a b c d e f).i.i :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).i)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i.i) rfl

theorem residual_ii (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).i (tr4 (numerator a b c d e f p)).i = denom a b c d e f p * denom a b c d e f p - 2*2*(p-pf a b c d e f)*(p-pf a b c d e f) :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i)
    (denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) * denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) - 2*2*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))) rfl

theorem gram4_ii (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).i (tr4 (C4 a b c d e f)).i = den4 a b c d e f * den4 a b c d e f :=
  by
    have h := residual_ii a b c d e f (pf a b c d e f)
    change _ = _ + -(_ * (_ + -_)) at h
    rw [an, mz, show -(0:Int) = 0 from rfl, az] at h
    exact h

theorem inverse4_ij (a b c d e f : Int) :
    dot4 (A4 a b c d e f).i (tr4 (C4 a b c d e f)).j = den4 a b c d e f * (A4 a b c d e f).j.i :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).j)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j.i) rfl

theorem residual_ij (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).i (tr4 (numerator a b c d e f p)).j = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j)
    (0) rfl

theorem gram4_ij (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).i (tr4 (C4 a b c d e f)).j = 0 :=
  residual_ij a b c d e f (pf a b c d e f)

theorem inverse4_ik (a b c d e f : Int) :
    dot4 (A4 a b c d e f).i (tr4 (C4 a b c d e f)).k = den4 a b c d e f * (A4 a b c d e f).k.i :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).k)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k.i) rfl

theorem residual_ik (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).i (tr4 (numerator a b c d e f p)).k = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k)
    (0) rfl

theorem gram4_ik (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).i (tr4 (C4 a b c d e f)).k = 0 :=
  residual_ik a b c d e f (pf a b c d e f)

theorem inverse4_il (a b c d e f : Int) :
    dot4 (A4 a b c d e f).i (tr4 (C4 a b c d e f)).l = den4 a b c d e f * (A4 a b c d e f).l.i :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).l)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l.i) rfl

theorem residual_il (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).i (tr4 (numerator a b c d e f p)).l = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l)
    (0) rfl

theorem gram4_il (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).i (tr4 (C4 a b c d e f)).l = 0 :=
  residual_il a b c d e f (pf a b c d e f)

theorem inverse4_ji (a b c d e f : Int) :
    dot4 (A4 a b c d e f).j (tr4 (C4 a b c d e f)).i = den4 a b c d e f * (A4 a b c d e f).i.j :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).i)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i.j) rfl

theorem residual_ji (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).j (tr4 (numerator a b c d e f p)).i = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i)
    (0) rfl

theorem gram4_ji (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).j (tr4 (C4 a b c d e f)).i = 0 :=
  residual_ji a b c d e f (pf a b c d e f)

theorem inverse4_jj (a b c d e f : Int) :
    dot4 (A4 a b c d e f).j (tr4 (C4 a b c d e f)).j = den4 a b c d e f * (A4 a b c d e f).j.j :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).j)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j.j) rfl

theorem residual_jj (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).j (tr4 (numerator a b c d e f p)).j = denom a b c d e f p * denom a b c d e f p - 2*2*(p-pf a b c d e f)*(p-pf a b c d e f) :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j)
    (denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) * denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) - 2*2*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))) rfl

theorem gram4_jj (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).j (tr4 (C4 a b c d e f)).j = den4 a b c d e f * den4 a b c d e f :=
  by
    have h := residual_jj a b c d e f (pf a b c d e f)
    change _ = _ + -(_ * (_ + -_)) at h
    rw [an, mz, show -(0:Int) = 0 from rfl, az] at h
    exact h

theorem inverse4_jk (a b c d e f : Int) :
    dot4 (A4 a b c d e f).j (tr4 (C4 a b c d e f)).k = den4 a b c d e f * (A4 a b c d e f).k.j :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).k)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k.j) rfl

theorem residual_jk (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).j (tr4 (numerator a b c d e f p)).k = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k)
    (0) rfl

theorem gram4_jk (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).j (tr4 (C4 a b c d e f)).k = 0 :=
  residual_jk a b c d e f (pf a b c d e f)

theorem inverse4_jl (a b c d e f : Int) :
    dot4 (A4 a b c d e f).j (tr4 (C4 a b c d e f)).l = den4 a b c d e f * (A4 a b c d e f).l.j :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).l)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l.j) rfl

theorem residual_jl (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).j (tr4 (numerator a b c d e f p)).l = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l)
    (0) rfl

theorem gram4_jl (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).j (tr4 (C4 a b c d e f)).l = 0 :=
  residual_jl a b c d e f (pf a b c d e f)

theorem inverse4_ki (a b c d e f : Int) :
    dot4 (A4 a b c d e f).k (tr4 (C4 a b c d e f)).i = den4 a b c d e f * (A4 a b c d e f).i.k :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).i)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i.k) rfl

theorem residual_ki (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).k (tr4 (numerator a b c d e f p)).i = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i)
    (0) rfl

theorem gram4_ki (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).k (tr4 (C4 a b c d e f)).i = 0 :=
  residual_ki a b c d e f (pf a b c d e f)

theorem inverse4_kj (a b c d e f : Int) :
    dot4 (A4 a b c d e f).k (tr4 (C4 a b c d e f)).j = den4 a b c d e f * (A4 a b c d e f).j.k :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).j)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j.k) rfl

theorem residual_kj (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).k (tr4 (numerator a b c d e f p)).j = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j)
    (0) rfl

theorem gram4_kj (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).k (tr4 (C4 a b c d e f)).j = 0 :=
  residual_kj a b c d e f (pf a b c d e f)

theorem inverse4_kk (a b c d e f : Int) :
    dot4 (A4 a b c d e f).k (tr4 (C4 a b c d e f)).k = den4 a b c d e f * (A4 a b c d e f).k.k :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).k)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k.k) rfl

theorem residual_kk (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).k (tr4 (numerator a b c d e f p)).k = denom a b c d e f p * denom a b c d e f p - 2*2*(p-pf a b c d e f)*(p-pf a b c d e f) :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k)
    (denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) * denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) - 2*2*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))) rfl

theorem gram4_kk (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).k (tr4 (C4 a b c d e f)).k = den4 a b c d e f * den4 a b c d e f :=
  by
    have h := residual_kk a b c d e f (pf a b c d e f)
    change _ = _ + -(_ * (_ + -_)) at h
    rw [an, mz, show -(0:Int) = 0 from rfl, az] at h
    exact h

theorem inverse4_kl (a b c d e f : Int) :
    dot4 (A4 a b c d e f).k (tr4 (C4 a b c d e f)).l = den4 a b c d e f * (A4 a b c d e f).l.k :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).l)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l.k) rfl

theorem residual_kl (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).k (tr4 (numerator a b c d e f p)).l = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l)
    (0) rfl

theorem gram4_kl (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).k (tr4 (C4 a b c d e f)).l = 0 :=
  residual_kl a b c d e f (pf a b c d e f)

theorem inverse4_li (a b c d e f : Int) :
    dot4 (A4 a b c d e f).l (tr4 (C4 a b c d e f)).i = den4 a b c d e f * (A4 a b c d e f).i.l :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).i)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).i.l) rfl

theorem residual_li (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).l (tr4 (numerator a b c d e f p)).i = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).i)
    (0) rfl

theorem gram4_li (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).l (tr4 (C4 a b c d e f)).i = 0 :=
  residual_li a b c d e f (pf a b c d e f)

theorem inverse4_lj (a b c d e f : Int) :
    dot4 (A4 a b c d e f).l (tr4 (C4 a b c d e f)).j = den4 a b c d e f * (A4 a b c d e f).j.l :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).j)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).j.l) rfl

theorem residual_lj (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).l (tr4 (numerator a b c d e f p)).j = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).j)
    (0) rfl

theorem gram4_lj (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).l (tr4 (C4 a b c d e f)).j = 0 :=
  residual_lj a b c d e f (pf a b c d e f)

theorem inverse4_lk (a b c d e f : Int) :
    dot4 (A4 a b c d e f).l (tr4 (C4 a b c d e f)).k = den4 a b c d e f * (A4 a b c d e f).k.l :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).k)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).k.l) rfl

theorem residual_lk (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).l (tr4 (numerator a b c d e f p)).k = 0 :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).k)
    (0) rfl

theorem gram4_lk (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).l (tr4 (C4 a b c d e f)).k = 0 :=
  residual_lk a b c d e f (pf a b c d e f)

theorem inverse4_ll (a b c d e f : Int) :
    dot4 (A4 a b c d e f).l (tr4 (C4 a b c d e f)).l = den4 a b c d e f * (A4 a b c d e f).l.l :=
  certify [a,b,c,d,e,f]
    (dot4 (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l (tr4 (C4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))).l)
    (den4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) * (A4 (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)).l.l) rfl

theorem residual_ll (a b c d e f p : Int) :
    dot4 (tr4 (numerator a b c d e f p)).l (tr4 (numerator a b c d e f p)).l = denom a b c d e f p * denom a b c d e f p - 2*2*(p-pf a b c d e f)*(p-pf a b c d e f) :=
  certify [a,b,c,d,e,f,p]
    (dot4 (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l (tr4 (numerator (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6))).l)
    (denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) * denom (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) - 2*2*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))*((x 6)-pf (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))) rfl

theorem gram4_ll (a b c d e f : Int) :
    dot4 (tr4 (C4 a b c d e f)).l (tr4 (C4 a b c d e f)).l = den4 a b c d e f * den4 a b c d e f :=
  by
    have h := residual_ll a b c d e f (pf a b c d e f)
    change _ = _ + -(_ * (_ + -_)) at h
    rw [an, mz, show -(0:Int) = 0 from rfl, az] at h
    exact h

/- Nonnegativity witnesses and finite sums. Matrices are sampled on [0,n). -/
abbrev NN := Int.NonNeg
theorem nnAdd {a b : Int} (ha : NN a) (hb : NN b) : NN (a+b) := by
  cases ha with | mk m => cases hb with | mk n => exact .mk (m+n)
theorem nnMul {a b : Int} (ha : NN a) (hb : NN b) : NN (a*b) := by
  cases ha with | mk m => cases hb with | mk n => exact .mk (m*n)
theorem nnSq (a : Int) : NN (a*a) := by
  cases a with
  | ofNat n => exact .mk (n*n)
  | negSucc n => exact .mk ((n+1)*(n+1))
theorem nnZero (a : Int) (h : 0 ≤ a) : NN a := by
  change NN (a+0) at h
  rw [az] at h
  exact h
theorem nnPos {a : Int} (h : 0 < a) : NN a := by
  have u := nnAdd (show NN (a + -1) from h) (show NN 1 from .mk 1)
  rw [aa, show (-1:Int)+1 = 0 from rfl, az] at u
  exact u
theorem posAdd {a b : Int} (h : 0 < a) (g : NN b) : 0 < a+b := by
  change NN (a+b + -1)
  rw [aa, ac b, ← aa]
  exact nnAdd (show NN (a + -1) from h) g
theorem posForm (a : Int) (ha : 0 < a) : ∃ m, a = ofNat (m+1) := by
  have h := nnPos ha
  cases h with
  | mk m => cases m with
    | zero => change NonNeg (negSucc 0) at ha; cases ha
    | succ m => exact ⟨m,rfl⟩
theorem posMul {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a*b := by
  obtain ⟨m,rfl⟩ := posForm a ha
  obtain ⟨n,rfl⟩ := posForm b hb
  change 0 < ofNat ((m+1)*n + m + 1)
  change NN (diff (((m+1)*n+m)+1) (0+1))
  rw [cancel, dz]
  exact .mk _
theorem posSq (a : Int) (ha : a ≠ 0) : 0 < a*a := by
  cases a with
  | ofNat n => cases n with
    | zero => exact False.elim (ha rfl)
    | succ n =>
      change NN (diff (((n+1)*n+n)+1) (0+1))
      rw [cancel, dz]
      exact .mk _
  | negSucc n =>
    change NN (diff (((n+1)*n+n)+1) (0+1))
    rw [cancel, dz]
    exact .mk _
theorem posNe {a : Int} (h : 0 < a) : a ≠ 0 := by
  obtain ⟨n,rfl⟩ := posForm a h
  intro he
  cases he

theorem den3Positive (s a b c : Int) (h : 0 < s) : 0 < den3 s a b c :=
  posAdd (posAdd (posAdd (posMul h h) (nnSq a)) (nnSq b)) (nnSq c)
theorem det3Positive (s a b c : Int) (h : 0 < s) :
    0 < det3 (A3 s a b c).i (A3 s a b c).j (A3 s a b c).k := by
  rw [detPlus3]
  exact posMul h (den3Positive s a b c h)
theorem den4Lower (a b c d e f : Int) : 1 ≤ den4 a b c d e f :=
  posAdd (posAdd (posAdd (posAdd (posAdd (posAdd (posAdd
    (show (0:Int) < 1 from NonNeg.mk 0) (nnSq a)) (nnSq b)) (nnSq c))
    (nnSq d)) (nnSq e)) (nnSq f)) (nnSq (pf a b c d e f))
theorem det4Positive (a b c d e f : Int) :
    0 < det4 (A4 a b c d e f).i (A4 a b c d e f).j (A4 a b c d e f).k (A4 a b c d e f).l := by
  rw [detPlus4]
  exact den4Lower a b c d e f

abbrev Mat := Nat → Nat → Int
def total (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n+1 => total f n + f n
def unit (i k : Nat) : Int := bif i.beq k then 1 else 0

theorem sumEq (n : Nat) (f g : Nat → Int) (h : ∀ k, f k = g k) :
    total f n = total g n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, total, ih, h]
theorem sumAdd (n : Nat) (f g : Nat → Int) :
    total (fun k => f k + g k) n = total f n + total g n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, total, total, ih, aa, aa, swap (total g n)]
theorem sumScale (n : Nat) (f : Nat → Int) (a : Int) :
    total (fun k => a*f k) n = a*total f n := by
  induction n with
  | zero => exact (mz a).symm
  | succ n ih => rw [total, total, ih, md]
theorem sumNN (n : Nat) (f : Nat → Int) (h : ∀ k, NN (f k)) : NN (total f n) := by
  induction n with
  | zero => exact .mk 0
  | succ n ih => exact nnAdd ih (h n)
theorem sumPositive (n i : Nat) (hi : i < n) (f : Nat → Int)
    (h : ∀ k, NN (f k)) (p : 0 < f i) : 0 < total f n := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i hi)
  | succ n ih =>
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with
    | inl e => subst i; rw [total, ac]; exact posAdd p (sumNN n f h)
    | inr l => exact posAdd (ih l) (h n)
theorem skipUnit (i k : Nat) (h : i ≠ k) : unit i k = 0 := by
  unfold unit
  cases e : i.beq k with
  | false => rfl
  | true => exact False.elim (h (Nat.eq_of_beq_eq_true e))
theorem selfUnit (i : Nat) : unit i i = 1 := by
  induction i with
  | zero => rfl
  | succ i ih => exact ih
theorem beforeUnit (i n : Nat) (h : n ≤ i) (f : Nat → Int) :
    total (fun k => unit i k * f k) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total, skipUnit i n (Ne.symm (Nat.ne_of_lt h)), zm, az]
    exact ih (Nat.le_of_lt h)
theorem pick (n i : Nat) (h : i < n) (f : Nat → Int) :
    total (fun k => unit i k * f k) n = f i := by
  induction n with
  | zero => exact False.elim (Nat.not_lt_zero i h)
  | succ n ih =>
    rw [total]
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ h) with
    | inl e =>
      subst i
      rw [beforeUnit n n (Nat.le_refl n), selfUnit, mc, mo, za]
    | inr l => rw [skipUnit i n (Nat.ne_of_lt l), zm, az, ih l]

def gram (n : Nat) (w : Mat) (i j : Nat) := total (fun k => w k i * w k j) n
def euclid (w : Mat) (i j : Nat) := unit j i - 2*w i j
def defect (n : Nat) (y : Mat) (i j : Nat) := gram n y i j - unit j i
def frob (n : Nat) (w : Mat) := total (fun j => gram n w j j) n

theorem expandStep (u v a b : Int) :
    (u-2*a)*(v-2*b) = u*v + (-2)*(u*b+v*a) + 4*(a*b) :=
  certify [u,v,a,b] ((x 0-2*x 2)*(x 1-2*x 3))
    (x 0*x 1 + (-2)*(x 0*x 3+x 1*x 2) + 4*(x 2*x 3)) rfl

theorem drift (n i j : Nat) (w : Mat) (hi : i < n) (hj : j < n)
    (skew : w j i = -w i j) : defect n (euclid w) i j = 4 * gram n w i j := by
  unfold defect gram euclid
  rw [sumEq n _ _ (fun k => expandStep (unit i k) (unit j k) (w k i) (w k j)),
    sumAdd, sumAdd, sumScale, sumScale, sumAdd, pick n i hi, pick n i hi, pick n j hj,
    skew, an, mz, az]
  change unit j i + 4 * _ + -unit j i = _
  rw [ac (unit j i), aa, an, az]

theorem sumLocal (n : Nat) (f g : Nat → Int) (h : ∀ k, k < n → f k = g k) :
    total f n = total g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total, total, ih (fun k hk => h k (Nat.le.step hk)), h n (Nat.le_refl _)]

theorem squaredScale (n : Nat) (f g : Nat → Int) (b : Int)
    (h : ∀ i, i < n → f i = b*g i) :
    total (fun i => f i*f i) n = b*b * total (fun i => g i*g i) n := by
  rw [← sumScale]
  apply sumLocal
  intro i hi
  rw [h i hi, ma, ma, mswap (g i)]

theorem frobDrift (n : Nat) (w : Mat) (skew : ∀ i j, w j i = -w i j) :
    frob n (defect n (euclid w)) = 16 * frob n (gram n w) := by
  unfold frob
  rw [← sumScale]
  apply sumLocal
  intro j hj
  exact squaredScale n (fun i => defect n (euclid w) i j)
    (fun i => gram n w i j) 4 (fun i hi => drift n i j w hi hj (skew i j))

theorem gramPos (n i j : Nat) (w : Mat) (hi : i < n) (h : w i j ≠ 0) :
    0 < gram n w j j :=
  sumPositive n i hi _ (fun k => nnSq (w k j)) (posSq _ h)

theorem strictDrift (n i j : Nat) (w : Mat) (hi : i < n) (hj : j < n)
    (skew : ∀ r s, w s r = -w r s) (h : w i j ≠ 0) :
    0 < frob n (defect n (euclid w)) := by
  rw [frobDrift n w skew]
  apply posMul (show (0:Int) < 16 from NonNeg.mk 15)
  exact sumPositive n j hj (fun k => gram n (gram n w) k k)
    (fun k => sumNN n _ (fun l => nnSq (gram n w l k)))
    (gramPos n j j (gram n w) hj (posNe (gramPos n i j w hi h)))

-- Entry of (C - D E)(I+tW), given C(I+tW) = D(I-tW).
def right (n : Nat) (m w : Mat) (t : Int) (i j : Nat) :=
  m i j + t * total (fun k => m i k * w k j) n

theorem firstOrder (n i j : Nat) (w c : Mat) (t d : Int) (hi : i < n)
    (h : right n c w t i j = d*(unit j i - t*w i j)) :
    right n (fun r s => c r s - d*(unit s r - 2*t*w r s)) w t i j =
      2*t*t*d * total (fun k => w i k*w k j) n := by
  have term (u a b z : Int) :
      (z-d*(u-2*t*a))*b = z*b + (-d)*(u*b) + (2*t*d)*(a*b) :=
    certify [u,a,b,z,d,t] ((x 3-x 4*(x 0-2*x 5*x 1))*x 2)
      (x 3*x 2 + (-x 4)*(x 0*x 2) + (2*x 5*x 4)*(x 1*x 2)) rfl
  have us (k : Nat) : unit k i = unit i k := by
    cases decEq k i with
    | isTrue e => rw [e]
    | isFalse ne => rw [skipUnit k i ne, skipUnit i k (Ne.symm ne)]
  have aux (u a z b r : Int) :
      z-d*(u-2*t*a)+t*(b+(-d)*a+(2*t*d)*r) =
        (z+t*b) + -(d*(u-t*a)) + 2*t*t*d*r :=
    certify [u,a,z,b,r,d,t]
      (x 2-x 5*(x 0-2*x 6*x 1)+x 6*(x 3+(-x 5)*x 1+(2*x 6*x 5)*x 4))
      ((x 2+x 6*x 3) + -(x 5*(x 0-x 6*x 1)) + 2*x 6*x 6*x 5*x 4) rfl
  unfold right at *
  rw [sumEq n _ _ (fun k => term (unit k i) (w i k) (w k j) (c i k)),
    sumAdd, sumAdd, sumScale, sumScale,
    sumEq n (fun k => unit k i * w k j) (fun k => unit i k * w k j)
      (fun k => congrArg (· * w k j) (us k)), pick n i hi, aux, h, an, za]

-- Two-sided bounds use cleared integers throughout.
def Bound (d a : Int) := NN (d+a) ∧ NN (d-a)
theorem halfNN (a : Int) (h : NN (2*a)) : NN a := by
  cases a with
  | ofNat n => exact .mk n
  | negSucc n =>
    change NN (negSucc (2*n+1)) at h
    cases h

theorem boundMul {d e a b : Int} (u : Bound d a) (v : Bound e b) : Bound (d*e) (a*b) := by
  have hp : 2*(d*e+a*b) = (d+a)*(e+b)+(d-a)*(e-b) :=
    certify [d,e,a,b] (2*(x 0*x 1+x 2*x 3)) ((x 0+x 2)*(x 1+x 3)+(x 0-x 2)*(x 1-x 3)) rfl
  have hm : 2*(d*e-a*b) = (d+a)*(e-b)+(d-a)*(e+b) :=
    certify [d,e,a,b] (2*(x 0*x 1-x 2*x 3)) ((x 0+x 2)*(x 1-x 3)+(x 0-x 2)*(x 1+x 3)) rfl
  constructor
  · apply halfNN; rw [hp]; exact nnAdd (nnMul u.1 v.1) (nnMul u.2 v.2)
  · apply halfNN; rw [hm]; exact nnAdd (nnMul u.1 v.2) (nnMul u.2 v.1)

theorem boundAdd {d e a b : Int} (u : Bound d a) (v : Bound e b) : Bound (d+e) (a+b) := by
  have hp : d+e+(a+b) = (d+a)+(e+b) := by rw [aa, aa, swap e]
  have hm : d+e-(a+b) = (d-a)+(e-b) :=
    certify [d,e,a,b] (x 0+x 1-(x 2+x 3)) ((x 0-x 2)+(x 1-x 3)) rfl
  exact ⟨hp.symm ▸ nnAdd u.1 v.1, hm.symm ▸ nnAdd u.2 v.2⟩

theorem boundSelf (b : Int) (h : NN b) : Bound b b := by
  constructor
  · exact nnAdd h h
  · change NN (b + -b); rw [an]; exact .mk 0

theorem boundSum (n : Nat) (f : Nat → Int) (d : Int) (h : ∀ k, Bound d (f k)) :
    Bound (ofNat n * d) (total f n) := by
  induction n with
  | zero => rw [show ofNat 0 = (0:Int) from rfl, zm]; exact boundSelf 0 (.mk 0)
  | succ n ih =>
    change Bound ((ofNat n + 1)*d) (total f n + f n)
    rw [dm, mc 1, mo]
    exact boundAdd ih (h n)

def radius (b d : Int) := (2*b)*(d*d+d*d)+d*d
def residual (b d x q : Int) := 2*(d*q-b*x)

theorem roundProduct (b d x y q r : Int) (hb : 0 ≤ b)
    (hx : Bound d x) (hy : Bound d y)
    (hq : Bound d (residual b d x q)) (hr : Bound d (residual b d y r)) :
    Bound (radius b d) ((2*d)*(2*d)*(q*r) - (2*b)*(2*b)*(x*y)) := by
  have eq : (2*d)*(2*d)*(q*r) - (2*b)*(2*b)*(x*y) =
      (2*b)*(x*residual b d y r + residual b d x q*y) +
        residual b d x q * residual b d y r :=
    certify [b,d,x,y,q,r]
      ((2*Expr.x 1)*(2*Expr.x 1)*(Expr.x 4*Expr.x 5) - (2*Expr.x 0)*(2*Expr.x 0)*(Expr.x 2*Expr.x 3))
      ((2*Expr.x 0)*(Expr.x 2*(2*(Expr.x 1*Expr.x 5-Expr.x 0*Expr.x 3)) + 2*(Expr.x 1*Expr.x 4-Expr.x 0*Expr.x 2)*Expr.x 3) +
        2*(Expr.x 1*Expr.x 4-Expr.x 0*Expr.x 2)*(2*(Expr.x 1*Expr.x 5-Expr.x 0*Expr.x 3))) rfl
  rw [eq]
  exact boundAdd (boundMul (boundSelf (2*b) (nnMul (.mk 2) (nnZero b hb)))
    (boundAdd (boundMul hx hr) (boundMul hq hy))) (boundMul hq hr)

def gramError (n : Nat) (b d : Int) (c q : Mat) (i j : Nat) :=
  total (fun k => (2*d)*(2*d)*(q k i*q k j) - (2*b)*(2*b)*(c k i*c k j)) n

theorem sumSquaresBound (n : Nat) (f : Nat → Int) (d : Int) (h : ∀ k, Bound d (f k)) :
    Bound (ofNat n * (d*d)) (total (fun k => f k*f k) n) :=
  boundSum n _ _ (fun k => boundMul (h k) (h k))

theorem quantizedFrob (n : Nat) (b d : Int) (c q : Mat) (hb : 0 ≤ b)
    (hc : ∀ i j, Bound d (c i j)) (hr : ∀ i j, Bound d (residual b d (c i j) (q i j))) :
    frob n (gramError n b d c q) ≤
      ofNat n * (ofNat n * ((ofNat n * radius b d)*(ofNat n * radius b d))) := by
  have h (i j : Nat) : Bound (ofNat n * radius b d) (gramError n b d c q i j) :=
    boundSum n _ _ (fun k => roundProduct b d _ _ _ _ hb (hc k i) (hc k j) (hr k i) (hr k j))
  exact (boundSum n _ _ (fun j => sumSquaresBound n _ _ (fun i => h i j))).2

theorem gramErrorCleared (n i j : Nat) (b d : Int) (c q : Mat)
    (orth : gram n c i j = d*d*unit j i) :
    gramError n b d c q i j = (2*d)*(2*d)*(gram n q i j - b*b*unit j i) := by
  have aux (u v : Int) :
      (2*d)*(2*d)*v + (-((2*b)*(2*b)))*(d*d*u) = (2*d)*(2*d)*(v-b*b*u) :=
    certify [u,v,b,d] ((2*x 3)*(2*x 3)*x 1+(-((2*x 2)*(2*x 2)))*(x 3*x 3*x 0))
      ((2*x 3)*(2*x 3)*(x 1-x 2*x 2*x 0)) rfl
  have term (u v : Int) : u - (2*b)*(2*b)*v = u + (-((2*b)*(2*b)))*v := by
    rw [mc (-_), mn, mc v]; rfl
  unfold gramError
  unfold gram at *
  rw [sumEq n _ _ (fun k => term ((2*d)*(2*d)*(q k i*q k j)) (c k i*c k j)),
    sumAdd, sumScale, sumScale, orth, aux]

-- With an orthogonal input the Gram difference is the actual defect.
-- Q is represented by q / b. The factor (2d)^2 clears the entrywise error.
theorem quantizedDefect (n : Nat) (b d : Int) (c q : Mat) (hb : 0 < b) (hd : 0 < d)
    (orth : ∀ i j, i < n → j < n → gram n c i j = d*d*unit j i)
    (hc : ∀ i j, Bound d (c i j)) (hr : ∀ i j, Bound d (residual b d (c i j) (q i j))) :
    (2*d)*(2*d)*((2*d)*(2*d)) * frob n (fun i j => gram n q i j - b*b*unit j i) ≤
      ofNat n * (ofNat n * ((ofNat n * radius b d)*(ofNat n * radius b d))) ∧
      0 < (2*d)*(2*d)*(b*b) := by
  have h2 : 0 < 2*d := posMul (show (0:Int) < 2 from NonNeg.mk 1) hd
  refine ⟨?_, posMul (posMul h2 h2) (posMul hb hb)⟩
  have eq : frob n (gramError n b d c q) =
      (2*d)*(2*d)*((2*d)*(2*d)) * frob n (fun i j => gram n q i j - b*b*unit j i) := by
    unfold frob
    rw [← sumScale]
    apply sumLocal
    intro j hj
    exact squaredScale n (fun i => gramError n b d c q i j)
      (fun i => gram n q i j - b*b*unit j i) ((2*d)*(2*d))
      (fun i hi => gramErrorCleared n i j b d c q (orth i j hi hj))
  rw [← eq]
  have hb' : 0 ≤ b := by
    change NN (b+0)
    rw [az]
    exact nnPos hb
  exact quantizedFrob n b d c q hb' hc hr

open Poly
#print axioms cancel
#print axioms dz
#print axioms pairInd
#print axioms dadd
#print axioms dneg
#print axioms dscale
#print axioms dmul
#print axioms reprInt
#print axioms ac
#print axioms aa
#print axioms mc
#print axioms maNat
#print axioms ma
#print axioms md
#print axioms az
#print axioms za
#print axioms mz
#print axioms zm
#print axioms mo
#print axioms an
#print axioms mn
#print axioms dm
#print axioms swap
#print axioms mswap
#print axioms joinVal
#print axioms plusKVal
#print axioms plusVal
#print axioms scaleVal
#print axioms timesXVal
#print axioms timesVal
#print axioms sound
#print axioms certify
#print axioms detPlus3
#print axioms orientation3
#print axioms axis_i
#print axioms inverse3_ii
#print axioms row3_ii
#print axioms gram3_ii
#print axioms inverse3_ij
#print axioms row3_ij
#print axioms gram3_ij
#print axioms inverse3_ik
#print axioms row3_ik
#print axioms gram3_ik
#print axioms axis_j
#print axioms inverse3_ji
#print axioms row3_ji
#print axioms gram3_ji
#print axioms inverse3_jj
#print axioms row3_jj
#print axioms gram3_jj
#print axioms inverse3_jk
#print axioms row3_jk
#print axioms gram3_jk
#print axioms axis_k
#print axioms inverse3_ki
#print axioms row3_ki
#print axioms gram3_ki
#print axioms inverse3_kj
#print axioms row3_kj
#print axioms gram3_kj
#print axioms inverse3_kk
#print axioms row3_kk
#print axioms gram3_kk
#print axioms detPlus4
#print axioms inverse4_ii
#print axioms residual_ii
#print axioms gram4_ii
#print axioms inverse4_ij
#print axioms residual_ij
#print axioms gram4_ij
#print axioms inverse4_ik
#print axioms residual_ik
#print axioms gram4_ik
#print axioms inverse4_il
#print axioms residual_il
#print axioms gram4_il
#print axioms inverse4_ji
#print axioms residual_ji
#print axioms gram4_ji
#print axioms inverse4_jj
#print axioms residual_jj
#print axioms gram4_jj
#print axioms inverse4_jk
#print axioms residual_jk
#print axioms gram4_jk
#print axioms inverse4_jl
#print axioms residual_jl
#print axioms gram4_jl
#print axioms inverse4_ki
#print axioms residual_ki
#print axioms gram4_ki
#print axioms inverse4_kj
#print axioms residual_kj
#print axioms gram4_kj
#print axioms inverse4_kk
#print axioms residual_kk
#print axioms gram4_kk
#print axioms inverse4_kl
#print axioms residual_kl
#print axioms gram4_kl
#print axioms inverse4_li
#print axioms residual_li
#print axioms gram4_li
#print axioms inverse4_lj
#print axioms residual_lj
#print axioms gram4_lj
#print axioms inverse4_lk
#print axioms residual_lk
#print axioms gram4_lk
#print axioms inverse4_ll
#print axioms residual_ll
#print axioms gram4_ll
#print axioms nnAdd
#print axioms nnMul
#print axioms nnSq
#print axioms nnZero
#print axioms nnPos
#print axioms posAdd
#print axioms posForm
#print axioms posMul
#print axioms posSq
#print axioms posNe
#print axioms den3Positive
#print axioms det3Positive
#print axioms den4Lower
#print axioms det4Positive
#print axioms sumEq
#print axioms sumAdd
#print axioms sumScale
#print axioms sumNN
#print axioms sumPositive
#print axioms skipUnit
#print axioms selfUnit
#print axioms beforeUnit
#print axioms pick
#print axioms expandStep
#print axioms drift
#print axioms sumLocal
#print axioms squaredScale
#print axioms frobDrift
#print axioms gramPos
#print axioms strictDrift
#print axioms firstOrder
#print axioms halfNN
#print axioms boundMul
#print axioms boundAdd
#print axioms boundSelf
#print axioms boundSum
#print axioms roundProduct
#print axioms sumSquaresBound
#print axioms quantizedFrob
#print axioms gramErrorCleared
#print axioms quantizedDefect

end
end Cayley
