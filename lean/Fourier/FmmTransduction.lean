import Fourier.FmmPacket
import Fourier.FmmSignedGate

/-!
# From three table words to the signed Clifford+T acceptance flag

The lookup port is a conventional Boolean tape. It need only expose
the two sums, unsigned distance, hit and sign. Nothing about its
behavior outside the specified hits and misses is required.
-/

namespace Fourier.Fmm
open FiniteExterior Real CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Rotation CliffordT.Synthesis

structure Port (a : Plan) (n k : ℕ) where
  table : Program n k
  active : Fin (n+k)
  negative : Fin (n+k)
  row : Word a.R (n+k)
  col : Word a.R (n+k)
  dist : Word (a.d+1) (n+k)

namespace Port
open Operands
variable {a : Plan} {n k : ℕ} (q : Port a n k)

def endAt (a : Plan) (k : ℕ) := lastGap a (k+2)
def work (a : Plan) (k : ℕ) := tapeSize (endAt a k) (digits a) a.b
def price (a : Plan) (K : Routine) (k : ℕ) := SignedGate.charge a K (endAt a k) (digits a)

def seeded := seed q.table q.active
def extraWord {m : ℕ} (v : Word m (n+k)) : Word m (n+(k+2)) := lift (Nat.le_add_right k 2) ∘ v

def program : Program n (endAt a k) :=
  (square a q.seeded (zeroRef (n+k)) (oneRef (n+k)) (extraWord q.row)
    (extraWord q.col) (extraWord q.dist)).program

def num : Word (2*digits a) (n+endAt a k) :=
  A a q.seeded (zeroRef (n+k)) (oneRef (n+k)) (extraWord q.row) (extraWord q.col)

def den : Word (2*digits a) (n+endAt a k) :=
  B a q.seeded (zeroRef (n+k)) (oneRef (n+k)) (extraWord q.row) (extraWord q.col)
    (extraWord q.dist)

theorem enough : k ≤ endAt a k := (Nat.le_add_right k 2).trans (gap_ge a)

theorem preserved : Keeps q.table q.program :=
  (seed_keeps q.table q.active).trans
    (keeps a q.seeded (zeroRef (n+k)) (oneRef (n+k)) (extraWord q.row) (extraWord q.col)
      (extraWord q.dist)) (Nat.le_add_right k 2)

def enable : Fin (n+endAt a k) := lift enough q.active
def signBit : Fin (n+endAt a k) := lift enough q.negative

theorem numbers (x : Bits n) :
    read q.program q.num x = top a (read q.table q.row x) (read q.table q.col x) ∧
    read q.program q.den x = bottom a (read q.table q.dist x) := by
  have keep : Keeps q.table q.seeded := seed_keeps q.table q.active
  have h0 : q.seeded.values x (zeroRef (n+k)) = false := seed_zero _ _ x
  have h1 : q.seeded.values x (oneRef (n+k)) = true := seed_one _ _ x
  have u := A_read a q.seeded _ _ (extraWord q.row) (extraWord q.col) (extraWord q.dist) x h0 h1
  have v := B_read a q.seeded _ (oneRef (n+k)) (extraWord q.row) (extraWord q.col)
    (extraWord q.dist) x h0
  unfold extraWord at u v
  rw [keep.read,keep.read] at u
  rw [keep.read] at v
  exact ⟨u,v⟩

def compile (K : Routine) : Circuit (n+work a k+1) :=
  SignedGate.word a K q.program q.enable q.signBit q.num q.den

theorem work_bound (a : Plan) (k : ℕ) :
    endAt a k + 2100*(digits a+a.b+1)^2 ≤ k+34000*(a.R+10)^2 := by
  have hd : digits a+a.b+1 ≤ 4*(a.R+10) := by unfold digits Plan.R Plan.B; omega
  have h : endAt a k ≤ k+2 + 50*(a.R+10)^2 := size a (k+2)
  nlinarith only [Nat.pow_le_pow_left hd 2,h,show 1 ≤ (a.R+10)^2 by nlinarith]

theorem workspace (a : Plan) (k : ℕ) : work a k ≤ k+34000*(a.R+10)^2 :=
  (tape_bound _ _ _).trans (work_bound a k)

theorem price_bound (a : Plan) (K : Routine) (k : ℕ) :
    price a K k ≤ 60*(k+34000*(a.R+10)^2) + (a.b+1)*(2*K.price a.s+2) + 1 := by
  have u := work_bound a k
  have v := workspace a k
  unfold work at v
  unfold price SignedGate.charge
  omega

noncomputable section

def actual (x : Bits n) := physical q.program q.enable q.num q.den x

theorem actual_eq (x : Bits n) : q.actual x =
    desired (q.table.values x q.active) (top a (read q.table q.row x) (read q.table q.col x))
      (bottom a (read q.table q.dist x)) := by
  rw [actual,physical,enable,q.preserved.use,(q.numbers x).1,(q.numbers x).2]

def reference (θ : Bits n → ℝ) : Unitary (n+work a k+1) :=
  SignedGate.idealGate a q.program q.enable q.signBit q.num q.den θ

variable {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

/-- Correct values are needed only on the designated rows of the
lookup program. The last target is absent from the control index x. -/
structure Hit (x : Bits n) (t : Tag a.d) (i : X) (j : Option Y) : Prop where
  link : S.geom.linked t i j
  enabled : q.table.values x q.active = true
  phase : q.table.values x q.negative = Tag.negative t
  row_eq : read q.table q.row x = S.rowTotal t j
  col_eq : read q.table q.col x = S.colTotal t i
  gap_eq : read q.table q.dist x = distance (S.x i) (S.geom.y j)

theorem hit_close {x : Bits n} {t : Tag a.d} {i : X} {j : Option Y}
    (h : q.Hit S x t i j) :
    Fmm.Gate.Close a (q.actual x) (arccos (S.geom.accept t i j)) := by
  rw [Fmm.Gate.Close,q.actual_eq,h.enabled,h.row_eq,h.col_eq,h.gap_eq,sin_arccos,
    cos_arccos (by linarith [S.geom.accept_nonneg t i j])
      (by linarith [S.geom.accept_bound S.orthogonal.1 h.link])]
  exact S.flag_angle h.link

def Specification (θ : Bits n → ℝ) : Prop :=
  ∀ x, θ x = q.actual x ∨ ∃ t i j,
    q.Hit S x t i j ∧ θ x = arccos (S.geom.accept t i j)

/-- Full operator error, including the dirty extension. Misses and other
unpromised inputs may take their actual integer-ratio ideal extension. -/
theorem correct (K : Routine) (θ : Bits n → ℝ) (h : q.Specification S θ) :
    Digit.Block n (work a k) (q.compile K) (q.reference θ)
      (Fmm.Gate.allowance a) (price a K k) := by
  apply SignedGate.guarantee
  intro x
  change Fmm.Gate.Close a (q.actual x) (θ x)
  rcases h x with e|⟨t,i,j,hj,e⟩
  · rw [e]
    simpa [Fmm.Gate.Close] using sq_nonneg (4*a.u)
  · rw [e]
    exact q.hit_close S hj

theorem action (θ : Bits n → ℝ) (x : Bits n) (ψ : State (n+work a k+1)) :
    pair (fresh (work a k) x) (q.reference θ ψ) =
      (if q.table.values x q.negative then (-1:ℂ) else 1) •
        rot (θ x) (pair (fresh (work a k) x) ψ) := by
  unfold work at ψ ⊢
  rw [reference,SignedGate.action,signBit,q.preserved.use]

theorem miss (θ : Bits n → ℝ) (h : q.Specification S θ) (x : Bits n)
    (off : q.table.values x q.active = false) (pos : q.table.values x q.negative = false)
    (ψ : State (n+work a k+1)) :
    pair (fresh (work a k) x) (q.reference θ ψ) = pair (fresh (work a k) x) ψ := by
  rw [action,pos]
  rcases h x with e|⟨_,_,_,h',_⟩
  · rw [e,q.actual_eq,off]
    simp [desired,rot_apply,turn]
  · exact (Bool.false_ne_true (off.symm.trans h'.enabled)).elim

/-- A parser identifies the live hits in the classical register. It is
used in the proof only. The circuit never enumerates these labels. -/
structure View where
  site : Bits n → Option (Tag a.d × X × Option Y)
  valid : ∀ x t i j, site x = some (t,i,j) → q.Hit S x t i j

namespace View
variable {q S} (v : q.View S)

def target (x : Bits n) :=
  match v.site x with
  | none => q.actual x
  | some (t,i,j) => arccos (S.geom.accept t i j)

theorem specification : q.Specification S v.target := by
  intro x
  unfold target
  cases h : v.site x with
  | none => exact Or.inl rfl
  | some a =>
    obtain ⟨t,i,j⟩ := a
    exact Or.inr ⟨t,i,j,v.valid x t i j h,rfl⟩

theorem compiled (K : Routine) :
    Digit.Block n (work a k) (q.compile K) (q.reference v.target)
      (Fmm.Gate.allowance a) (price a K k) := q.correct S K _ v.specification

/-- Both physical outcomes have the same gap sign. The two coefficients
are exactly those in the packet whose block identity was amplified. -/
theorem launch {x : Bits n} {t : Tag a.d} {i : X} {j : Option Y}
    (h : v.site x = some (t,i,j)) (ψ : State (n+work a k+1))
    (clean : pair (fresh (work a k) x) ψ (fun _ => true) = 0) (b : Bits 1) :
    pair (fresh (work a k) x) (q.reference v.target ψ) b =
      ((if b 0 then S.geom.bad i j else S.geom.good i j : ℝ) : ℂ) *
        pair (fresh (work a k) x) ψ (fun _ => false) := by
  have e := v.valid x t i j h
  have et : S.geom.common i j = t := Tag.unique (S.geom.common_match i j) e.link
  have hc : cos (arccos (S.geom.accept t i j)) = S.geom.accept t i j :=
    cos_arccos (by linarith [S.geom.accept_nonneg t i j])
      (by linarith [S.geom.accept_bound S.orthogonal.1 e.link])
  have ev : v.target x = arccos (S.geom.accept t i j) := by rw [target,h]
  rw [action,e.phase,ev,PiLp.smul_apply,smul_eq_mul,rot_row,hc,sin_arccos,
    Geometry.bad,Geometry.good,et]
  have one : b = fun _ => b 0 := funext fun l => congrArg b (Subsingleton.elim _ _)
  have flipb : flip 0 b = fun _ => !(b 0) := by
    funext l
    rw [Subsingleton.elim l 0,flip_self]
  rw [flipb]
  rw [pair_apply] at clean
  cases hb : b 0 <;> rw [hb] at one <;> cases hs : Tag.negative t <;>
    simp [one,clean,Tag.sign,hs]

end View
end
end Port
end Fourier.Fmm
