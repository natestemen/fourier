import Fourier.OpenInner

/-!
# The open suffix as an isometry with both endpoint registers

The boundary basis can be in arbitrary superposition with the matching
and chain labels. The compressed operation is the direct sum of the
same rectangle for every endpoint pair. Both the sweep and its physical
inverse agree with this operator on the embedded spaces.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.SignedInduction DiagramWindow

variable {g : Geometry} {r q j : ℕ}

def singleRoot {D : YoungDiagram} (Y : Fill D) : Root :=
  fun d P => if (⟨d,P⟩ : Address) = ⟨D.card,⟨_,Y⟩⟩ then 1 else 0

theorem singleRoot_eq {D : YoungDiagram} (Y T : Fill D) :
    singleRoot Y D.card ⟨_,T⟩ = if T = Y then 1 else 0 := by simp [singleRoot]

theorem rootDot_single {D : YoungDiagram} (Y T : Fill D) :
    rootDot D (singleRoot Y) (singleRoot T) = if Y = T then 1 else 0 := by
  simp [rootDot,singleRoot_eq,apply_ite (conj : ℂ → ℂ),eq_comm]

abbrev Ends (g : Geometry) := Fill g.right × Fill g.left
abbrev OpenInput (g : Geometry) (r q : ℕ) := g.Cut (initial r q) (cells r q)
abbrev OpenOutput (g : Geometry) (r q : ℕ) := g.Cut (finalPath r q) []

variable (signs : g.Opposite r q)

def onEnds : (g.Ends × g.OpenInput r q → ℂ) ≃ₗ[ℂ] (g.Ends × g.OpenOutput r q → ℂ) where
  toFun v a := rectangle signs (fun x => v (a.1,x)) a.2
  invFun v a := (rectangle signs).symm (fun x => v (a.1,x)) a.2
  left_inv v := funext fun a => congrFun ((rectangle signs).symm_apply_apply (fun x => v (a.1,x))) a.2
  right_inv v := funext fun a => congrFun ((rectangle signs).apply_symm_apply (fun x => v (a.1,x))) a.2
  map_add' v w := by
    funext a
    exact congrFun (map_add (rectangle signs) (fun x => v (a.1,x)) (fun x => w (a.1,x))) a.2
  map_smul' c v := by
    funext a
    exact congrFun (map_smul (rectangle signs) c (fun x => v (a.1,x))) a.2

theorem onEnds_inner (v w : g.Ends × g.OpenInput r q → ℂ) :
    (∑ a, conj (onEnds signs v a) * onEnds signs w a) = ∑ a, conj (v a) * w a := by
  conv_lhs => rw [Fintype.sum_prod_type]
  conv_rhs => rw [Fintype.sum_prod_type]
  exact Finset.sum_congr rfl fun a _ => rectangle_unitary signs (fun x => v (a,x)) (fun x => w (a,x))

def endProfile (a : g.Ends × g.OpenOutput r q) :=
  openFinish (singleRoot a.1.1) (singleRoot a.1.2) a.2

theorem end_orthonormal : Wave.Orthonormal (endProfile (g := g) (r := r) (q := q)) := by
  rintro ⟨⟨Y,Z⟩,x⟩ ⟨⟨T,U⟩,y⟩
  unfold endProfile
  rw [openFinish_inner,rootDot_single,rootDot_single]
  simp only [Prod.mk.injEq]
  split_ifs <;> simp_all

def boundaryInput (v : g.Ends × g.OpenInput r q → ℂ) : g.Physical q 0 :=
  ∑ a : g.Ends, openStart signs (singleRoot a.1) (singleRoot a.2) (fun x => v (a,x))

def boundaryOutput (v : g.Ends × g.OpenOutput r q → ℂ) :=
  Wave.synth endProfile v

theorem exit_inner (v w : g.Ends × g.OpenOutput r q → ℂ) :
    (∑ l, conj (boundaryOutput v l) * boundaryOutput w l) = ∑ a, conj (v a) * w a :=
  wave_parseval endProfile end_orthonormal v w

theorem sweep_ends (v : g.Ends × g.OpenInput r q → ℂ) :
    Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) (boundaryInput signs v) =
      boundaryOutput (onEnds signs v) := by
  funext l
  let f := fun a : g.Ends =>
    openStart signs (singleRoot a.1) (singleRoot a.2) (fun x => v (a,x))
  have h := Young.Cut.sweepAt_sum (g.rank_rest (Nat.zero_le q)) (fun _ => 1) f l
  simp only [one_smul,one_mul,f,open_rectangle] at h
  rw [boundaryInput,h]
  exact (Fintype.sum_prod_type fun a => onEnds signs v a * endProfile a l).symm

theorem enter_inner (v w : g.Ends × g.OpenInput r q → ℂ) :
    (∑ a, ∑ l, conj (boundaryInput signs v a l) * boundaryInput signs w a l) = ∑ a, conj (v a) * w a := by
  rw [← Young.Cut.sweepAt_parseval (g.rank_rest (Nat.zero_le q)),
    sweep_ends,sweep_ends,exit_inner,onEnds_inner]

end Fourier.RectangleSchedule.Geometry

namespace Fourier.Young.Cut
open Contents

variable {m k n : ℕ}

def reverseAt (e : n = m+k) (z : Label n → ℂ) : Space m k :=
  reverse m k (fun l => z (e.symm ▸ l))

theorem undoAt (e : n = m+k) (f : Space m k) : reverseAt e (sweepAt e f) = f := by
  subst n
  exact reverse_suffix _

theorem redoAt (e : n = m+k) (z : Label n → ℂ) : sweepAt e (reverseAt e z) = z := by
  subst n
  exact suffix_reverse _

def actionAt (e : n = m+k) (p : GroupN n) : Space m k → Space m k :=
  action (e ▸ p)

theorem cancelAt (e : n = m+k) (p : GroupN n) (z : Label n → ℂ) :
    sweepAt e (actionAt e p (reverseAt e z)) = left p z := by
  subst n
  exact cancel p z

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry
open Contents Young
variable {g : Geometry} {r q : ℕ} (signs : g.Opposite r q)

theorem reverse_ends (v : g.Ends × g.OpenOutput r q → ℂ) :
    Young.Cut.reverseAt (g.rank_rest (Nat.zero_le q)) (boundaryOutput v) =
      boundaryInput signs ((onEnds signs).symm v) := by
  obtain ⟨x,rfl⟩ := (onEnds signs).surjective v
  rw [LinearEquiv.symm_apply_apply,← sweep_ends,Young.Cut.undoAt]

theorem act_ends (p : GroupN (g.rank q)) (v : g.Ends × g.OpenInput r q → ℂ) :
    Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q))
      (Young.Cut.actionAt (g.rank_rest (Nat.zero_le q)) p (boundaryInput signs v)) =
      Young.Cut.left p (boundaryOutput (onEnds signs v)) := by
  rw [← sweep_ends,← Young.Cut.cancelAt (g.rank_rest (Nat.zero_le q)) p,Young.Cut.undoAt]

end Fourier.RectangleSchedule.Geometry
