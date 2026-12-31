import Fourier.StaircasePortRaw

/-!
# The empty crossing

The two diagrams are empty and the exterior degree is zero. This is
a legal crossing on any grid, so idle steps can run the same public
word at the same offset as occupied steps.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Vacuum
open CliffordT DiagramWindow Exterior Exterior.Batch Cauchy Strip

def good : Compatible (orient .horizontal (⊥ : YoungDiagram))
    (orient .horizontal (⊥ : YoungDiagram)) := by
  intro i
  exact ⟨Nat.le_succ _,YoungDiagram.rowLen_anti _ i _ (Nat.le_succ i)⟩

theorem zero (i : (window good).Forced) : False := by
  have h := (wire_spec good i).1
  omega

theorem none : Tail.fixed good ≤ 0 :=
  le_of_eq (Fintype.card_eq_zero_iff.mpr ⟨zero⟩)

def src : (window good).In 0 :=
  ⟨⟨∅,rfl⟩,fun a h => (zero ⟨a,h⟩).elim⟩

def dst : (window good).Out 0 :=
  ⟨⟨∅,rfl⟩,fun b ⟨a,h⟩ => (zero ⟨a,b,h⟩).elim⟩

theorem unique (j : (window good).Out 0) : j = dst :=
  Subtype.ext (Subtype.ext (Finset.card_eq_zero.mp j.val.property))

def vacuum : Space ((window good).In 0) := EuclideanSpace.basisFun _ ℂ src

theorem unit : ‖vacuum‖ = 1 := (EuclideanSpace.basisFun _ ℂ).norm_eq_one _

theorem pass :
    (Sweep.Marks.core good 0 (decoration good)).toEuclideanLin vacuum =
      EuclideanSpace.basisFun _ ℂ dst := by
  apply (Sweep.Marks.monomial _ src dst 1 _).trans (one_smul _ _)
  intro j
  rw [if_pos (unique j)]
  change (window good).block 0 j src = 1
  simp [SignedWindow.Data.block,compound]

theorem empty {a : FiniteExterior.Plan} {I : Type} [LinearOrder I] [Fintype I]
    {k : ℕ} (hk : k = 0) (ca : Fintype.card I ≤ a.K) (P : Basis I k) :
    occupied a ca P = fun _ => false := by
  subst k
  funext i
  simp [occupied,mask]

variable {a : FiniteExterior.Plan} (w : (window good).Placement a)

theorem occupied_eq : Raw.left good none w src = Raw.right good none w dst := by
  unfold Raw.left Raw.right
  have e : residual good 0 = 0 := Nat.zero_sub _
  rw [empty e,empty e]

end Fourier.Staircase.Port.Vacuum
