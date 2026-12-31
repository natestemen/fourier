import Fourier.StaircasePortField

/-!
# Standby without a common table

The empty diagram uses exactly the encoding chosen for active
diagrams. Its two copies need no additional convention.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT DiagramWindow Exterior.Batch Cauchy Sweep
open Vacuum (good src dst vacuum)

variable {b N p r : ℕ} (small : b ≤ 2*N) (K : Synthesis.Routine) (F : Format N p r b)

def blank := source (2*b) (depth N p r b) good Vacuum.none
  (Port.Array.zero small p r) (F.rows ⊥) (F.rows ⊥) src

theorem before : start (2*b) (depth N p r b) good Vacuum.none
    (Port.Array.zero small p r) (F.rows ⊥) (F.rows ⊥) vacuum = ket (blank small F) := by
  rw [input]
  simp [vacuum,EuclideanSpace.basisFun_apply,PiLp.single_apply,ite_smul,blank]

theorem after : finish (2*b) (depth N p r b) good Vacuum.none
    (Port.Array.zero small p r) (F.rows ⊥) (F.rows ⊥) (EuclideanSpace.basisFun _ ℂ dst) =
    ket (blank small F) := by
  rw [output]
  simp [EuclideanSpace.basisFun_apply,PiLp.single_apply,ite_smul,blank,target,source,
    Vacuum.occupied_eq]

set_option maxHeartbeats 1200000 in
theorem idle :
    dist (eval (word _ (2*b) (depth N p r b) K) (ket (blank small F))) (ket (blank small F)) ≤
      tol (allocation N p r b).r := by
  have hk : residual good 0 ≤ (allocation N p r b).K := (Nat.sub_le 0 _).trans (Nat.zero_le _)
  have e : (⊥ : YoungDiagram).card ≤ b := Nat.zero_le _
  have h := action (2*b) (depth N p r b) K good Vacuum.none (Port.Array.zero small p r)
    hk (F.rows ⊥) (F.rows ⊥) rfl (Cuts.fits_grid p r e e small)
    (F.reads ⊥ e) (F.reads ⊥ e) vacuum
  rw [before,Vacuum.pass,after,Vacuum.unit,mul_one] at h
  exact h

end Fourier.Staircase.Port.Lists
