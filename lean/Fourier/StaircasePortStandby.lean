import Fourier.StaircasePortCross
import Fourier.StaircasePortVacuum

/-!
# A normalized standby column of the interval-controlled crossing
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Vacuum
open CliffordT DiagramWindow Exterior Exterior.Batch Cauchy Strip

variable {a : FiniteExterior.Plan} (o : ℕ) (hd : 0 < a.d)
    (w : (window good).Placement a) (T : Cuts.Table a)

def blank := Cross.codeIn o hd good none w T src

theorem same : Cross.codeOut o hd good none w T dst = blank o hd w T := by
  rw [blank,Cross.codeIn,Cross.codeOut,occupied_eq]

theorem input : Cross.stateIn o hd good none w T vacuum = ket (blank o hd w T) := by
  rw [Cross.input]
  simp [vacuum,EuclideanSpace.basisFun_apply,PiLp.single_apply,ite_smul,blank]

theorem output : Cross.stateOut o hd good none w T (EuclideanSpace.basisFun _ ℂ dst) =
    ket (blank o hd w T) := by
  rw [Cross.output]
  simp [EuclideanSpace.basisFun_apply,PiLp.single_apply,ite_smul,same]

set_option maxHeartbeats 1200000 in
theorem idle (K : Synthesis.Routine) (offset : w.offset = (o:ℝ))
    (fit : Cuts.Fits ⊥ ⊥ a.d o) (cov : Cuts.Covers ⊥ ⊥ T) :
    dist (eval (Cross.word a o hd K) (ket (blank o hd w T))) (ket (blank o hd w T)) ≤ tol a.r := by
  have hk : residual good 0 ≤ a.K := (Nat.sub_le 0 _).trans (Nat.zero_le _)
  have h := Cross.action o hd K good none w T hk offset fit cov vacuum
  rw [input,pass,output,unit,mul_one] at h
  exact h

end Fourier.Staircase.Port.Vacuum
