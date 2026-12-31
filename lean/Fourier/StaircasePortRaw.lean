import Fourier.StaircasePortEngine
import Fourier.StaircasePortPipeline
import Fourier.StaircaseCauchyEnds

/-!
# Free occupation ports without precomputed coordinates

Both the geometry and the parity tables are internal. Only a mask and
the short array of common intervals remain at the boundary of the cell.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Raw
open CliffordT DiagramWindow Exterior Exterior.Batch Cauchy Strip

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ} {a : FiniteExterior.Plan}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

def left (i : (window c).In h) :=
  seat a (Phase.room a) (occupied a (input_cap c w) (Tail.inSet c le i))

def right (i : (window c).Out h) :=
  seat a (Phase.room a) (occupied a w.size (Tail.outSet c le i))

def start (x : Space ((window c).In h)) : State (Compact.work a) :=
  ∑ i, x i • ket (left c le w i)

def finish (x : Space ((window c).Out h)) : State (Compact.work a) :=
  ∑ i, x i • ket (right c le w i)

def attach : State (Compact.work a) →ₗᵢ[ℂ] State (Phase.wires a) :=
  Join.attach (Compact.signed c w) (Phase.pair c (vertical s) a) (Phase.spare a)

theorem enter (x : Space ((window c).In h)) :
    attach c w (start c le w x) = Phase.stateIn c le w x := by
  rw [start,map_sum,Phase.stateIn]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul]
  refine congrArg (x i • ·) ?_
  exact Join.attach_at (Compact.signed c w) (Phase.pair c (vertical s) a) (Phase.spare a)
    (left c le w i)

theorem leave (x : Space ((window c).Out h)) :
    attach c w (finish c le w x) = Phase.stateOut c le w x := by
  rw [finish,map_sum,Phase.stateOut]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul]
  refine congrArg (x i • ·) ?_
  exact Join.attach_at (Compact.signed c w) (Phase.pair c (vertical s) a) (Phase.spare a)
    (right c le w i)

include hk in
theorem norm (x : Space ((window c).In h)) : ‖start c le w x‖ = ‖x‖ := by
  rw [← (attach c w).norm_map,enter,Phase.norm c le w hk]

include hk in
theorem action (K : Synthesis.Routine) (x : Space ((window c).In h)) :
    dist (eval (Phase.word a K) (attach c w (start c le w x)))
      (attach c w (finish c le w ((Sweep.Marks.core c h (decoration c)).toEuclideanLin x))) ≤
        tol a.r * ‖x‖ := by
  rw [enter,leave]
  exact Phase.action K c le w hk x

end Fourier.Staircase.Port.Raw
