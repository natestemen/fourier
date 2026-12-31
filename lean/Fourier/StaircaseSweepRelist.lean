import Fourier.StaircaseSweepShared

/-!
# The last change of pending addresses is a Boolean relabeling
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open BandKernel.Transport Strip CliffordT

variable {n Q : ℕ} {s : Orientation} {f : Frontier} {ds ks : List Cell}

theorem relist (E : TapeMap n s Q) (fv : Reachable n f ds) (av : Reachable n f ks)
    (e : ks.Perm ds) (U : Update Q)
    (correct : ∀ i, U.Maps (E.encode av ((orderEquiv (grid s) f e).symm i)) (E.encode fv i))
    (x : Space s f ks) :
    eval U.program (E.atCut av x) = E.atCut fv (wire s f e x) := by
  rw [TapeMap.atCut,TapeMap.atCut,expansion,expansion,
    ← Equiv.sum_comp (orderEquiv (grid s) f e).symm (fun i => x i • Exterior.Batch.ket (E.encode av i)),
    map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,U.run (correct i)]
  rfl

end Fourier.Staircase.Sweep.Mobile
