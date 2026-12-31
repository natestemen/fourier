import Fourier.StaircaseSweepUpdate
import Fourier.StaircaseSweepMobileError
import Fourier.StaircaseExchangeAlphabet

/-!
# Loading and unloading a cached crossing

The moving vertex is consumed by the entry conversion. The only
data retained for the crossing are the chosen physical alphabet
and the spectator tag, which omits that vertex and the spent bit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT Cauchy Exterior.Batch RectangleSchedule RectangleSchedule.Geometry Exchange.OpenRun

variable {m b N p t : ℕ} {P : Processor b N p t m}

structure Conversion (V : Cache m) (B : Alphabet P) (S : Site b) where
  enter : Update (Site.fullSize b m)
  leave : Update (Site.fullSize b m)
  first : ∀ (z : S.Live) (i : (physicalTile z.val).Source),
    enter.Maps (V.label b (vertex S.rows S.cell) (S.crossing.incoming ⟨z.val,i⟩))
      (Fin.append (B.first S z i) (S.tag z))
  last : ∀ (z : S.Live) (i : (physicalTile z.val).Target),
    leave.Maps (V.label b (vertex S.rows S.cell) (S.crossing.outgoing ⟨z.val,i⟩))
      (Fin.append (B.last S z i) (S.tag z))

namespace Conversion
variable {S : Site b} {V : Cache m} {B : Alphabet P} (C : Conversion V B S)

theorem input (x : S.Input → ℂ) :
    eval C.enter.program (V.record b (vertex S.rows S.cell) x) = (P.engine S).packed x := by
  rw [Cache.record,S.sum_in,map_sum,Site.Engine.packed]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [B.start,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,map_smul,Control.basis,C.enter.run (C.first z i)]
  rfl

theorem output (y : S.Output → ℂ) :
    eval C.leave.program (V.record b (vertex S.rows S.cell) y) = (P.engine S).finished y := by
  rw [Cache.record,S.sum_out,map_sum,Site.Engine.finished]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [B.finish,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,map_smul,Control.basis,C.leave.run (C.last z i)]
  rfl

def slot : Slot V S N p t where
  program := C.enter.program ++ (P.engine S).walk ++ reverse C.leave.program
  action bal enough x := by
    rw [eval_append,eval_reverse,← (eval C.leave.program).isometry.dist_eq
      ((eval C.leave.program).symm _) _,LinearIsometryEquiv.apply_symm_apply,
      eval_append,C.input,C.output]
    exact (P.engine S).walk_error bal enough x

theorem cost :
    C.slot.program.length ≤ C.enter.cost + C.leave.cost + P.word.length := by
  change (C.enter.program ++ (P.engine S).walk ++ reverse C.leave.program).length ≤ _
  rw [List.length_append,List.length_append,reverse_length,Site.Engine.length,P.common,
    add_right_comm]
  exact Nat.add_le_add_right (Nat.add_le_add C.enter.length C.leave.length) _

end Conversion
end Fourier.Staircase.Sweep.Mobile
