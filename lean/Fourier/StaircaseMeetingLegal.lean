import Fourier.StaircaseMeetingProcessor
import Fourier.StaircaseActiveCompiler
import Fourier.StaircaseMeetingInstall

/-!
# Identifying the occupied input and output sectors

The two local strips are read from the actual links of the cut.
Their areas can be smaller than the public reservations because
the link equations include the unconsumed hits.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open RectangleSchedule RectangleSchedule.Geometry Exchange.OpenRun
open Exchange.OpenRun.Padding.Active Strip DiagramWindow

namespace Adapter

variable {b h k N p t : ℕ} (small : b ≤ 2*N)
    (S : Site b) (z : S.Live) (d : Orientation)
    (sg : S.geom.sign (.col S.cell.2) = d)
    (row : S.geom.capacity (.row S.cell.1) ≤ h) (col : S.geom.capacity (.col S.cell.2) ≤ k)
    (i : (physicalTile z.val).Source) (j : (physicalTile z.val).Target)

theorem middle_in :
    (input S z i).shape (S.middle+1) = (Sites.valley small p t).mid ⟨S,z,i⟩ :=
  before_middle (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 z.val i

theorem middle_out :
    (output S z j).shape (S.middle+1) = (Sites.peak small p t).mid ⟨S,z,j⟩ :=
  after_middle (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 z.val j

theorem star_in : hit S z i = (Sites.valley small p t).hit ⟨S,z,i⟩ := by
  change hit S z i = decide ((nodes z.val.property).interlaced.star ∈ i.val.val)
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq]
  exact exposed_star (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 z.val i

include sg in
theorem rowSign : S.geom.sign (.row S.cell.1) = dualSign d :=
  (Spectators.orientation S).trans (congrArg dualSign sg)

variable (p t) in
def old : Family (Sites.valley small p t) false d h k := by
  let x := input S z i
  let w := S.ready.swapAt S.step
  refine ⟨⟨S,z,i⟩,sg,?_,?_⟩
  · obtain ⟨v,l⟩ := x.link _ _ w.first
    have eq := rowSign S d sg
    change Legal false (dualSign d) h ((Sites.valley small p t).mid ⟨S,z,i⟩)
      (z.val.val.shape S.middle)
    rw [← middle_in,← at_in S z i _ (by omega),← eq]
    exact ⟨v,show (x.shape S.middle).card - (x.shape (S.middle+1)).card ≤ h by
      change (x.shape S.middle).card + _ = (x.shape (S.middle+1)).card + _ at l
      omega⟩
  · obtain ⟨v,l⟩ := x.link _ _ w.second
    change Legal false d k ((Sites.valley small p t).mid ⟨S,z,i⟩)
      (z.val.val.shape (S.middle+2))
    rw [← middle_in,← at_in S z i _ (by omega),← sg]
    exact ⟨v,show (x.shape (S.middle+2)).card - (x.shape (S.middle+1)).card ≤ k by
      change (x.shape (S.middle+2)).card + _ = (x.shape (S.middle+1)).card + _ at l
      omega⟩

variable (p t) in
def new : Family (Sites.peak small p t) true d h k := by
  let x := output S z j
  let w := S.ready.swapAt S.step
  refine ⟨⟨S,z,j⟩,sg,?_,?_⟩
  · obtain ⟨v,l⟩ := x.link _ _ w.newSecond
    have eq := rowSign S d sg
    change Legal true (dualSign d) h ((Sites.peak small p t).mid ⟨S,z,j⟩)
      (z.val.val.shape (S.middle+2))
    rw [← middle_out,← at_out S z j _ (by omega),← eq]
    exact ⟨v,show (x.shape (S.middle+1)).card - (x.shape (S.middle+2)).card ≤ h by
      change (x.shape (S.middle+1)).card + _ = (x.shape (S.middle+2)).card + _ at l
      omega⟩
  · obtain ⟨v,l⟩ := x.link _ _ w.newFirst
    change Legal true d k ((Sites.peak small p t).mid ⟨S,z,j⟩)
      (z.val.val.shape S.middle)
    rw [← middle_out,← at_out S z j _ (by omega),← sg]
    exact ⟨v,show (x.shape (S.middle+1)).card - (x.shape S.middle).card ≤ k by
      change (x.shape (S.middle+1)).card + _ = (x.shape S.middle).card + _ at l
      omega⟩

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
