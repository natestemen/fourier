import Fourier.StaircaseMeetingLegal

/-!
# Matching both physical input strings at a site

The cached diagram is the middle vertex of the incoming or outgoing
cut. The row moves to the second slot on exit. Its packet nevertheless
stays at its original named address.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch RectangleSchedule RectangleSchedule.Geometry Exchange.OpenRun
open Exchange.OpenRun.Padding.Active Strip DiagramWindow Port

namespace Adapter
variable {b m N p t u : ℕ} (pos : 0 < b) (small : b ≤ 2*N)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T)
    (lib : Library (6*Exchange.Budget.ambient b) (allocation N p t b).d u)
    (S : Site b) (R : Shelf (allocation N p t b) b S.rows S.cols)
    (space : S.todo.length < bitReserve b) (z : S.Live) (d : Orientation)
    (sg : S.geom.sign (.col S.cell.2) = d) (cover : ∀ e, S.geom.capacity e ≤ R.full e)
    (i : (physicalTile z.val).Source) (j : (physicalTile z.val).Target)

theorem Legal.outside {r : Bool} {s : Orientation} {h : ℕ} {M E : YoungDiagram}
    (L : Legal r s h M E) : E.cells ∆ M.cells = boxes r M E := by
  cases r
  · rw [symmDiff_comm]
    exact symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr L.strip.le)
  · exact symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr L.strip.le)

theorem Legal.inside {r : Bool} {s : Orientation} {h : ℕ} {M E : YoungDiagram}
    (L : Legal r s h M E) : M.cells ∆ E.cells = boxes r M E :=
  (symmDiff_comm _ _).trans L.outside

abbrev valleyLabel := old p t small S z d sg (cover (.row S.cell.1)) (cover (.col S.cell.2)) i
abbrev peakLabel := new p t small S z d sg (cover (.row S.cell.1)) (cover (.col S.cell.2)) j

theorem entry :
    operand S R space (hit S z i) (Store.change (input S z i) S.middle)
      (Store.change (input S z i) (S.middle+1)) =
    incident (Sites.valley small p t) false d _ _ (valleyLabel small S R z d sg cover i) := by
  let v := valleyLabel small S R z d sg cover i
  have first : Store.change (input S z i) S.middle = boxes false
      ((Sites.valley small p t).mid v.val) ((Sites.valley small p t).prior v.val) := by
    rw [Store.change,at_in S z i _ (by omega),middle_in (p := p) (t := t) small]
    exact v.property.2.1.outside
  have last : Store.change (input S z i) (S.middle+1) = boxes false
      ((Sites.valley small p t).mid v.val) ((Sites.valley small p t).later v.val) := by
    rw [Store.change,at_in S z i (S.middle+1+1) (by omega),middle_in (p := p) (t := t) small]
    exact v.property.2.2.inside
  rw [operand,first,last,rowSign S d sg,sg,star_in (p := p) (t := t) small]
  rfl

theorem exit :
    operand S R space false (Store.change (output S z j) (S.middle+1))
      (Store.change (output S z j) S.middle) =
    incident (Sites.peak small p t) true d _ _ (peakLabel small S R z d sg cover j) := by
  let v := peakLabel small S R z d sg cover j
  have first : Store.change (output S z j) (S.middle+1) = boxes true
      ((Sites.peak small p t).mid v.val) ((Sites.peak small p t).later v.val) := by
    rw [Store.change,at_out S z j (S.middle+1+1) (by omega),middle_out (p := p) (t := t) small]
    exact v.property.2.1.inside
  have last : Store.change (output S z j) S.middle = boxes true
      ((Sites.peak small p t).mid v.val) ((Sites.peak small p t).prior v.val) := by
    rw [Store.change,at_out S z j _ (by omega),middle_out (p := p) (t := t) small]
    exact v.property.2.2.outside
  rw [operand,first,last,rowSign S d sg,sg]
  rfl

theorem vertex_eq (S : Site b) : vertex S.rows S.cell = S.middle+1 :=
  (Nat.sub_add_cancel S.step.positions.1).symm

variable (L : Budget (setup pos small T normal lib) m)
    (K : Synthesis.Routine)

def buttons {r q : ℕ} (R : Shelf (allocation N p t b) b r q)
    (w : Window (b := b) r q) : MeetingEdge.Pair m R w where
  first := word _ L (Sites.valley small p t) false d
    (R.full (.row w.cell.1)) (R.full (.col w.cell.2))
    (Rebuild.valley _ _ (Sites.valley_ok small p t))
  last := word _ L (Sites.peak small p t) true d
    (R.full (.row w.cell.1)) (R.full (.col w.cell.2))
    (Rebuild.peak _ _ (Sites.peak_ok small p t))

set_option maxHeartbeats 1200000 in
include sg cover in
theorem correct :
    Local S R space L.old T (widen L.new (Lists.labels small K T))
      (buttons pos small T normal lib d L R (window S space)) := by
  let B := setup pos small T normal lib
  constructor
  · intro z i
    have e := action B L (Sites.valley small p t) false d _ _
      (Rebuild.valley _ _ (Sites.valley_ok small p t)) (valleyLabel small S R z d sg cover i)
    dsimp only [low]
    rw [vertex_eq,middle_in (p := p) (t := t) small,entry small S R space z d sg cover i]
    have eq := codeIn pos small T normal lib K S z i
    change _ = ket (Fin.append (Source.pad L.new ((Lists.labels small K T).first S z i)) _)
    rw [← eq]
    exact e
  · intro z j
    have e := action B L (Sites.peak small p t) true d _ _
      (Rebuild.peak _ _ (Sites.peak_ok small p t)) (peakLabel small S R z d sg cover j)
    dsimp only [high]
    rw [vertex_eq,middle_out (p := p) (t := t) small,exit small S R space z d sg cover j]
    have eq := codeOut pos small T normal lib K S z j
    change _ = ket (Fin.append (Source.pad L.new ((Lists.labels small K T).last S z j)) _)
    rw [← eq]
    exact e

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
