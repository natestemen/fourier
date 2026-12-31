import Fourier.StaircaseActivePrograms

/-!
# One family of local labels for every possible crossing

The family includes all sites of the indicated ambient size. Arbitrary
exterior data and both orientations therefore share the same conversion
program. No truth table indexed by sites or by sectors is required.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Sites
open CliffordT DiagramWindow RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Edge
open Sweep

abbrev Source (m : ℕ) := Σ S : Site m, Σ z : S.Live, (physicalTile z.val).Source
abbrev Target (m : ℕ) := Σ S : Site m, Σ z : S.Live, (physicalTile z.val).Target

variable {m N : ℕ} (small : m ≤ 2*N) (p r : ℕ)

def valley : Layer (Source m) m (allocation N p r m) where
  sign x := x.1.geom.sign (col x.1.cell.2)
  prior x := x.2.1.val.val.shape (Spectators.middle x.1)
  later x := x.2.1.val.val.shape (Spectators.middle x.1+2)
  mid x := (signedIncoming (x.1.corners x.2.1) (x.1.degree x.2.1) x.2.2).val
  priorFit x := Spectators.small x.1 x.2.1 _
  laterFit x := Spectators.small x.1 x.2.1 _
  midFit x := by
    let S := x.1
    let z := x.2.1
    let i := x.2.2
    have e := before_middle (S.ready.swapAt S.step) (Spectators.orientation S)
      S.ready.fresh.2.2 z.val i
    exact (congrArg YoungDiagram.card e.symm).trans_le
      (((S.crossing.incoming ⟨z.val,i⟩).rank_bound S.ready _).trans S.cap)
  legal x := x.1.corners x.2.1
  leftCap x := (input_cap _ (x.1.board x.2.1 small p r)).trans (allocation N p r m).covered
  rightCap x := (x.1.board x.2.1 small p r).size.trans (allocation N p r m).covered
  hit x := star (x.1.corners x.2.1) x.2.2
  mask x := leftBits (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2

def peak : Layer (Target m) m (allocation N p r m) where
  sign x := x.1.geom.sign (col x.1.cell.2)
  prior x := x.2.1.val.val.shape (Spectators.middle x.1)
  later x := x.2.1.val.val.shape (Spectators.middle x.1+2)
  mid x := (signedOutgoing (x.1.corners x.2.1) (x.1.degree x.2.1) x.2.2).val
  priorFit x := Spectators.small x.1 x.2.1 _
  laterFit x := Spectators.small x.1 x.2.1 _
  midFit x := by
    let S := x.1
    let z := x.2.1
    let i := x.2.2
    have e := after_middle (S.ready.swapAt S.step) (Spectators.orientation S)
      S.ready.fresh.2.2 z.val i
    exact (congrArg YoungDiagram.card e.symm).trans_le
      (((S.crossing.outgoing ⟨z.val,i⟩).rank_bound (S.ready.advance S.step) _).trans S.cap)
  legal x := x.1.corners x.2.1
  leftCap x := (input_cap _ (x.1.board x.2.1 small p r)).trans (allocation N p r m).covered
  rightCap x := (x.1.board x.2.1 small p r).size.trans (allocation N p r m).covered
  hit _ := false
  mask x := rightBits (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2

theorem valley_mid (x : Source m) :
    (valley small p r).M x =
      (DiagramWindow.incoming (x.1.corners x.2.1) (x.1.degree x.2.1) x.2.2).val :=
  orient_twice _ _

theorem peak_mid (x : Target m) :
    (peak small p r).M x =
      (DiagramWindow.outgoing (x.1.corners x.2.1) (x.1.degree x.2.1) x.2.2).val :=
  orient_twice _ _

theorem valley_ok : (valley small p r).Valley where
  horizontal x := by
    rw [valley_mid]
    exact (DiagramWindow.incoming (x.1.corners x.2.1) _ x.2.2).property.2.1
  write x := by
    rw [valley_mid]
    exact column_mask (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2
  read x i := by
    rw [valley_mid]
    exact valley_rows (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2 i
  bit x := read_star (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2

theorem peak_ok : (peak small p r).Peak where
  horizontal x := by
    rw [peak_mid]
    exact (DiagramWindow.outgoing (x.1.corners x.2.1) _ x.2.2).property.1
  write x := by
    rw [peak_mid]
    exact row_mask (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2
  read x i := by
    rw [peak_mid]
    exact peak_rows (x.1.corners x.2.1) (x.1.cap_forced x.2.1) (x.1.board x.2.1 small p r) x.2.2 i
  bit _ := rfl

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Sites
