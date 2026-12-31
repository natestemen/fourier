import Fourier.StaircaseEndLabels

/-!
# Both constant-address strip passes

The emitted lists and their lengths depend only on the public band
parameters. All dependence on the exterior sector is in the order of
the input tag for these statements.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound
open RectangleSchedule.UnitGrid Sweep Strip CliffordT Equiv Finset YoungDiagram

variable {n b N p t u : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)

def enter (P : Words N p t b (tagWidth b) u) :=
  layers P (incoming W A d fit)

def leave (Q : Words N p t b (storeSize b) u) :=
  layers Q (outgoing W A d fit)

theorem enter_cost (P : Words N p t b (tagWidth b) u) :
    (enter W A d fit P).Priced (16*u*unit N p b) :=
  costs P _ (incoming_fits W A d fit)

theorem leave_cost (Q : Words N p t b (storeSize b) u) :
    (leave W A d fit Q).Priced (16*u*unit N p b) :=
  costs Q _ (outgoing_fits W A d fit)

theorem enter_at (P : Words N p t b (tagWidth b) u)
    (x : W.Packed Y A d) (a : Choice W Y A d x) :
    (enter W A d fit P).Old Y fit large
      (Profile.marked W Y A d x b a ∘ old W Y A d fit) x := by
  constructor
  · refine records P _ _ _ large (incoming_fits W A d fit true) ?_
    intro i hi
    have e := before W Y A d fit x a true i hi
    have h := cells_subset_iff.mpr ((W.old_cols Y A d fit x).valid i hi).le
    change Edge.Reads _ _ _ ((chain x i).cells ∆ (chain x (i+1)).cells) at e
    rw [symmDiff_of_le h] at e
    exact e
  · refine records P _ _ _ large (incoming_fits W A d fit false) ?_
    intro i hi
    have e := before W Y A d fit x a false i hi
    let r := W.runs A d false
    have eq : r-(i+1)+1 = r-i := by unfold r; omega
    have h := cells_subset_iff.mpr ((W.old_rows Y A d fit x).valid i hi).le
    change Edge.Reads _ _ _ ((x.shape (r-(i+1))).cells ∆ (x.shape (r-(i+1)+1)).cells) at e
    erw [eq,symmDiff_comm,symmDiff_of_le h] at e
    exact e

theorem leave_at (Q : Words N p t b (storeSize b) u) (x : W.Crossed Y A d) :
    (leave W A d fit Q).New Y fit large (newTag W Y A d b x ∘ new W Y A d fit) x := by
  constructor
  · refine records Q _ _ _ large (outgoing_fits W A d fit true) ?_
    intro i hi
    have e := after W Y A d fit x true i hi
    have h := cells_subset_iff.mpr ((W.new_cols Y A d fit x).valid i hi).le
    change Edge.Reads _ _ _ ((x.shape i).cells ∆ (x.shape (i+1)).cells) at e
    rw [symmDiff_of_le h] at e
    exact e
  · refine records Q _ _ _ large (outgoing_fits W A d fit false) ?_
    intro i hi
    have e := after W Y A d fit x false i hi
    let r := W.runs A d false
    let q := W.runs A d true
    have eq : r-(i+1)+q+1 = r-i+q := by unfold r; omega
    have h := cells_subset_iff.mpr ((W.new_rows Y A d fit x).valid i hi).le
    change Edge.Reads _ _ _ ((x.shape (r-(i+1)+q)).cells ∆ (x.shape (r-(i+1)+q+1)).cells) at e
    erw [eq,symmDiff_comm,symmDiff_of_le h] at e
    exact e

end Fourier.Staircase.Profile.EdgeScan.Reserve
