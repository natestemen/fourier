import Fourier.StaircaseProfileSensor

/-!
# Public scan addresses for the two sides of the valley

The incoming frontier traverses rows in reverse and columns in
forward order. The incidence geometry gives both the allocated
width and the short length at every one of these addresses.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.Factor
open CliffordT Sweep Strip YoungDiagram Finset
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

variable {b n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation)

abbrev frontList := initial (W.runs A d false) (W.runs A d true)

def port (c : Bool) (i : Fin (W.runs A d c)) : Fin (frontList W A d).length :=
  ⟨if c then W.runs A d false + i.val else W.runs A d false - (i.val+1),by
    cases c <;> simp [frontList,initial,rows,cols]; omega⟩

theorem identifies (c : Bool) (i : Fin (W.runs A d c)) :
    (frontList W A d).get (port W A d c i) = if c then .col i.val else .row i.val := by
  let r := W.runs A d false
  let q := W.runs A d true
  apply Option.some.inj
  rw [List.get_eq_getElem,← List.getElem?_eq_getElem]
  cases c
  · have e := seam_row q 0 i.isLt
    rw [show seam r q 0 = initial r q by simp [RectangleSchedule.seam,initial,cols,List.range_eq_range']] at e
    exact e
  · change (initial r q)[r+i.val]? = some (.col i.val)
    rw [initial,List.getElem?_append_right (by simp [rows])]
    simp [rows,cols,q,i.isLt]

theorem port_bound (c : Bool) (i : Fin (W.runs A d c)) :
    (W.bundle Y A d).capacity ((frontList W A d).get (port W A d c i)) ≤ W.reserved A d c i.val := by
  rw [identifies]
  cases c <;> exact W.degree_bound Y A d _ _

variable (fit : n ≤ b) (x : W.Packed Y A d)

include fit in
theorem port_length (c : Bool) (i : Fin (W.runs A d c)) :
    (Store.change x (port W A d c i).val).card = short W Y A d x c i.val := by
  cases c
  · let r := W.runs A d false
    have eq : r-(i.val+1)+1 = r-i.val := by unfold r; omega
    have h := cells_subset_iff.mpr ((W.old_rows Y A d fit x).valid i.val i.isLt).le
    change ((x.shape (r-(i.val+1))).cells ∆ (x.shape (r-(i.val+1)+1)).cells).card = _
    erw [eq,symmDiff_comm,symmDiff_of_le h,card_sdiff_of_subset h]
    rfl
  · have h := cells_subset_iff.mpr ((W.old_cols Y A d fit x).valid i.val i.isLt).le
    change ((chain x i.val).cells ∆ (chain x (i.val+1)).cells).card = _
    rw [symmDiff_of_le h,card_sdiff_of_subset h]
    rfl

include fit in
theorem bound : Store.count (W.bundle Y A d) (frontList W A d) ≤ 2*b :=
  Store.count_bound (ready_initial _ _) ((W.packed_le Y A d).trans fit) (W.bundle_balance Y A d)

def scans (c : Bool) : Scans (sizeBits b) (tagWidth b) (W.runs A d c) (W.reserved A d c) :=
  fun i => Sensor.instrument (bound W Y A d fit) (port W A d c i) (port_bound W Y A d c i)

theorem reports (a : Choice W Y A d x) (c : Bool) (i : Fin (W.runs A d c)) :
    (scans W Y A d fit c i).Reports (marked W Y A d x b a) (short W Y A d x c i.val) := by
  rw [← port_length W Y A d fit x c i]
  exact Sensor.reports (bound W Y A d fit) _ (port_bound W Y A d c i)
    x (mask W Y A d x b a) (ready_initial _ _) ((W.packed_le Y A d).trans fit)

end Fourier.Staircase.Profile.Factor
