import Fourier.StaircaseEndPermutation

/-!
# Addresses of both public endpoint tapes

The entrance traverses columns after the rows. The exit traverses them
before the rows. Each list below is a function of public band parameters.
The incoming matching suffix is preserved by the permutation.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound
open RectangleSchedule.UnitGrid Sweep Strip CliffordT Equiv Finset YoungDiagram

variable {n b N p t u : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b)

def incoming : Rows W A d b (tagWidth b) :=
  fun c i hi => extend (edge (count W A d fit (ready_initial _ _))
    (Factor.port W A d c ⟨i,hi⟩))

def outgoing : Rows W A d b (storeSize b) :=
  fun c i hi => edge (count W A d fit (Slice.Place.end_ready _ _))
    (LocalRows.address W A d c ⟨i,hi⟩)

theorem address (c : Bool) (i : Fin (W.runs A d c)) :
    (LocalRows.atEnd W A d).get (LocalRows.address W A d c i) =
      if c then .col i.val else .row i.val := by
  let r := W.runs A d false
  let q := W.runs A d true
  apply Option.some.inj
  rw [List.get_eq_getElem,← List.getElem?_eq_getElem]
  cases c
  · have e := seam_row q q i.isLt
    rw [show seam r q q = finalPath r q by simp [RectangleSchedule.seam,finalPath]] at e
    exact e
  · change (finalPath r q)[i.val]? = some (.col i.val)
    rw [finalPath,List.getElem?_append_left (by simp [cols,q,i.isLt])]
    simp [cols,q,i.isLt]

theorem incoming_fits : Fits (incoming W A d fit) := by
  intro c i hi
  change (layout W A d).capacity ((Factor.frontList W A d).get (Factor.port W A d c ⟨i,hi⟩)) ≤ _
  rw [Factor.identifies]
  cases c <;> exact le_rfl

theorem outgoing_fits : Fits (outgoing W A d fit) := by
  intro c i hi
  change (layout W A d).capacity ((LocalRows.atEnd W A d).get (LocalRows.address W A d c ⟨i,hi⟩)) ≤ _
  rw [address]
  cases c <;> exact le_rfl

def old : Perm (Fin (tagWidth b)) :=
  join (perm (degree W Y A d) (Factor.bound W Y A d fit)
    (count W A d fit (ready_initial _ _)) (RectangleSchedule.cells (W.runs A d false) (W.runs A d true)))
    (Equiv.refl _)

def new : Perm (Fin (storeSize b)) :=
  perm (degree W Y A d) (LocalRows.room W Y A d fit)
    (count W A d fit (Slice.Place.end_ready _ _)) []

theorem before (x : W.Packed Y A d) (a : Choice W Y A d x) (c : Bool) (i : ℕ)
    (hi : i < W.runs A d c) :
    (incoming W A d fit c i hi).Reads
      (Profile.marked W Y A d x b a ∘ old W Y A d fit)
      (Sweep.sign d c) (Store.change x (Factor.port W A d c ⟨i,hi⟩).val) := by
  erw [Profile.marked,old,join_read,perm_code]
  have h := marked (ready_initial _ _) ((W.packed_le Y A d).trans fit)
    (count W A d fit (ready_initial _ _)) x (Factor.port W A d c ⟨i,hi⟩) (degree W Y A d) (mask W Y A d x b a)
  have e : (layout W A d).sign ((Factor.frontList W A d).get (Factor.port W A d c ⟨i,hi⟩))
      = Sweep.sign d c := by rw [Factor.identifies];cases c <;> rfl
  rw [← e]
  exact h

theorem after (x : W.Crossed Y A d) (c : Bool) (i : ℕ) (hi : i < W.runs A d c) :
    (outgoing W A d fit c i hi).Reads (newTag W Y A d b x ∘ new W Y A d fit)
      (Sweep.sign d c) (Store.change x (LocalRows.address W A d c ⟨i,hi⟩).val) := by
  erw [newTag,new,perm_code]
  have e : (layout W A d).sign ((LocalRows.atEnd W A d).get (LocalRows.address W A d c ⟨i,hi⟩))
      = Sweep.sign d c := by rw [address];cases c <;> rfl
  rw [← e]
  exact reads (Slice.Place.end_ready _ _) ((W.packed_le Y A d).trans fit)
    (count W A d fit (Slice.Place.end_ready _ _)) x _ (degree W Y A d)

end Fourier.Staircase.Profile.EdgeScan.Reserve
