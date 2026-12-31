import Fourier.StaircaseMeetingBoxes

/-!
# The early matching uses just the small rectangle

Although the early matching was extracted by masking the ordinary
matching, it is exactly the list of partners in the active bit table
translated to the global coordinates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (z : First W s)

def partners (i : ℕ) : Finset Cell :=
  W.cells.toFinset.filter fun p =>
    p.1 = i ∧ ∃ h : p ∈ (RectangleSchedule.cells W.rows.size W.cols.size).map W.place.cell,
      z.2.bits ⟨W.place.recover p,W.place.recover_mem h⟩ = true

private theorem transported {f a : Frontier} {cs ds : List Cell}
    (ef : f = a) (es : cs = ds) (x : (grid s).Cut f cs) {p : Cell} (h : p ∈ cs) :
    (reindexCut s ef es x).bits ⟨p,es ▸ h⟩ = x.bits ⟨p,h⟩ := by
  subst a ds
  rfl

theorem active_bit {p : Cell}
    (h : p ∈ (RectangleSchedule.cells W.rows.size W.cols.size).map W.place.cell)
    (k : p ∈ W.cells ++ W.rest) :
    (W.before s z).bits ⟨p,k⟩ = z.2.bits ⟨W.place.recover p,W.place.recover_mem h⟩ := by
  let hs := congrArg (· ++ W.rest) W.shift_cells
  let a := W.place.put (W.view z.1) W.placed (ready_initial W.rows.size W.cols.size) z.2
  have hit : p ∈ W.place.table (RectangleSchedule.cells W.rows.size W.cols.size) :=
    List.mem_append_left _ h
  refine (transported W.start_frame hs a hit).trans ?_
  change W.place.sew (W.view z.1).bits z.2.bits ⟨p,hit⟩ = _
  rw [Slice.Place.sew,dif_pos h]

theorem inside_partners (i : ℕ) :
    partners W z i = ((first W).partners (W.before s z) i).filter (fun p => p ∈ W.cells) := by
  ext p
  simp only [partners,Position.partners,Finset.mem_filter,List.mem_toFinset,first]
  constructor
  · rintro ⟨hp,row,h,ok⟩
    have k := List.mem_append_left W.rest hp
    exact ⟨⟨k,k,row,(active_bit W z h k).trans ok⟩,hp⟩
  · rintro ⟨⟨k,_,row,ok⟩,hp⟩
    have h := W.shift_cells.symm ▸ hp
    exact ⟨hp,row,h,(active_bit W z h k).symm.trans ok⟩

theorem inner_partner (i : Fin n) :
    innerPartner W z i = pairSlot (partners W z i.val) := by
  have single := (first W).one_partner (W.before s z) i.isLt
  rw [innerPartner,Position.matching,inside_partners]
  rcases slot_cases single with empty|⟨p,eq⟩
  · rw [empty]
    simp [pairSlot]
  have mem : p ∈ (first W).partners (W.before s z) i.val := by rw [eq];simp
  obtain ⟨_,_,row,_⟩ := Finset.mem_filter.mp mem
  rw [eq]
  have inside : internal W i.val (p.1+1,p.2+1) ↔ p ∈ W.cells := by
    rw [cells,internal,Run.Inside,Run.Inside,Run.Inside,row]
    dsimp
    omega
  by_cases h : p ∈ W.cells
  · simp [Finset.sum_filter,h,pairSlot,inside.mpr h]
  · simp [Finset.sum_filter,h,pairSlot,mt inside.mp h]

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
