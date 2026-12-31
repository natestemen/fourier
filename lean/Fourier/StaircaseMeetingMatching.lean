import Fourier.StaircaseMeetingDoor

/-!
# Which entries of the ordinary matching belong to the sector tag?

There is at most one partner in each row. That entry is removed
precisely when its row belongs to this band and its one-based column
falls in the public column interval. On the far side of the sweep
every row of the matching is already exterior.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip

variable {n b : ℕ} {s : Orientation} (W : Tile n)

def first : Position n := ⟨_,_,W.reach⟩
def last : Position n := ⟨_,_,W.finish⟩

theorem cells (p : Cell) :
    p ∈ W.cells ↔ W.rows.Inside p.1 ∧ W.cols.Inside p.2 := by
  rcases p with ⟨i,j⟩
  rw [← W.shift_cells,List.mem_map]
  simp only [mem_cells,Run.Inside,Run.hi,Slice.Place.cell,Tile.place,Prod.mk.injEq]
  constructor
  · rintro ⟨a,h,eq⟩
    omega
  · intro h
    exact ⟨(i-W.rows.lo,j-W.cols.lo),by dsimp;omega,by dsimp;omega⟩

private theorem reindexed {f a : Frontier} {cs ds : List Cell}
    (ef : f = a) (es : cs = ds) (x : (grid s).Cut f cs) {p : Cell} (h : p ∈ cs) :
    (reindexCut s ef es x).bits ⟨p,es ▸ h⟩ = x.bits ⟨p,h⟩ := by
  subst a ds
  rfl

variable (z : First W s) (y : Last W s)

theorem tail_unchanged {p : Cell} (h : p ∈ W.rest) :
    (W.before s z).bits ⟨p,List.mem_append_right _ h⟩ = (W.view z.1).bits ⟨p,h⟩ := by
  let hs := (congrArg (· ++ W.rest) W.shift_cells)
  let a := W.place.put (W.view z.1) W.placed (ready_initial W.rows.size W.cols.size) z.2
  have ht : p ∈ W.place.tail := h
  have hit : p ∈ W.place.table (RectangleSchedule.cells W.rows.size W.cols.size) :=
    List.mem_append_right _ ht
  exact (reindexed W.start_frame hs a hit).trans
    (W.place.sew_tail (W.view z.1).bits z.2.bits W.placed.2 ht)

theorem last_match :
    (last W).matching (W.after s y) = (frame W).matching (W.view y.1) := by
  have e : (W.after s y).bits = (W.view y.1).bits :=
    (reindex_bits s W.end_frame (W.place.put (W.view y.1) W.placed (Slice.Place.end_ready _ _) y.2)).trans
      (W.place.sew_nil _ y.2.bits)
  funext i
  apply congrArg pairSlot
  ext p
  simp only [Position.partners,Finset.mem_filter,List.mem_toFinset,last,frame,e]

theorem subset (j : ℕ) :
    (frame W).partners (W.view z.1) j =
    ((first W).partners (W.before s z) j).filter (fun p => p ∉ W.cells) := by
  ext p
  have disj := (List.nodup_append.mp W.reach.distinct).2.2
  simp only [Position.partners,Finset.mem_filter,List.mem_toFinset,first,frame]
  constructor
  · rintro ⟨hp,h,eq,bits⟩
    exact ⟨⟨List.mem_append_right _ hp,List.mem_append_right _ h,eq,(tail_unchanged W z hp).trans bits⟩,
      fun f => disj _ f _ hp rfl⟩
  · rintro ⟨⟨hp,h,eq,bits⟩,out⟩
    have tail := (List.mem_append.mp hp).resolve_left out
    exact ⟨tail,tail,eq,(tail_unchanged W z tail).symm.trans bits⟩

def internal (i : ℕ) (p : Cell) : Prop :=
  W.rows.Inside i ∧ W.cols.lo < p.2 ∧ p.2 ≤ W.cols.hi

def outsidePair (i : ℕ) (p : Cell) := if internal W i p then (0,0) else p

theorem first_match (i : Fin n) :
    (frame W).matching (W.view z.1) i =
      outsidePair W i.val ((first W).matching (W.before s z) i) := by
  have single := (first W).one_partner (W.before s z) i.isLt
  rw [Position.matching,subset,Position.matching]
  rcases slot_cases single with empty|⟨p,eq⟩
  · rw [empty]
    simp [outsidePair,pairSlot];intro _;rfl
  have mem : p ∈ (first W).partners (W.before s z) i.val := by rw [eq];simp
  obtain ⟨_,_,row,_⟩ := Finset.mem_filter.mp mem
  rw [eq]
  have inside : internal W i.val (p.1+1,p.2+1) ↔ p ∈ W.cells := by
    rw [cells,internal,Run.Inside,Run.Inside,Run.Inside,row]
    dsimp
    omega
  by_cases h : p ∈ W.cells
  · simp [Finset.sum_filter,h,pairSlot,outsidePair,inside.mpr h];rfl
  · simp [Finset.sum_filter,h,pairSlot,outsidePair,mt inside.mp h]

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
