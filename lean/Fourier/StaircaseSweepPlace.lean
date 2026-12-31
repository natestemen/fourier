import Fourier.StaircaseSweepTile

/-!
# Restricting a staircase meeting to its active letters

The shapes at the exterior ends and all unprocessed matches stay in
the assignment. The retained letters are counted using those matches.
The contracted rectangle always has one row and one column.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Slice
open RectangleSchedule.UnitGrid.Arbitrary RectangleSchedule.UnitGrid.Chunks
open RectangleSchedule.Geometry Young Young.Cut.Panel Strip

variable {n : ℕ} (W : Tile n) (s : Orientation)

def place : Place n W.rows.size W.cols.size where
  i := W.rows.lo
  j := W.cols.lo
  pre := W.pre
  post := W.post
  tail := W.rest
  fit := W.rows.fit
  start := W.start

theorem shift_rows : (rows W.rows.size).map W.place.edge =
    rowList W.rows.lo W.rows.hi := by
  simp only [rowList,Run.size_eq,rows,List.range'_eq_map_range,List.map_reverse,List.map_map]
  rfl

theorem shift_cols : (cols W.cols.size).map W.place.edge =
    colList W.cols.lo W.cols.hi := by
  simp only [colList,Run.size_eq,cols,List.range'_eq_map_range,List.map_map]
  rfl

theorem shift_cells : (cells W.rows.size W.cols.size).map W.place.cell = W.cells := by
  simp only [RectangleSchedule.cells,RectangleSchedule.column,List.map_flatMap,Frame.cells,Chunks.square,Chunks.stripe,Run.size_eq,
    List.range'_eq_map_range,List.flatMap_map,List.map_map,Function.comp_def]
  rfl

theorem start_frame : W.place.frame (initial W.rows.size W.cols.size) = W.entry := by
  rw [Place.frame,initial,List.map_append,shift_rows,shift_cols]
  simp only [place,Frame.entry,List.append_assoc]

theorem end_frame : W.place.frame (finalPath W.rows.size W.cols.size) = W.exit := by
  rw [Place.frame,finalPath,List.map_append,shift_rows,shift_cols]
  simp only [place,Frame.exit,List.append_assoc]

theorem placed : W.place.Valid := by
  constructor
  · rw [W.start_frame];exact W.reach.nodup
  · rw [Place.table,W.shift_cells];exact W.reach.distinct

variable {s} (Y : W.place.Exit s)

def incoming (w : W.Source s) :=
  w ∘ reindexCut s W.start_frame (congrArg (· ++ W.rest) W.shift_cells) ∘
    W.place.put Y W.placed (ready_initial W.rows.size W.cols.size)

def outgoing (w : W.Target s) :=
  w ∘ reindexCut s W.end_frame (rfl : W.rest = W.rest) ∘
    W.place.put Y W.placed (Place.end_ready W.rows.size W.cols.size)

theorem restricted (w : W.Source s) :
    W.outgoing Y (W.ordinary s w) =
      Geometry.rectangle (W.place.signs Y) (W.incoming Y w) := by
  have h := reindex_circuit s W.start_frame W.end_frame W.shift_cells W.reach
    (W.place.lift_path (schedule W.rows.size W.cols.size)) W.route W.placed.1 W.placed.2 w
  unfold outgoing ordinary
  rw [← Function.comp_assoc,h]
  exact W.place.path_restrict Y W.placed (schedule _ _) (ready_initial _ _) (Place.end_ready _ _) _

abbrev top := (W.place.active Y).rank W.cols.size

theorem balance : W.top Y = rowRank (W.place.active Y) W.rows.size :=
  Slice.balance (W.place.innerEnd Y)

theorem thin (e : Edge) : (W.place.active Y).capacity e ≤ 1 := Nat.sub_le _ _

def legRank (c : Bool) : ℕ → ℕ :=
  if c then (W.place.active Y).rank else rowRank (W.place.active Y)

theorem leg_mono (c : Bool) : Monotone (W.legRank Y c) := by
  cases c
  · exact rowRank_mono _
  · exact rank_mono _

theorem leg_step (c : Bool) (i : ℕ) : W.legRank Y c (i+1) ≤ W.legRank Y c i + 1 := by
  cases c
  · change rowRank _ (i+1) ≤ rowRank _ i + 1
    rw [rowRank];exact Nat.add_le_add_left (W.thin Y _) _
  · change (W.place.active Y).rank (i+1) ≤ (W.place.active Y).rank i + 1
    rw [Geometry.rank];exact Nat.add_le_add_left (W.thin Y _) _

theorem leg_top (c : Bool) : W.legRank Y c (W.side c).size = W.top Y := by
  cases c
  · exact (W.balance Y).symm
  · rfl

def retained (c : Bool) : Retained (W.side c).size (W.top Y) where
  p := W.legRank Y c
  step i _ := ⟨W.leg_mono Y c (Nat.le_succ i),W.leg_step Y c i⟩
  fit := (W.leg_top Y c).le

def contracted (d : Orientation) : Geometry where
  left := (W.place.active Y).left
  right := (W.place.active Y).right
  capacity
    | .row _ => (W.retained Y false).count
    | .col _ => (W.retained Y true).count
  sign
    | .row _ => DiagramWindow.dualSign d
    | .col _ => d

theorem opposite (d : Orientation) : (W.contracted Y d).Opposite 1 1 :=
  fun _ _ _ _ => rfl

theorem apex (d : Orientation) : (W.contracted Y d).rank 1 = W.top Y := by
  have h := W.leg_mono Y true (Nat.zero_le (W.side true).size)
  exact (Nat.add_sub_of_le h).trans (W.leg_top Y true)

theorem reverse_apex (d : Orientation) : rowRank (W.contracted Y d) 1 = W.top Y := by
  have h := W.leg_mono Y false (Nat.zero_le (W.side false).size)
  exact (Nat.add_sub_of_le h).trans (W.leg_top Y false)

end Fourier.Staircase.Sweep.Tile
