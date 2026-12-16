import Fourier.SliceTransfer

/-!
# Exact placement of a saved-shape window

These are equalities of the actual frontier and table orders. All
bounds also apply when either slice has length zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Edge Geometry Strip Slice Arbitrary
variable {n b : ℕ} (W : Window n b)

abbrev rowsN := W.task.1.hi - W.task.1.lo
abbrev colsN := W.task.2.hi - W.task.2.lo

def place : Place n W.rowsN W.colsN where
  i := W.task.1.lo
  j := W.task.2.lo
  pre := colList 0 W.task.2.lo ++ rowList W.task.1.hi n
  post := rowList 0 W.task.1.lo ++ colList W.task.2.hi n
  tail := W.rest
  fit := by rw [rowsN,Nat.add_sub_of_le W.legal.xl];exact W.legal.xr
  start := by
    rw [rowsN,Nat.add_sub_of_le W.legal.xl]
    simp [colList,rowList,Nat.add_comm]

theorem shift_rows : (rows W.rowsN).map W.place.edge =
    rowList W.task.1.lo W.task.1.hi := by
  simp only [rowList,rows,List.range'_eq_map_range,List.map_reverse,List.map_map]
  rfl

theorem shift_cols : (cols W.colsN).map W.place.edge =
    colList W.task.2.lo W.task.2.hi := by
  simp only [colList,cols,List.range'_eq_map_range,List.map_map]
  rfl

theorem shift_cells : (cells W.rowsN W.colsN).map W.place.cell = batch W.task := by
  simp only [cells,column,List.map_flatMap,batch,square,stripe,List.range'_eq_map_range,
    List.flatMap_map,List.map_map,Function.comp_def]
  rfl

theorem start_frame : W.place.frame (initial W.rowsN W.colsN) = before n W.task := by
  rw [Place.frame,initial,List.map_append,shift_rows,shift_cols]
  simp only [place,before,cut,List.append_assoc]
  rw [← List.append_assoc (rowList _ _),rowList_join W.legal.xl W.legal.xr]

theorem end_frame : W.place.frame (finalPath W.rowsN W.colsN) = after n W.task := by
  rw [Place.frame,finalPath,List.map_append,shift_rows,shift_cols]
  simp only [place,after,cut,List.append_assoc]
  rw [← List.append_assoc (rowList W.task.1.lo _),rowList_join (Nat.zero_le _) W.legal.xl]

theorem placed : W.place.Valid := by
  constructor
  · rw [W.start_frame];exact W.reach.nodup
  · rw [Place.table,W.shift_cells];exact W.reach.distinct

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
