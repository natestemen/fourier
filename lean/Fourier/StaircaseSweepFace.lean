import Fourier.StaircaseSweepPlace

/-!
# The two exposed runs of a staircase meeting

Evaluate their permutations at the exit using the physical skew action.
The column calculation reads the same kernel through the reversed path.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Edge Strip Young

variable {n i k : ℕ} (W : Tile n) (c : Bool) {s : Orientation}

def edges := if c then UnitGrid.turn W.exit else W.exit
def waiting := if c then transposed W.rest else W.rest

def face (s : Orientation) : W.LabelAt s ≃ (grid s).Cut (W.edges c) (W.waiting c) := by
  cases c
  · exact Equiv.refl _
  · exact reflected s _ _

theorem face_bits {x y : W.LabelAt s} (h : x.bits = y.bits) :
    (W.face c s x).bits = (W.face c s y).bits := by
  cases c
  · exact h
  · exact congrArg (Mirror.canonical W.exit W.rest).tableFlip h

private theorem row_inside (p q : Frontier) {l h : ℕ} (lo : l ≤ i) (hi : i < h) :
    (p ++ rowList l h ++ q)[p.length+(h-(i+1))]? = some (row i) := by
  rw [List.append_assoc,List.getElem?_append_right (by omega),Nat.add_sub_cancel_left,
    List.getElem?_append_left (by simp [rowList];omega)]
  rw [rowList,List.getElem?_reverse (by simp;omega),List.getElem?_map]
  simp only [List.length_map,List.length_range']
  rw [List.getElem?_eq_getElem (by simp;omega),Option.map_some,List.getElem_range']
  congr 2
  omega

theorem edge_at (lo : (W.side c).lo ≤ i) (hi : i < (W.side c).hi) :
    (W.edges c)[n-(i+1)+W.height c]? = some (row i) := by
  cases c
  · change W.rows.lo ≤ i at lo
    change i < W.rows.hi at hi
    have h := row_inside (W.pre ++ colList W.cols.lo W.cols.hi) W.post lo hi
    rw [show (W.pre ++ colList W.cols.lo W.cols.hi).length+(W.rows.hi-(i+1)) =
        n-(i+1)+W.cols.hi by
      have := W.rows.bound
      have := W.cols.order
      rw [List.length_append,W.start,colList,List.length_map,List.length_range']
      omega] at h
    exact h
  · change W.cols.lo ≤ i at lo
    change i < W.cols.hi at hi
    let p := UnitGrid.turn W.post ++ colList W.rows.lo W.rows.hi
    have h := row_inside p (UnitGrid.turn W.pre) lo hi
    have e : p.length = n-W.cols.hi+W.rows.hi := by
      have := W.rows.order
      simp only [p,List.length_append,turn_length,W.high.size,colList,List.length_map,List.length_range']
      omega
    rw [show p.length+(W.cols.hi-(i+1)) = n-(i+1)+W.rows.hi by
      have := W.cols.bound
      omega] at h
    change (UnitGrid.turn W.exit)[n-(i+1)+W.rows.hi]? = _
    simpa only [Frame.exit,turn_append,turn_rowList,turn_colList,p,List.append_assoc] using h

private theorem append_cols {a b u v z : ℕ} {p : Frontier} (w : Weave a b u v p)
    (h : v ≤ z) : Weave a b u z (p ++ colList v z) := by
  simpa only [turn_append,turn_turn,turn_rowList] using (w.mirror.prepend_rows h).mirror

theorem matrix_entry (g : GroupN (W.side c).size) (x y : W.LabelAt s) :
    (W.side c).slots.anyCarrier (axis c) s W.finish g (Pi.single x 1) y =
      ((W.side c).slots.rowBand s (W.height_le c) g).kernel.coeff
        (W.face c s y) (W.face c s x) := by
  cases c
  · have h := W.rows.slots.common_row s g W.cols.bound (append_cols W.low W.cols.order) W.high
    apply (congrFun (h W.finish (Pi.single x 1)) y).trans
    change (W.rows.slots.rowBand s W.cols.bound g).kernel.act (Pi.single x 1) y =
      (W.rows.slots.rowBand s W.cols.bound g).kernel.coeff y x
    simp [BandKernel.act,Pi.single_apply]
  · have h := W.cols.slots.common_column s g W.rows.bound W.low
      (W.high.prepend_rows W.rows.order)
    have eq : W.cols.slots.ColumnLocal s g (W.cols.slots.rowBand s W.rows.bound g).kernel
        W.exit := by simpa only [Frame.exit,List.append_assoc] using h
    apply (congrFun (eq W.finish (Pi.single x 1)) y).trans
    change (W.cols.slots.rowBand s W.rows.bound g).kernel.columnAct (Pi.single x 1) y =
      (W.cols.slots.rowBand s W.rows.bound g).kernel.coeff (reflected s _ _ y) (reflected s _ _ x)
    simp [BandKernel.columnAct,BandKernel.columnCoeff_eq,Pi.single_apply]

end Fourier.Staircase.Sweep.Tile
