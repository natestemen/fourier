import Fourier.StaircaseSweepFiber

/-!
# The two exit fibers in each exterior assignment

Either tableau may vary independently after its initial filling.
Realizing both by the same sewing map fixes every exterior step,
the opposite leg and the entire pending table.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Slice Young Strip Contents Young.StripSeed Young.Cut.Panel

variable {n i : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    {T : Fill (W.place.active Y).right} {U : Fill (W.place.active Y).left}
    {A : Shape (W.top Y)} {X Z : Tableau A}
    (hx : Extends T X) (hz : Extends U Z)

def realize (hx : Extends T X) (hz : Extends U Z) : W.LabelAt s :=
  reindexCut s W.end_frame rfl
    (W.place.put Y W.placed (Place.end_ready W.rows.size W.cols.size)
      (Slice.word (W.balance Y) (W.thin Y) hx hz))

theorem realize_bits : (W.realize Y hx hz).bits = Y.bits := by
  rw [realize,reindex_bits]
  exact W.place.sew_nil Y.bits (Slice.word (W.balance Y) (W.thin Y) hx hz).bits

theorem realize_inner (hi : i ≤ W.rows.size+W.cols.size) :
    (W.realize Y hx hz).shape (W.pre.length+i) =
      (Slice.word (W.balance Y) (W.thin Y) hx hz).shape i := by
  change (W.realize Y hx hz).shape (W.place.pre.length+i) = _
  rw [realize,reindex_shape,Place.value _ _ _ _ _ hi]

theorem realize_outer (h : i ≤ W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ i) :
    (W.realize Y hx hz).shape i = Y.shape i := by
  rw [realize,reindex_shape]
  exact W.place.outer Y _ (Place.end_length W.rows.size W.cols.size) h

theorem row_at (hi : i ≤ W.rows.size) :
    (W.realize Y hx hz).shape (W.pre.length+(W.rows.size-i+W.cols.size)) =
      path X (rowRank (W.place.active Y) i) := by
  rw [W.realize_inner Y hx hz (by omega),word_rows _ _ _ _ hi]

theorem col_at (hi : i ≤ W.cols.size) :
    (W.realize Y hx hz).shape (W.pre.length+i) =
      path Z ((W.place.active Y).rank i) := by
  rw [W.realize_inner Y hx hz (by omega),word_cols _ _ _ _ hi]

def rowFiber (T : Fill (W.place.active Y).right) (hz : Extends U Z) :
    W.Fiber false s T A where
  rank := W.retained Y false
  base := rfl
  x R := W.realize Y R.property hz
  bits R S := (W.realize_bits Y R.property hz).trans (W.realize_bits Y S.property hz).symm
  reads R i hi := by
    change i ≤ W.rows.size at hi
    change (W.realize Y R.property hz).shape (n-(W.rows.lo+i)+W.cols.hi) = _
    have := W.rows.fit
    rw [show n-(W.rows.lo+i)+W.cols.hi = W.pre.length+(W.rows.size-i+W.cols.size) by
      rw [W.start]; unfold Run.hi; omega]
    exact W.row_at Y R.property hz hi
  away R S t h := by
    change t ≤ n-W.rows.hi+W.cols.hi ∨ n-W.rows.lo+W.cols.hi ≤ t at h
    change (W.realize Y R.property hz).shape t = (W.realize Y S.property hz).shape t
    by_cases ext : t ≤ W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ t
    · rw [W.realize_outer Y _ _ ext,W.realize_outer Y _ _ ext]
    let j := t-W.pre.length
    have p := W.start
    have := W.rows.fit
    have hj : j ≤ W.cols.size := by unfold j; unfold Run.hi at *; omega
    have e : t = W.pre.length + j := by unfold j;omega
    rw [e,W.col_at Y _ _ hj,W.col_at Y _ _ hj]

def colFiber (U : Fill (W.place.active Y).left) (hx : Extends T X) :
    W.Fiber true s U A where
  rank := W.retained Y true
  base := rfl
  x R := W.realize Y hx R.property
  bits R S := (W.realize_bits Y hx R.property).trans (W.realize_bits Y hx S.property).symm
  reads R i hi := by
    change i ≤ W.cols.size at hi
    change (W.realize Y hx R.property).shape (W.exit.length-(n-(W.cols.lo+i)+W.rows.hi)) = _
    rw [W.finish.shuffle.2.2]
    have := W.rows.bound
    have := W.cols.fit
    rw [show n+n-(n-(W.cols.lo+i)+W.rows.hi) = W.pre.length+i by rw [W.start]; omega]
    exact W.col_at Y hx R.property hi
  away R S t h := by
    change t ≤ n-W.cols.hi+W.rows.hi ∨ n-W.cols.lo+W.rows.hi ≤ t at h
    change (W.realize Y hx R.property).shape (W.exit.length-t) =
      (W.realize Y hx S.property).shape (W.exit.length-t)
    rw [W.finish.shuffle.2.2]
    by_cases ext : n+n-t ≤ W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ n+n-t
    · rw [W.realize_outer Y _ _ ext,W.realize_outer Y _ _ ext]
    have p := W.start
    have := W.rows.fit
    have := W.cols.fit
    let j := W.pre.length+(W.rows.size+W.cols.size)-(n+n-t)
    have hj : j ≤ W.rows.size := by unfold j;unfold Run.hi at *;omega
    have e : n+n-t = W.pre.length+(W.rows.size-j+W.cols.size) := by unfold j at *;omega
    rw [e,W.row_at Y _ _ hj,W.row_at Y _ _ hj]

end Fourier.Staircase.Sweep.Tile
