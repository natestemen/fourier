import Fourier.SingletonLeg

/-!
# Reading both legs in an actual exterior sector

Sew the local endpoint word back into its original global cut. The
exterior paths remain literally the same; the opposite tableau fixes the
other leg of the inner path. This supplies the two tableau fibers needed
for the signed restriction.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Young Strip Contents Young.StripSeed Young.Cut.Panel Slice

variable {n b i : ℕ} {s : Orientation} (W : Window n b) (Y : W.place.Exit s)
    {T : Fill (W.place.active Y).right} {U : Fill (W.place.active Y).left}
    {A : Shape (W.top Y)} {X Z : Tableau A}
    (hx : Extends T X) (hz : Extends U Z)

def realize (hx : Extends T X) (hz : Extends U Z) : W.LabelAt s :=
  reindexCut s W.end_frame rfl (W.place.put Y W.placed (Place.end_ready W.rowsN W.colsN)
    (Slice.word (W.balance Y) (W.thin Y) hx hz))

theorem realize_bits : (W.realize Y hx hz).bits = Y.bits := by
  rw [realize,reindex_bits]
  exact W.place.sew_nil Y.bits (Slice.word (W.balance Y) (W.thin Y) hx hz).bits

theorem realize_inner (hi : i ≤ W.rowsN+W.colsN) :
    (W.realize Y hx hz).shape (W.place.pre.length+i) =
      (Slice.word (W.balance Y) (W.thin Y) hx hz).shape i := by
  rw [realize,reindex_shape,Place.value _ _ _ _ _ hi]

theorem realize_outer (h : i ≤ W.place.pre.length ∨
    W.place.pre.length+(W.rowsN+W.colsN) ≤ i) : (W.realize Y hx hz).shape i = Y.shape i := by
  rw [realize,reindex_shape]
  exact W.place.outer Y _ (Place.end_length W.rowsN W.colsN) h

theorem pre_length : W.place.pre.length = n-W.task.1.hi+W.task.2.lo := by
  simp [place,colList,rowList,Nat.add_comm]

theorem row_at (hi : i ≤ W.rowsN) :
    (W.realize Y hx hz).shape (W.place.pre.length+(W.rowsN-i+W.colsN)) =
      path X (rowRank (W.place.active Y) i) := by
  rw [W.realize_inner Y hx hz (by omega),word_rows _ _ _ _ hi]

theorem col_at (hi : i ≤ W.colsN) :
    (W.realize Y hx hz).shape (W.place.pre.length+i) =
      path Z ((W.place.active Y).rank i) := by
  rw [W.realize_inner Y hx hz (by omega),word_cols _ _ _ _ hi]

theorem row_face (hi : i ≤ W.rowsN) :
    (W.face false s (W.realize Y hx hz)).shape (n-((W.side false).lo+i)+W.height false) =
      path X (W.legRank false Y i) := by
  change (W.realize Y hx hz).shape (n-(W.task.1.lo+i)+W.task.2.hi) = _
  have xl := W.legal.xl
  have xr := W.legal.xr
  have yl := W.legal.yl
  rw [show n-(W.task.1.lo+i)+W.task.2.hi = W.place.pre.length+(W.rowsN-i+W.colsN) by
    rw [W.pre_length]; unfold rowsN colsN at *;omega]
  exact W.row_at Y hx hz hi

theorem col_face (hi : i ≤ W.colsN) :
    (W.face true s (W.realize Y hx hz)).shape (n-((W.side true).lo+i)+W.height true) =
      path Z (W.legRank true Y i) := by
  have yl := W.legal.yl
  have yr := W.legal.yr
  rw [W.face_at true _ (by change W.task.2.lo + i ≤ n; unfold colsN at hi;omega)]
  change (W.realize Y hx hz).shape (n-W.task.1.hi+(W.task.2.lo+i)) = _
  rw [← Nat.add_assoc,← W.pre_length]
  exact W.col_at Y hx hz hi

def rowLeg (T : Fill (W.place.active Y).right) (hz : Extends U Z) :
    W.Leg false Y T A where
  start := rfl
  x R := W.realize Y R.property hz
  bits R S := (W.realize_bits Y R.property hz).trans (W.realize_bits Y S.property hz).symm
  chain R _ hi := W.row_face Y R.property hz hi
  away R S t h := by
    change t ≤ n-W.task.1.hi+W.task.2.hi ∨ n-W.task.1.lo+W.task.2.hi ≤ t at h
    change (W.realize Y R.property hz).shape t = (W.realize Y S.property hz).shape t
    by_cases ext : t ≤ W.place.pre.length ∨ W.place.pre.length+(W.rowsN+W.colsN) ≤ t
    · rw [W.realize_outer Y _ _ ext,W.realize_outer Y _ _ ext]
    have p := W.pre_length
    have xl := W.legal.xl
    have xr := W.legal.xr
    have yl := W.legal.yl
    let j := t-W.place.pre.length
    have hj : j ≤ W.colsN := by unfold j;unfold rowsN colsN at *;omega
    have e : t = W.place.pre.length + j := by unfold j;omega
    rw [e,W.col_at Y _ _ hj,W.col_at Y _ _ hj]

def colLeg (U : Fill (W.place.active Y).left) (hx : Extends T X) :
    W.Leg true Y U A where
  start := rfl
  x R := W.realize Y hx R.property
  bits R S := (W.realize_bits Y hx R.property).trans (W.realize_bits Y hx S.property).symm
  chain R _ hi := W.col_face Y hx R.property hi
  away R S t h := by
    change t ≤ n-W.task.2.hi+W.task.1.hi ∨ n-W.task.2.lo+W.task.1.hi ≤ t at h
    change (W.realize Y hx R.property).shape ((after n W.task).length-t) =
      (W.realize Y hx S.property).shape ((after n W.task).length-t)
    rw [W.finish.shuffle.2.2]
    by_cases ext : n+n-t ≤ W.place.pre.length ∨ W.place.pre.length+(W.rowsN+W.colsN) ≤ n+n-t
    · rw [W.realize_outer Y _ _ ext,W.realize_outer Y _ _ ext]
    have p := W.pre_length
    have xr := W.legal.xr
    have yl := W.legal.yl
    have yr := W.legal.yr
    let j := W.place.pre.length+(W.rowsN+W.colsN)-(n+n-t)
    have hj : j ≤ W.rowsN := by unfold j;unfold rowsN colsN at *;omega
    have e : n+n-t = W.place.pre.length+(W.rowsN-j+W.colsN) := by unfold j at *;omega
    rw [e,W.row_at Y _ _ hj,W.row_at Y _ _ hj]

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
