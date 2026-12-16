import Fourier.SingletonLocality
import Fourier.GridRectangle

/-!
# Local row carriers at the entrance and exit of a band rectangle
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip Chunks
variable {b r u v n i j k : ℕ} {p q : Frontier}

namespace Weave

theorem prepend_rows (w : Weave b r u v p) (h : r ≤ n) :
    Weave b n u v (rowList r n ++ p) := by
  induction n,h using Nat.le_induction with
  | base => simpa [rowList] using w
  | succ m h ih =>
    rw [rowList_step h,List.cons_append]
    exact .byRow (w.bounds.1.trans h) ih

theorem prepend_cols (w : Weave b r u v p) (h : j ≤ u) :
    Weave b r j v (colList j u ++ p) := by
  induction h using Nat.decreasingInduction with
  | self => simpa [colList] using w
  | of_succ m h ih =>
    rw [colList_step h,List.cons_append]
    exact .byCol (h.trans_le w.bounds.2) ih

theorem cols (b : ℕ) (h : u ≤ v) : Weave b b u v (colList u v) := by
  simpa only [List.append_nil] using (Weave.nil b v).prepend_cols h

theorem rows (u : ℕ) (h : b ≤ r) : Weave b r u u (rowList b r) := by
  simpa only [List.append_nil] using (Weave.nil b u).prepend_rows h

end Weave

namespace Slots
variable (A : Slots n k) (s : Orientation) (g : GroupN k)

theorem chunk_row_lower (hu : u ≤ v) (hv : v ≤ n) (early : i ≤ A.offset) :
    A.LocalAt .rows s g (A.rowBand s (hu.trans hv) g).kernel (cut n u v i) := by
  have h := A.common_row s g (hu.trans hv)
    ((Weave.rows u A.fit).prepend_cols (Nat.zero_le u))
    ((((Weave.cols 0 hv).prepend_rows (Nat.zero_le i)).prepend_cols hu).prepend_rows early)
  rw [cut,← rowList_join (early.trans (Nat.le_add_right A.offset k)) A.fit,
    ← rowList_join early (Nat.le_add_right A.offset k)]
  simpa only [List.append_assoc] using h

theorem chunk_row_upper (hu : u ≤ v) (hv : v ≤ n) (hi : i ≤ n) (late : A.offset+k ≤ i) :
    A.LocalAt .rows s g (A.rowBand s hv g).kernel (cut n u v i) := by
  have h := A.common_row s g hv
    ((((Weave.rows v late).prepend_cols hu).prepend_rows hi).prepend_cols (Nat.zero_le u))
    ((Weave.cols 0 hv).prepend_rows (Nat.zero_le A.offset))
  rw [cut,← rowList_join (Nat.zero_le (A.offset+k)) late,
    ← rowList_join (Nat.zero_le A.offset) (Nat.le_add_right A.offset k)]
  simpa only [List.append_assoc] using h

end Slots
end Fourier.RectangleSchedule.UnitGrid
