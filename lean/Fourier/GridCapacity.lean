import Fourier.CutWidth

/-!
# Capacity of actual grouped crossings

Count only column growth when bounding an arbitrary intermediate
shape. The resulting upper bound is attained at the apex of the
output cut. Each grouped apex is a vertex of the original grid,
so a single finite exterior plan covers every size and every file.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule
open Geometry Edge Strip

namespace Geometry
variable {r q i : ℕ} {a : Frontier} {cs : List Cell} {g : Geometry}

def credit (g : Geometry) : Edge → ℕ
  | row _ => 0
  | col j => g.capacity (col j)

theorem credit_rank (g : Geometry) (r q : ℕ) :
    g.left.card + ((initial r q).map g.credit).sum = g.rank q := by
  have hl : ((rows r).map g.credit).sum = 0 := by
    simp [rows,List.map_reverse,List.map_map,Function.comp_def,credit]
  rw [initial,List.map_append,List.sum_append,hl,zero_add]
  induction q with
  | zero => simp [cols,rank]
  | succ q ih =>
    rw [show cols (q+1) = cols q ++ [col q] by simp [cols,List.range_succ],
      List.map_append,List.sum_append,← Nat.add_assoc,ih,rank]
    simp [credit]

theorem credit_cost {T : BitTable cs} {e : Edge} {X Y : YoungDiagram}
    (h : g.Link T e X Y) : Y.card ≤ X.card + g.credit e := by
  cases e with
  | row j => exact size_le h.1.le
  | col j => exact h.growth

theorem Cut.rank_bound (av : Ready r q a cs) (x : g.Cut a cs) (i : ℕ) :
    (x.shape i).card ≤ g.rank q := by
  suffices h : (x.shape i).card + ((a.drop i).map g.credit).sum ≤ g.rank q from
    (Nat.le_add_right _ _).trans h
  induction i with
  | zero =>
    obtain ⟨_,_,rte⟩ := av
    rw [x.start,List.drop_zero,← (rte.perm.map g.credit).sum_eq,credit_rank]
  | succ i ih =>
    by_cases hi : i < a.length
    · rw [List.drop_eq_getElem_cons hi,List.map_cons,List.sum_cons,← Nat.add_assoc] at ih
      exact (Nat.add_le_add_right (credit_cost (x.link i _ (List.getElem?_eq_getElem hi))) _).trans ih
    · have e := le_of_not_gt hi
      rw [x.finish _ e,List.drop_eq_nil_of_le e] at ih
      rw [x.finish _ (by omega),List.drop_eq_nil_of_le (by omega)]
      exact ih

theorem output_rank (x : g.OpenOutput r q) : (x.shape q).card = g.rank q := by
  obtain ⟨z,rfl⟩ := (g.lastSeam r q).surjective x
  rw [lastSeam,transport_shapes]
  exact z.rank_eq

end Geometry

namespace UnitGrid.Chunks.Window
open DiagramWindow
variable {d n b : ℕ} {s : Orientation} (W : Window d b)
    (Y : W.place.Exit s) (zR : W.MemoryAt false) (zC : W.MemoryAt true)

theorem top_bound : W.top Y ≤ d := by
  rw [top,← output_rank (W.place.innerEnd Y)]
  have h := W.toPos.size (reindexCut s W.end_frame rfl Y)
    (W.place.pre.length + min W.colsN (W.rowsN+W.colsN))
  rw [reindex_shape] at h
  exact h

theorem contracted_bound (sch : Layout.Schedule b) (hc : W.file (W.key true) = some zC)
    {a : Frontier} {cs : List Cell} (av : Ready (W.runs false) (W.runs true) a cs)
    (x : (W.contracted Y zR zC).Cut a cs) (i : ℕ) : (x.shape i).card ≤ d :=
  (x.rank_bound av i).trans ((W.contracted_top Y zR zC sch hc).trans_le (W.top_bound Y))

end UnitGrid.Chunks.Window
end Fourier.RectangleSchedule
