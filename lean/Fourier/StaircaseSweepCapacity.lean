import Fourier.StaircaseSweepParseval
import Fourier.GridSectors

/-!
# Bounds throughout a packed meeting at an arbitrary reachable cut

The cell order at the staircase need not be the canonical singleton
order. Only the frontier permutation enters the rank estimate.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Strip DiagramWindow

variable {n b : ℕ} {s : Orientation}

theorem outer_rank {a : Frontier} {cs : List Cell} (av : Reachable n a cs)
    (x : (grid s).Cut a cs) (i : ℕ) : (x.shape i).card ≤ n := by
  obtain ⟨_,_,route⟩ := av
  suffices h : (x.shape i).card + ((a.drop i).map (grid s).credit).sum ≤ n from
    (Nat.le_add_right _ _).trans h
  induction i with
  | zero =>
    rw [x.start,List.drop_zero,← (route.perm.map (grid s).credit).sum_eq,
      credit_rank,UnitGrid.rank_eq]
  | succ i ih =>
    by_cases hi : i < a.length
    · rw [List.drop_eq_getElem_cons hi,List.map_cons,List.sum_cons,← Nat.add_assoc] at ih
      exact (Nat.add_le_add_right (credit_cost (x.link i _ (List.getElem?_eq_getElem hi))) _).trans ih
    · have e := le_of_not_gt hi
      rw [x.finish _ e,List.drop_eq_nil_of_le e] at ih
      rw [x.finish _ (by omega),List.drop_eq_nil_of_le (by omega)]
      exact ih

namespace Tile
variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)

theorem top_le : W.top Y ≤ n := by
  rw [top,← output_rank (W.place.innerEnd Y)]
  have h := outer_rank W.finish (reindexCut s W.end_frame rfl Y)
    (W.place.pre.length + min W.cols.size (W.rows.size+W.cols.size))
  rw [reindex_shape] at h
  exact h

theorem packed_le : (W.bundle Y A d).rank (W.runs A d true) ≤ n :=
  (W.bundle_top Y A d).trans_le (W.top_le Y)

theorem shape_le {a : Frontier} {cs : List Cell}
    (av : Ready (W.runs A d false) (W.runs A d true) a cs)
    (x : (W.bundle Y A d).Cut a cs) (i : ℕ) : (x.shape i).card ≤ n :=
  (x.rank_bound av i).trans (W.packed_le Y A d)

variable {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready (W.runs A d false) (W.runs A d true) a (c::cs))
    (adj : Adjacent (W.runs A d false) c a f)
    (z : (W.bundle Y A d).OccupiedTile (W.runs A d false) a c cs)

include av adj in
theorem bounds (small : n ≤ b) :
    (orient d (z.1.val.shape (vertex (W.runs A d false) c-1))).card ≤ b ∧
    (orient d (z.1.val.shape (vertex (W.runs A d false) c-1+2))).card ≤ b :=
  sector_bounds (W.mixed Y A d) av adj z ((W.packed_le Y A d).trans small)

include av adj in
theorem modes (small : n ≤ b) :
    Fintype.card (window z.1.property).X ≤ Nat.sqrt (2*b)+1 :=
  (free_modes z.1.property).trans (Nat.succ_le_succ
    (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ (W.bounds Y A d av adj z small).2)))

end Tile
end Fourier.Staircase.Sweep
