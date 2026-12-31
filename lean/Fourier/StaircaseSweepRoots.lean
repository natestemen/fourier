import Fourier.StaircaseSweepAdapters

/-!
# Fixed prefixes at the two output tapes

On each old exterior assignment the initial vector at either output
chain is a single prescribed tableau. Attaching the two fixed roots
to the physical strip recurrences therefore produces the exact column
of the outgoing expansion.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Contents Young Young.StripSeed Young.SignedInduction Young.Cut.Panel Strip

theorem initial_root (g : Geometry) (F : ℕ → YoungDiagram) (T : Fill (F 0)) :
    (fun U : Fill (F 0) => g.chainAmp F 0 (singleRoot T) U) = Pi.single T 1 := by
  funext U
  rw [chainAmp,rowWave,if_pos rfl,one_mul,origin_eq _ _ le_rfl,take_full,singleRoot_eq,
    Pi.single_apply]

private theorem rooted_at {N i : ℕ} {A : Shape N} {D : YoungDiagram}
    {X : Tableau A} {T : Fill D} {g : Geometry} {F : ℕ → YoungDiagram}
    (start : F 0 = D) (h : Extends T X) (lo : D.card ≤ N) :
    g.chainAmp F i (singleRoot T) X = g.rowWave F i X := by
  rw [chainAmp,start,origin_eq _ _ lo,take_eq X lo T h,singleRoot_eq,if_pos rfl,mul_one]

namespace Tile
variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (z : (W.place.active Y).Ends)
    (v : W.Crossed Y A d) (y : W.Output Y)

theorem up_zero : W.up Y A d v 0 = (W.place.active Y).right := by
  rw [up,Nat.sub_zero]
  exact v.finish _ (by simp [finalPath,rows,cols,Nat.add_comm])

theorem chain_output :
    W.outgoingProfile Y A d z v y =
      (W.bundle Y A d).chainAmp (W.up Y A d v) (W.runs A d false) (singleRoot z.1)
        (W.printLabel Y z y).2.1 *
      (W.bundle Y A d).byColumn.chainAmp v.shape (W.runs A d true) (singleRoot z.2)
        (W.printLabel Y z y).2.2 := by
  obtain ⟨⟨a,b⟩,_⟩ := W.printLabel_at Y z y
  have l : (W.place.active Y).left.card ≤ W.top Y :=
    (W.place.active Y).rank_mono (Nat.zero_le W.cols.size)
  have r : (W.place.active Y).right.card ≤ W.top Y :=
    (rowRank_mono _ (Nat.zero_le W.rows.size)).trans_eq (W.balance Y).symm
  rw [outgoingProfile,W.exit_rows Y A d v,W.exit_cols Y A d v,
    rooted_at (W.up_zero Y A d v) a r,rooted_at (show v.shape 0 = (W.place.active Y).left from v.start) b l]

end Tile
end Fourier.Staircase.Sweep
