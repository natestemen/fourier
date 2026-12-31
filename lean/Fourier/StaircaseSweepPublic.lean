import Fourier.StaircaseSweepLedger

/-!
# Public addresses of the band rectangles

Every nonempty pair occurs in the two combined plans. The charge of
an executed rectangle is therefore obtained by summing over public
addresses and dropping the empty ones. An upper bound can retain all
addresses, even at an inactive block.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Layout
open RectangleSchedule Contents Contents.Reading Strip Bands Finset

variable {n b : ℕ} (D : Layout n b)

abbrev Slot (b : ℕ) :=
  Fin (slots b) × Fin (slots b) × Fin (ranks (b/M)) × Fin (ranks (b/M))

def slot (t : D.Pieces) : Slot b :=
  (t.1.block,t.2.block,⟨t.1.band,t.1.bounded⟩,⟨t.2.band,t.2.bounded⟩)

theorem injective : Function.Injective D.slot := by
  intro x y h
  simp only [slot,Prod.mk.injEq,Fin.mk.injEq] at h
  exact Prod.ext (Piece.ext h.1 h.2.2.1) (Piece.ext h.2.1 h.2.2.2)

def dimensions {r q : ℕ} (X : Shape r) (Y : Shape q) (j k : ℕ) : Meeting :=
  ⟨area X j,area Y k,if k < j then cols X j else rows X j,if k < j then rows Y k else cols Y k⟩

def size (u : Slot b) :=
  dimensions (D.shape false u.1) (D.shape true u.2.1) u.2.2.1.val u.2.2.2.val

theorem chart (t : D.Pieces) : D.current t = D.size (D.slot t) := by
  by_cases e : t.2.band < t.1.band <;>
    simp only [current,size,slot,dimensions,e,ite_true,ite_false] <;> rfl

theorem used : D.ledger = (D.allPieces.map D.slot).map D.size := by
  rw [D.recorded,List.map_map]
  exact List.map_congr_left fun t _ => D.chart t

theorem budget (f : Meeting → ℕ) :
    (D.ledger.map f).sum ≤ ∑ u : Slot b, f (D.size u) := by
  rw [D.used,List.map_map,← List.sum_toFinset _ (D.unique_pieces.map D.injective)]
  exact sum_le_sum_of_subset (subset_univ _)

theorem all (t : D.Pieces) : t ∈ D.allPieces := by
  have mem : D.anchor t ∈ cells n n :=
    mem_cells.mpr ⟨t.1.starts.2.trans_le t.1.run.bound,t.2.starts.2.trans_le t.2.run.bound⟩
  have h : (cells n n).Perm ((D.front.frames ++ D.back.frames).flatMap Frame.cells) := by
    rw [List.flatMap_append]
    exact D.branch.keys.all.trans (D.front_cells.symm.append D.back_cells.symm)
  obtain ⟨W,hw,hit⟩ := List.mem_flatMap.mp (h.mem_iff.mp mem)
  have table : (D.allPieces.map (fun z => (z.1.run,z.2.run))) =
      (D.front.frames ++ D.back.frames).map fun W => (W.rows,W.cols) := by
    rw [allPieces,List.map_append,List.map_append,D.trace_spans,D.trace_spans]
  have pos := List.mem_map_of_mem (f := fun W : Frame n => (W.rows,W.cols)) hw
  rw [← table] at pos
  obtain ⟨u,hu,e⟩ := List.mem_map.mp pos
  obtain ⟨a,b⟩ := (W.mem_cells _ _).mp hit
  rw [Prod.mk.injEq] at e
  rw [← e.1] at a
  rw [← e.2] at b
  have same : u = t := Prod.ext (u.1.unique _ _ a t.1.starts) (u.2.unique _ _ b t.2.starts)
  exact same ▸ hu

theorem occupied (u : Slot b) (x : 0 < (D.size u).images) (y : 0 < (D.size u).domains) :
    u ∈ D.allPieces.map D.slot := by
  let t : D.Pieces :=
    (⟨u.1,u.2.2.1,u.2.2.1.isLt,x⟩,⟨u.2.1,u.2.2.2,u.2.2.2.isLt,y⟩)
  exact List.mem_map.mpr ⟨t,D.all t,rfl⟩

theorem rectangle_bound :
    D.ledger.length ≤ slots b * (slots b * (ranks (b/M) * ranks (b/M))) := by
  simpa [Slot,Fintype.card_prod] using D.budget (fun _ => 1)

end Fourier.Staircase.Sweep.Layout
