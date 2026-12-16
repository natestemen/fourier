import Fourier.PieriDetour
import Fourier.DiagramStep

/-!
# Regularity at surviving Pieri coordinates

Compare a selected corner with every padded endpoint and every cell of
the intervening horizontal strip. The extra unit of separation on one
side is needed to take the positive square root of each update.
-/

noncomputable section
namespace Fourier.Young.PieriGaps
open Contents PieriDetour DiagramWindow YoungDiagram
open Boundary.Nodes.Window
open scoped Classical

variable {κ L ν μ : YoungDiagram} {a b d : Cell} {n : ℕ}

theorem before (e : Adds κ L a) : κ.rowLen a.1 = a.2 := by
  have h₁ := e.fresh
  have h₂ := e.mem
  rw [mem_cells, mem_iff_lt_rowLen] at h₁ h₂
  by_contra he
  have hh : (a.1,κ.rowLen a.1) ∈ L.cells := mem_iff_lt_rowLen.mpr (by omega)
  rw [e.cells, Finset.mem_insert] at hh
  rcases hh with hh | hh
  · exact he (congrArg Prod.snd hh)
  · exact (Nat.lt_irrefl _) (mem_iff_lt_rowLen.mp hh)

theorem after (e : Adds κ L a) : L.rowLen a.1 = a.2 + 1 := by
  have h₁ := before e
  have h₂ := mem_iff_lt_rowLen.mp (show (a.1,a.2) ∈ L from e.mem)
  by_contra he
  have hh : (a.1,a.2+1) ∈ L.cells := mem_iff_lt_rowLen.mpr (by omega)
  rw [e.cells, Finset.mem_insert] at hh
  rcases hh with hh | hh
  · have eq : a.2 + 1 = a.2 := congrArg Prod.snd hh
    omega
  · have := mem_iff_lt_rowLen.mp hh
    omega

theorem row_coord (e : Adds ν μ b) (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).q r = content b := by
  simp [paddedTable, hr, before e, content]

theorem col_coord (e : Adds κ L a) (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).p i.succ = some (content a) := by
  simp [paddedTable, hi, after e, content]
  ring

private theorem row_int (e : Adds ν μ b) (sub : L ≤ ν) (out : Horizontal L μ) (i : ℕ) :
    (b.2 : ℤ) - b.1 ≠ (L.rowLen i : ℤ) - i - 1 := by
  rcases lt_or_ge i b.1 with h | h
  · have := μ.rowLen_anti (i+1) b.1 h
    have := (horizontal_iff.mp out i).2
    have := after e
    omega
  · have := ν.rowLen_anti b.1 i h
    have := contained.mp sub i
    have := before e
    omega

theorem row_gap (e : Adds ν μ b) (sub : L ≤ ν) (out : Horizontal L μ) (i : ℕ) :
    content b - ((L.rowLen i : ℝ) - i - 1) ≠ 0 := by
  apply sub_ne_zero.mpr
  unfold content
  exact_mod_cast row_int e sub out i

private theorem col_int (e : Adds κ L a) (sub : L ≤ ν) (old : Horizontal κ ν) (i : ℕ) :
    (ν.rowLen i : ℤ) - i ≠ (a.2 : ℤ) - a.1 := by
  rcases le_or_gt i a.1 with h | h
  · have := L.rowLen_anti i a.1 h
    have := contained.mp sub i
    have := after e
    omega
  · have := ν.rowLen_anti (a.1+1) i h
    have := (horizontal_iff.mp old a.1).2
    have := before e
    omega

theorem col_gap (e : Adds κ L a) (sub : L ≤ ν) (old : Horizontal κ ν) (i : ℕ) :
    (ν.rowLen i : ℝ) - i - content a ≠ 0 := by
  apply sub_ne_zero.mpr
  unfold content
  exact_mod_cast col_int e sub old i

theorem single (e : Adds κ L a) : Horizontal κ L := by
  refine ⟨e.le, fun i j k x y v w => ?_⟩
  change (i,k) ∈ L.cells at x
  change (j,k) ∈ L.cells at v
  rw [e.cells, Finset.mem_insert] at x v
  exact congrArg Prod.fst ((x.resolve_right y).trans (v.resolve_right w).symm)

theorem row_distance (e : Adds ν μ b) (out : Horizontal L μ)
    (hd : d ∈ ν.cells \ L.cells) : content d < content b ∨ content b + 1 < content d := by
  have ⟨dm,dn⟩ := Finset.mem_sdiff.mp hd
  have h₁ : d.2 < ν.rowLen d.1 := mem_iff_lt_rowLen.mp dm
  have h₂ : L.rowLen d.1 ≤ d.2 := Nat.le_of_not_gt (fun h => dn (mem_iff_lt_rowLen.mpr h))
  unfold content
  rcases lt_or_ge d.1 b.1 with h | h
  · have := μ.rowLen_anti (d.1+1) b.1 h
    have := (horizontal_iff.mp out d.1).2
    have := after e
    right
    exact_mod_cast (show (b.2 : ℤ) - b.1 + 1 < (d.2 : ℤ) - d.1 by omega)
  · have := ν.rowLen_anti b.1 d.1 h
    have := before e
    left
    exact_mod_cast (show (d.2 : ℤ) - d.1 < (b.2 : ℤ) - b.1 by omega)

theorem col_distance (e : Adds κ L a) (old : Horizontal κ ν)
    (hd : d ∈ ν.cells \ L.cells) : content a < content d ∨ content d + 1 < content a := by
  have ⟨dm,dn⟩ := Finset.mem_sdiff.mp hd
  have h₁ : d.2 < ν.rowLen d.1 := mem_iff_lt_rowLen.mp dm
  have h₂ : L.rowLen d.1 ≤ d.2 := Nat.le_of_not_gt (fun h => dn (mem_iff_lt_rowLen.mpr h))
  unfold content
  rcases le_or_gt d.1 a.1 with h | h
  · have := L.rowLen_anti d.1 a.1 h
    have := after e
    left
    exact_mod_cast (show (a.2 : ℤ) - a.1 < (d.2 : ℤ) - d.1 by omega)
  · have := ν.rowLen_anti (a.1+1) d.1 h
    have := (horizontal_iff.mp old a.1).2
    have := before e
    right
    exact_mod_cast (show (d.2 : ℤ) - d.1 + 1 < (a.2 : ℤ) - a.1 by omega)

theorem row_pos (e : Adds ν μ b) (out : Horizontal L μ) (hd : d ∈ ν.cells \ L.cells) :
    0 < 1 + 1 / (content b - content d) := by
  rcases row_distance e out hd with h | h
  · exact add_pos one_pos (one_div_pos.mpr (sub_pos.mpr h))
  · have hn : content b - content d < 0 := by linarith
    rw [add_comm, ← neg_lt_iff_pos_add, lt_div_iff_of_neg hn]
    linarith

theorem col_pos (e : Adds κ L a) (old : Horizontal κ ν) (hd : d ∈ ν.cells \ L.cells) :
    0 < 1 - 1 / (content a - content d) := by
  rw [sub_pos]
  rcases col_distance e old hd with h | h
  · exact lt_trans (div_neg_of_pos_of_neg one_pos (sub_neg.mpr h)) one_pos
  · rw [div_lt_iff₀ (show 0 < content a - content d by linarith)]
    linarith

end Fourier.Young.PieriGaps
