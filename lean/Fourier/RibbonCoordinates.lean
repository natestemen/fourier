import Fourier.FmmSquareResidues
import Fourier.RibbonFormula
import Fourier.GridCoordinates

/-!
# Ribbon coordinates on a finite grid

Both endpoint contents are translated by the same public bound.
The order, signs, residues and matrix entries are unchanged. Empty
ribbons and non-full capacities require no auxiliary pole.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open FiniteExterior Cauchy Finset

variable {a : Plan} {K B : YoungDiagram} {N : ℕ}

def rowPoint (N : ℕ) (i : Component K B) :=
  B.rowLen (upperRow K B i).val + N - (upperRow K B i).val
def colPoint (N : ℕ) (i : Component K B) :=
  K.rowLen (OrderDual.ofDual i).val + N - (OrderDual.ofDual i).val

variable (area : B.card ≤ N) (range : 2*N < 2^a.d) (size : Fintype.card (Component K B) ≤ a.K)

include area in
theorem active_le {i : ℕ} (hi : i ∈ active K B) : i ≤ N :=
  ((mem_range.mp (mem_filter.mp hi).1).le.trans area)

include area in
theorem rowPoint_at (i : Component K B) : (rowPoint N i : ℝ) = x K B i + N := by
  have le := active_le area (mem_sdiff.mp (upperRow K B i).property).1
  rw [rowPoint,Nat.cast_sub (by omega),x,high]
  push_cast
  ring

include area in
theorem colPoint_at (i : Component K B) : (colPoint N i : ℝ) = y K B i + N := by
  have le := active_le area (mem_sdiff.mp (OrderDual.ofDual i).property).1
  rw [colPoint,Nat.cast_sub (by omega),y,low]
  push_cast
  ring

def square : Fmm.Square a (Component K B) where
  x := rowPoint N
  y := colPoint N
  order := by
    have h := interlaced K B
    refine ⟨?_,?_,?_⟩
    · intro i j lt
      dsimp only
      rw [colPoint_at area,colPoint_at area]
      exact add_lt_add_left (h.sorted lt) _
    · intro i
      rw [colPoint_at area,rowPoint_at area]
      exact add_lt_add_left (h.within i) _
    · intro i j lt
      rw [rowPoint_at area,colPoint_at area]
      exact add_lt_add_left (h.between lt) _
  x_grid i := by
    have := row_bound B (upperRow K B i).val
    unfold rowPoint
    omega
  y_grid i := by
    have := row_bound B (OrderDual.ofDual i).val
    have := (active_iff K B _).mp (mem_sdiff.mp (OrderDual.ofDual i).property).1
    unfold colPoint
    omega
  cap := size

theorem particle :
    (square area range size).geom.matrix = Square.transform (x K B) (y K B) := by
  rw [Fmm.Square.as_cauchy]
  simp only [square,Square.transform,Square.rowSq,Square.colSq,rowPoint_at area,colPoint_at area,
    add_sub_add_right_eq_sub]

end Fourier.DiagramWindow.Ribbon
