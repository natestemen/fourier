import Fourier.VerticalCoordinates
import Fourier.ForcedCounts

/-!
# Vertical content counts as suffix sums of row changes

For a row threshold, both diagrams have the same truncated row length
above the threshold row. Below it both rows are counted in full.
At the threshold itself the strict row count retains only the positive
change, and the weak column count retains only the negative change.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Tail
open Finset YoungDiagram DiagramWindow VerticalPhase Boundary.Nodes

variable (D : YoungDiagram) (t : ℤ)

def cut (i : ℕ) : ℕ := min (D.rowLen i) (t + i).toNat

theorem row (i : ℕ) :
    ((D.cells.filter fun a => (a.2 : ℤ) - a.1 < t).filter fun a => a.1 = i) =
      {i} ×ˢ range (cut D t i) := by
  ext ⟨j,k⟩
  simp only [mem_filter,mem_product,mem_singleton,mem_range,mem_cells,mem_iff_lt_rowLen,cut]
  by_cases h : j = i
  · subst j; omega
  · simp [h]

theorem sum_rows {n : ℕ} (fits : D.card ≤ n) :
    (∑ a ∈ D.cells, flag ((a.2 : ℤ) - a.1 < t)) = ∑ i ∈ range n, (cut D t i : ℤ) := by
  let F := D.cells.filter fun a => (a.2 : ℤ) - a.1 < t
  have within : (F : Set (ℕ × ℕ)).MapsTo Prod.fst (range n) := by
    rintro ⟨i,j⟩ h
    exact mem_range.mpr (((Contents.Shape.cell_bounds (⟨D,rfl⟩ : Contents.Shape D.card)
      ((mem_filter.mp h).1)).1).trans_le fits)
  have count : F.card = ∑ i ∈ range n, cut D t i := by
    rw [card_eq_sum_card_fiberwise within]
    refine sum_congr rfl fun i _ => ?_
    simp only [F,row,card_product,card_singleton,card_range,one_mul]
  unfold flag
  rw [← sum_filter,sum_const,nsmul_eq_mul,mul_one]
  exact (congrArg Nat.cast count).trans (Nat.cast_sum _ _)

variable (R S : YoungDiagram)

def gain (i : ℕ) := S.rowLen i - R.rowLen i
def loss (i : ℕ) := R.rowLen i - S.rowLen i

def suffix (n : ℕ) (f : ℕ → ℕ) (i : ℕ) : ℕ := ∑ j ∈ range n, if i ≤ j then f j else 0

def gains := suffix (R.card+S.card) (gain R S)
def losses := suffix (R.card+S.card) (loss R S)

variable {R S} (c : Compatible R S)
include c

theorem high_row (i j : ℕ) :
    (cut S (S.rowLen i - (i:ℤ)) j : ℤ) - cut R (S.rowLen i - (i:ℤ)) j =
      (↑(if i ≤ j then gain R S j else 0) : ℤ) - ↑(if i+1 ≤ j then loss R S j else 0) := by
  unfold cut gain loss
  rcases lt_trichotomy j i with h|rfl|h
  · have := S.rowLen_anti j i h.le
    have := S.rowLen_anti (j+1) i h
    have := (c j).2
    split_ifs <;> omega
  · split_ifs <;> omega
  · have := S.rowLen_anti i j h.le
    have := (c j).1
    split_ifs <;> omega

theorem high_col (i j : ℕ) :
    (cut S (R.rowLen i - (i:ℤ)) j : ℤ) - cut R (R.rowLen i - (i:ℤ)) j =
      (↑(if i+1 ≤ j then gain R S j else 0) : ℤ) - ↑(if i ≤ j then loss R S j else 0) := by
  unfold cut gain loss
  rcases lt_trichotomy j i with h|rfl|h
  · have := R.rowLen_anti j i h.le
    have := (c j).1
    split_ifs <;> omega
  · split_ifs <;> omega
  · have := R.rowLen_anti i j h.le
    have := S.rowLen_anti (i+1) j h
    have := (c i).2
    split_ifs <;> omega

theorem gt (i : ℕ) :
    (counts R.transpose S.transpose).gt (-((S.rowLen i : ℤ) - i)) =
      (gains R S i : ℤ) - losses R S (i+1) := by
  have eq (a : ℕ × ℕ) : -((S.rowLen i : ℤ) - i) < (a.1 : ℤ) - a.2 ↔
      (a.2 : ℤ) - a.1 < (S.rowLen i : ℤ) - i := by omega
  simp only [counts,transpose_mass,eq]
  rw [sum_rows S _ (Nat.le_add_left _ R.card),sum_rows R _ (Nat.le_add_right _ S.card)]
  simp only [gains,losses,suffix,Nat.cast_sum,← sum_sub_distrib,high_row c]

theorem ge (i : ℕ) :
    (counts R.transpose S.transpose).ge (-((R.rowLen i : ℤ) - i - 1)) =
      (gains R S (i+1) : ℤ) - losses R S i := by
  have eq (a : ℕ × ℕ) : -((R.rowLen i : ℤ) - i - 1) ≤ (a.1 : ℤ) - a.2 ↔
      (a.2 : ℤ) - a.1 < (R.rowLen i : ℤ) - i := by omega
  simp only [counts,transpose_mass,eq]
  rw [sum_rows S _ (Nat.le_add_left _ R.card),sum_rows R _ (Nat.le_add_right _ S.card)]
  simp only [gains,losses,suffix,Nat.cast_sum,← sum_sub_distrib,high_col c]

end Fourier.Staircase.Port.Tail
