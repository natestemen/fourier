import Fourier.RibbonIntervals
import Mathlib.Algebra.BigOperators.Intervals

/-!
# Strict pair counts without expanding long runs

For each right-covered cell the preceding left mass contributes
width times prefix count. If the cell is covered on both sides, the
additional count is the binomial coefficient of its width.
-/

noncomputable section
namespace Fourier.DiagramWindow.Ribbon.Sweep
open Finset
open scoped Classical

def width (J : Finset ℤ) (l : ℤ) := (nextCut J l - l).toNat

def prior (J A : Finset ℤ) (l : ℤ) :=
  ∑ r ∈ J ∩ A, if r < l then width J r else 0

def contribution (J A : Finset ℤ) (l : ℤ) :=
  width J l * prior J A l + if l ∈ A then (width J l).choose 2 else 0

variable {J A C : Finset ℤ} {l z : ℤ}

theorem prefix_sum (ref : cuts A ⊆ J) (hl : l ∈ J) :
    (A.filter (· < l)).card = prior J A l := by
  rw [card_eq_sum_ones,sum_filter,sweep ref,prior]
  refine sum_congr rfl fun r _ => ?_
  by_cases lt : r < l
  · have eq (z : ℤ) (hz : z ∈ cell J r) : z < l :=
      (mem_Ico.mp hz).2.trans_le (next_le hl lt)
    rw [if_pos lt,sum_congr rfl (fun z hz => if_pos (eq z hz))]
    simp [width,cell,Int.card_Ico]
  · rw [if_neg lt]
    exact sum_eq_zero fun z hz => if_neg (not_lt.mpr
      ((not_lt.mp lt).trans (mem_Ico.mp hz).1))

theorem inside (ref : cuts A ⊆ J) (hl : l ∈ J) (hz : z ∈ cell J l) :
    (A.filter (· < z)).card =
      prior J A l + if l ∈ A then (z-l).toNat else 0 := by
  have d : Disjoint (A.filter (· < l)) (if l ∈ A then Ico l z else ∅) := by
    split
    · exact disjoint_left.mpr fun _ e f => (mem_filter.mp e).2.not_ge (mem_Ico.mp f).1
    · simp
  have part : A.filter (· < z) =
      (A.filter (· < l)) ∪ (if l ∈ A then Ico l z else ∅) := by
    ext a
    obtain ⟨le,lt⟩ := mem_Ico.mp hz
    by_cases e : a < l
    · have az : a < z := e.trans_le le
      split <;> simp [e,az,not_le.mpr e]
    · have al := not_lt.mp e
      by_cases az : a < z
      · have mem := constant ref (show a ∈ cell J l from mem_Ico.mpr ⟨al,az.trans lt⟩)
        by_cases ha : l ∈ A <;> simp [ha,mem,az,e,al]
      · split <;> simp [az,e]
  rw [part,card_union_of_disjoint d,prefix_sum ref hl]
  split <;> simp [Int.card_Ico]

theorem triangle (l r : ℤ) :
    (∑ z ∈ Ico l r, (z-l).toNat) = ((r-l).toNat).choose 2 := by
  rw [Int.Ico_eq_finset_map,sum_map,Nat.choose_two_right,← sum_range_id]
  refine sum_congr rfl fun i _ => ?_
  change (l + (i : ℤ) - l).toNat = i
  omega

theorem per_cell (ref : cuts A ⊆ J) (hl : l ∈ J) :
    (∑ z ∈ cell J l, (A.filter (· < z)).card) = contribution J A l := by
  rw [sum_congr rfl (fun _ hz => inside ref hl hz),sum_add_distrib,sum_const,
    smul_eq_mul,contribution,cell,Int.card_Ico]
  unfold width
  split
  · exact congrArg _ (triangle _ _)
  · simp

theorem count (a : cuts A ⊆ J) (c : cuts C ⊆ J) :
    strictCount A C = ∑ l ∈ J ∩ C, contribution J A l := by
  have flip : strictCount A C = ∑ z ∈ C, (A.filter (· < z)).card := by
    simp only [strictCount,card_eq_sum_ones,sum_filter]
    exact sum_comm
  rw [flip,sweep c]
  exact sum_congr rfl fun _ hl => per_cell a (mem_inter.mp hl).1

theorem merged (A C : Finset ℤ) :
    strictCount A C = ∑ l ∈ (cuts A ∪ cuts C) ∩ C, contribution (cuts A ∪ cuts C) A l :=
  count subset_union_left subset_union_right

end Fourier.DiagramWindow.Ribbon.Sweep
