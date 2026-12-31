import Fourier.StaircaseExchangeArray

/-!
# Addresses of the two padded row banks

The public path really has twice the bank capacity in rows.
Removing the inactive rows gives the physical frontier of each
branch. A column keeps its original address in every branch.
-/

namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Edge

structure Banks (c : ℕ) where
  low : ℕ
  high : ℕ
  left : low ≤ c
  right : high ≤ c

variable {c q : ℕ} (B : Banks c)

def unmasked (c : ℕ) (s : Array.Slot) : Cell :=
  ((if s.bank then c else 0)+s.index,s.column)

def rank (i : ℕ) : Option ℕ :=
  if i < c then if i < B.low then some i else none
  else if i-c < B.high then some (B.low+(i-c)) else none

def edge : Edge → Option Edge
  | .row i => (rank B i).map row
  | .col j => some (col j)

def project (a : Frontier) := a.filterMap (edge B)
def actual (s : Array.Slot) := Array.active B.low B.high s

theorem live (s : Array.Slot) (small : s.index < c) :
    actual B s = (rank B (unmasked c s).1).map (fun i => (i,s.column)) := by
  cases s with
  | mk b i j =>
    cases b <;> simp [actual,Array.active,Array.sectionAt,unmasked,rank] at small ⊢
    simp [small]

theorem erase_rows : project B (rows (2*c)) = rows (B.low+B.high) := by
  have f (a n h : ℕ) (cap : n ≤ c) :
      (List.range c).filterMap (fun i => if i < n then some (row (a+i)) else none) =
        (List.range n).map (fun i => row (a+i)) := by
    have e := congrArg (List.map (fun x : Cell => row x.1))
      (Array.bank_filter a h false cap)
    simp only [Array.bank,List.filterMap_map,List.map_filterMap,List.map_map,Function.comp_def,
      Array.sectionAt] at e
    simpa only [apply_ite (Option.map (fun x : Cell => row x.1)),Option.map_some,
      Option.map_none] using e
  have l : (List.range c).filterMap (fun i => edge B (row i)) =
      (List.range B.low).map row := by
    have eq := f 0 B.low 0 B.left
    simp only [Nat.zero_add] at eq
    refine Eq.trans (List.filterMap_congr ?_) eq
    intro i hi
    rw [edge,rank,if_pos (List.mem_range.mp hi)]
    split <;> rfl
  have r : (List.range c).filterMap (fun i => edge B (row (c+i))) =
      (List.range B.high).map (fun i => row (B.low+i)) := by
    refine Eq.trans (List.filterMap_congr ?_) (f B.low B.high 0 B.right)
    intro i _
    rw [edge,rank,if_neg (by omega),Nat.add_sub_cancel_left]
    split <;> rfl
  unfold project rows
  rw [List.filterMap_reverse,two_mul,List.range_add,List.range_add,List.map_append,
    List.map_append,List.filterMap_append]
  simp only [List.filterMap_map,List.map_map,Function.comp_def,l,r]

theorem opening (q : ℕ) :
    project B (initial (2*c) q) = initial (B.low+B.high) q := by
  rw [initial,initial,project,List.filterMap_append,← project,erase_rows]
  simp [cols,List.filterMap_map,edge]

theorem order (c q : ℕ) :
    (Array.order c q).map (unmasked c) = cells (2*c) q := by
  have each (j : ℕ) : (Array.lane c j).map (unmasked c) = column (2*c) j := by
    simp [Array.lane,Array.bank,unmasked,column,two_mul,List.range_add,List.map_map,
      Function.comp_def]
  rw [Array.order,List.map_flatMap,cells]
  simp only [each]

theorem slots {s : Array.Slot} (e : s ∈ Array.order c q) : s.index < c := by
  simp only [Array.order,List.mem_flatMap,Array.lane,List.mem_append,Array.bank,List.mem_map,
    List.mem_range] at e
  obtain ⟨j,_,h⟩ := e
  rcases h with ⟨i,hi,rfl⟩|⟨i,hi,rfl⟩ <;> exact hi

end Fourier.Staircase.Exchange.OpenRun.Padding
