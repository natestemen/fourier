import Fourier.StaircaseExchangeBankLoad

/-!
# The two public fields of a slot

The hit address counts backwards in the rectangular order. The
vertex is fixed by the public row and column coordinates. Neither
calculation inspects a branch label.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule

variable {c q : ℕ} {s : Array.Slot} {xs : List Array.Slot}

theorem unique_order (c q : ℕ) : (Array.order c q).Nodup :=
  List.Nodup.of_map (unmasked c) (by rw [order];exact unique _ _)

theorem in_range (h : s ∈ Array.order c q) : 0 < pin c s ∧ pin c s < 2*c+q := by
  have e : unmasked c s ∈ cells (2*c) q := by
    rw [← order]
    exact List.mem_map_of_mem h
  obtain ⟨x,y⟩ := mem_cells.mp e
  unfold pin vertex
  omega

def index (s : Array.Slot) (h : s ∈ Array.order c q) : Touch c q where
  hit := ⟨(Array.order c q).reverse.idxOf s,
    (List.idxOf_lt_length_of_mem (List.mem_reverse.mpr h)).trans_eq
      (List.length_reverse.trans (Array.order_length _ _))⟩
  row := ⟨pin c s,(in_range h).2⟩

theorem at_suffix (h : s ∈ Array.order c q) (suffix : s::xs <:+ Array.order c q) :
    (index s h).Matches s xs := by
  refine ⟨?_,rfl⟩
  have nd := (unique_order c q).sublist suffix.sublist
  have fresh := (List.nodup_cons.mp nd).1
  change (Array.order c q).reverse.idxOf s = xs.length
  obtain ⟨p,e⟩ := suffix
  rw [← e,List.reverse_append,List.reverse_cons,List.append_assoc,List.singleton_append,
    List.idxOf_append_of_notMem (by simpa using fresh),List.idxOf_cons_self,
    List.length_reverse,Nat.add_zero]

end Fourier.Staircase.Exchange.OpenRun.Padding
