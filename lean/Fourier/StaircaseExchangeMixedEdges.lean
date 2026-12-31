import Fourier.StaircaseExchangeMixedArea

/-!
# The two boundary terms of a primary merge

A low group can meet all later vertical groups. A high group can
meet all earlier horizontal groups. At most three times the block
area pays for the z-scaled number of actual pieces of either group.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j z s : ℕ} {P : Plan N} (A : Shapes P v j)

theorem row_mass (d : Bool) (a : ℕ) {ks : List ℕ} (sub : ks.Sublist (List.range s)) :
    width (volume A) (row d a ks) ≤ v := by
  apply (width_sublist _ (sub.map (Slot.mk d a))).trans
  by_cases ha : a < j
  · rw [show (List.range s).map (Slot.mk d a) = row d a (List.range s) by rfl,band_offset A d ha]
    exact (Reading.offset_le _ _ _).trans
      ((A d ⟨a,ha⟩).property.trans_le (Nat.min_le_left _ _))
  · suffices ∀ xs : List ℕ, width (volume A) (xs.map (Slot.mk d a)) = 0 by
      rw [this]; exact Nat.zero_le _
    intro xs
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      rw [List.map_cons,width_cons,ih]
      simp [volume,ha]

theorem group_mass (d : Bool) (cs : List ℕ) {ks : List ℕ} (sub : ks.Sublist (List.range s)) :
    width (volume A) (rows d cs ks) ≤ cs.length * v := by
  induction cs with
  | nil => exact (Nat.zero_mul _).symm.le
  | cons a cs ih =>
    rw [rows,List.flatMap_cons,width_append,← rows,List.length_cons,Nat.succ_mul,
      Nat.add_comm (cs.length * v)]
    exact Nat.add_le_add (row_mass A d a sub) ih

theorem extreme_runs (d e : Bool) (cs : List ℕ) (pos : 0 < z) {ks : List ℕ}
    (sub : ks.Sublist (List.range s))
    (count : (ks.map (if e then Reading.V v else Reading.H)).sum ≤ 2*(v/z)) :
    runs A z e (rows d cs ks)*z ≤ 3*cs.length*v := by
  apply (word_length pos A _ _).trans
  rw [rows_lines]
  calc
    _ ≤ cs.length*v + cs.length*(2*(v/z))*z :=
      Nat.add_le_add (group_mass A d cs sub)
        (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ count))
    _ = cs.length*v + (cs.length*2)*(v/z*z) := by ring
    _ ≤ cs.length*v + (cs.length*2)*v :=
      Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _)) _
    _ = _ := by ring

theorem low_runs (d : Bool) (cs : List ℕ) (pos : 0 < z) (s : ℕ) :
    amount A z (groups d cs) false (low v z s)*z ≤ 3*cs.length*v :=
  extreme_runs A d false cs pos List.filter_sublist (low_sum v s pos)

theorem high_runs (d : Bool) (cs : List ℕ) (pos : 0 < z) (s : ℕ) :
    amount A z (groups d cs) true (high v z s)*z ≤ 3*cs.length*v :=
  extreme_runs A d true cs pos (List.filter_sublist.trans List.filter_sublist)
    (high_sum v s pos)

theorem middle_sub (v z s : ℕ) : (interior v z s).Sublist (List.range s) :=
  List.filter_sublist.trans List.filter_sublist

theorem middle_whole : ∀ i ∈ interior v z s, Whole v z i := by
  intro i hi
  simp only [interior,rest,List.mem_filter,decide_eq_true_eq] at hi
  exact .inr ⟨(Nat.lt_of_not_ge hi.2).le,(Nat.lt_of_not_ge hi.1.2).le⟩

theorem interior_H (v z s : ℕ) :
    ((interior v z s).map Reading.H).sum ≤ 2*z := by
  rw [← List.sum_reverse]
  apply geometrically_spaced
  · rw [List.pairwise_reverse]
    exact (List.pairwise_lt_range.sublist (middle_sub v z s)).map Reading.H H_spacing
  · intro x hx
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp (List.mem_reverse.mp hx)
    exact (Nat.lt_of_not_ge (of_decide_eq_true (List.mem_filter.mp hi).2)).le

theorem interior_V (v z s : ℕ) :
    ((interior v z s).map (Reading.V v)).sum ≤ 2*z := by
  apply geometrically_spaced
  · exact (List.pairwise_lt_range.sublist (middle_sub v z s)).map _ (V_spacing v)
  · intro x hx
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hx
    have hr : i ∈ rest v z s := (List.mem_filter.mp hi).1
    exact (Nat.lt_of_not_ge (of_decide_eq_true (List.mem_filter.mp hr).2)).le

theorem middle_height (d : Bool) (cs : List ℕ) (z s : ℕ) :
    total (amount A z (groups d cs) false) ((interior v z s).map middle) ≤ cs.length*(2*z) := by
  rw [total,List.map_map]
  apply le_trans _ (Nat.mul_le_mul_left cs.length (interior_H v z s))
  rw [← List.sum_map_mul_left]
  exact List.sum_le_sum fun i hi => height_limit A d cs (middle_whole i hi)

theorem middle_width (d : Bool) (cs : List ℕ) (z s : ℕ) :
    total (amount A z (groups d cs) true) ((interior v z s).map middle) ≤ cs.length*(2*z) := by
  rw [total,List.map_map]
  apply le_trans _ (Nat.mul_le_mul_left cs.length (interior_V v z s))
  rw [← List.sum_map_mul_left]
  exact List.sum_le_sum fun i hi => width_limit A d cs (middle_whole i hi)

end Fourier.Staircase.Exchange.Mixed
