import Fourier.StaircaseSweepVolume

/-!
# Packing endpoint conversions without padding each conversion to its own maximum

On each line of each endpoint consecutive letters are grouped in packets.
A packet cannot span several lines. It acts with one mutable strip and at
most the public packet width many ordinary letters. Mixed cells always
get their own slot.
-/

namespace Fourier.Staircase.Sweep

variable {α : Type} {w : ℕ} {xs : List α}

def packets (w : ℕ) (xs : List α) : List (List α) :=
  if _h : 0 < w ∧ 0 < xs.length then xs.take w :: packets w (xs.drop w) else []
termination_by xs.length
decreasing_by rw [List.length_drop]; omega

theorem packets_nil (w : ℕ) : packets w ([] : List α) = [] := by rw [packets];simp

theorem packets_all (hw : 0 < w) (xs : List α) : (packets w xs).flatten = xs := by
  induction xs using packets.induct w with
  | case1 xs h ih =>
    rw [packets,dif_pos h,List.flatten_cons,ih,List.take_append_drop]
  | case2 xs h =>
    rw [packets,dif_neg h]
    exact (List.eq_nil_of_length_eq_zero (by omega : xs.length = 0)).symm

theorem packets_width {t : List α} (h : t ∈ packets w xs) : t.length ≤ w := by
  induction xs using packets.induct w with
  | case1 xs a ih =>
    rw [packets,dif_pos a,List.mem_cons] at h
    rcases h with rfl|h
    · exact List.length_take_le _ _
    · exact ih h
  | case2 xs a => rw [packets,dif_neg a] at h; simp at h

theorem packets_count (w : ℕ) (xs : List α) :
    w * (packets w xs).length ≤ xs.length + w := by
  induction xs using packets.induct w with
  | case1 xs a ih =>
    rw [packets,dif_pos a,List.length_cons,Nat.mul_succ]
    by_cases h : xs.length ≤ w
    · rw [List.drop_eq_nil_of_le h,packets_nil,List.length_nil,Nat.mul_zero]
      omega
    · rw [List.length_drop] at ih
      omega
  | case2 xs a => rw [packets,dif_neg a];simp

end Fourier.Staircase.Sweep
