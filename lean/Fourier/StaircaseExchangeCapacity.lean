import Fourier.StaircaseExchangeExtreme

/-!
# Simultaneous capacity of both exceptional cuts

The schedule uses fixed slots for a padded bank. Its length bound
does not charge each line the maximum possible width of another
shape. Instead the rounding cost is added to the actual area of the
current ensemble of lines.
-/

namespace Fourier.Staircase.Exchange
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {v j z s b N : ℕ} {P : Plan N} {A : Shapes P v j}

theorem line_sum (A : Shapes P v j) (x : Slot) (d : Bool) :
    ((List.range (cap v x d)).map (realLine A x d)).sum = volume A x := by
  by_cases h : x.chunk < j
  · rw [← lines_cover A x d h]
    generalize cap v x d = k
    induction k with
    | zero => simp [Reading.offset]
    | succ k ih =>
      rw [List.range_succ,List.map_append,List.sum_append,List.map_singleton,List.sum_singleton,
        ih,Reading.offset_next,realLine,dif_pos h]
  · simp [show realLine A x d = fun _ => 0 by funext i; simp [realLine,h],volume,h]

theorem split_cost (pos : 0 < z) (n : ℕ) : (splitLine z n).length*z ≤ n+z := by
  rw [splitLine,if_neg pos.ne',Primary.pieces_length]
  exact (Primary.piece_bounds pos n).2

theorem split_total (pos : 0 < z) (ns : List ℕ) :
    (ns.flatMap (splitLine z)).length*z ≤ ns.sum+ns.length*z := by
  induction ns with
  | nil => simp
  | cons n ns ih =>
    rw [List.flatMap_cons,List.length_append,Nat.add_mul,List.sum_cons,List.length_cons,
      Nat.succ_mul]
    have one := split_cost pos n
    omega

theorem band_length (pos : 0 < z) (A : Shapes P v j) (x : Slot) (d : Bool) :
    (band A z d x).length*z ≤ volume A x + cap v x d*z := by
  have cost := split_total pos ((List.range (cap v x d)).map (realLine A x d))
  rw [line_sum,List.length_map,List.length_range,List.flatMap_map] at cost
  exact cost

theorem word_length (pos : 0 < z) (A : Shapes P v j) (xs : List Slot) (d : Bool) :
    (word A z d xs).length*z ≤ width (volume A) xs + lines v d xs*z := by
  induction xs with
  | nil => simp [word,lines]
  | cons x xs ih =>
    rw [word,List.flatMap_cons,List.length_append,← word,Nat.add_mul,width_cons,
      show lines v d (x::xs) = cap v x d + lines v d xs by simp [lines],Nat.add_mul]
    have one := band_length pos A x d
    omega

def capacity (b z : ℕ) := 5*b/z

theorem bound_lines (z : ℕ) (small : v ≤ b) :
    (b/v+1)*(2*(v/z))*z ≤ 4*b := by
  calc
    _ = 2*((b/v+1)*(v/z*z)) := by ring
    _ ≤ 2*((b/v+1)*v) := Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _))
    _ ≤ 4*b := by rw [Nat.succ_mul (b/v) v]; have := Nat.div_mul_le_self b v; omega

theorem bounded (pos : 0 < z) (small : v ≤ b)
    (A : Shapes P v j) {xs : List Slot} {d : Bool}
    (width_ok : width (volume A) xs ≤ b) (h : lines v d xs ≤ (b/v+1)*(2*(v/z))) :
    (word A z d xs).length ≤ capacity b z := by
  rw [capacity,Nat.le_div_iff_mul_le pos]
  have cost := word_length pos A xs d
  have le := (Nat.mul_le_mul_right z h).trans (bound_lines z small)
  omega

theorem exceptional_capacity (pos : 0 < z) {t : Job}
    {A : Shapes P (blockWidth b) (chunks b)}
    (cov : Covers P s (chunks b) (volume A)) (inside : P.x + P.y ≤ b)
    (ht : t ∈ sweep (primary (blockWidth b) z s) (chunks b)) (same : t.virtual) :
    (word A z t.left t.xs).length ≤ capacity b z ∧
      (word A z t.right t.ys).length ≤ capacity b z := by
  obtain ⟨xl,xr⟩ := exceptional_lines pos ht same
  obtain ⟨wl,wr⟩ := tie_width cov ht same
  have small : blockWidth b ≤ b := Nat.div_le_self _ _
  exact ⟨bounded pos small A (by omega) xl,bounded pos small A (by omega) xr⟩

end Fourier.Staircase.Exchange
