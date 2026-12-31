import Fourier.StaircaseWeightScales

/-!
# Local contraction for the two-region schedule

The proof starts from a list of actual occurrences, with different caps on
permutation actions and Fourier transforms.  In particular, the Fourier
charge includes both same-width undoings.  A block's total ranked charge
is bounded using all the terms of the public list, even on empty inputs.
-/

noncomputable section
namespace Fourier.Staircase

namespace Weights

private def bill (xs : List Call) := (xs.map Call.weight).sum

private theorem bill_nonneg (c : Call) : 0 ≤ c.weight := by
  rcases c with ⟨k, b, N⟩
  cases k <;> simp only [Call.weight] <;> positivity

private theorem bill_add (xs ys : List Call) : bill (xs ++ ys) = bill xs + bill ys := by
  simp [bill, List.sum_append]

private theorem bill_copies (r : ℕ) (xs : List Call) :
    bill (copies r xs) = (r:ℝ) * bill xs := by
  simp [bill, copies, List.map_flatten, List.sum_flatten, List.sum_replicate, nsmul_eq_mul]

/-- A single extraction may invoke both a Fourier transform and an action. -/
private theorem bill_extraction (N : ℕ) {v w : ℕ} (h : v ≤ w) :
    bill (extraction N v) ≤ (4 * ambient w + ambient N) * rankPower v := by
  simp only [bill, extraction, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Call.weight, add_zero, factor]
  rw [add_mul, mul_assoc]
  exact add_le_add (mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right (ambient_mono h) (rankPower_nonneg v)) (by norm_num)) le_rfl

private theorem bill_pass (N w k : ℕ) :
    bill (rankPass N w k) ≤ (4 * ambient w + ambient N) * (6 * rankPower w) := by
  have hm : 0 ≤ 4 * ambient w + ambient N :=
    add_nonneg (mul_nonneg (by norm_num) (ambient_nonneg _)) (ambient_nonneg _)
  apply le_trans _ (mul_le_mul_of_nonneg_left (rankSum w k) hm)
  rw [← List.sum_map_mul_left]
  simp only [bill, rankPass, List.flatMap_def, List.map_flatten, List.sum_flatten, List.map_map,
    Function.comp_def]
  exact List.sum_le_sum fun j _ => bill_extraction N (Nat.div_le_self w (j+1))

private theorem bill_block (N w k turns : ℕ) :
    bill (block N w k turns) ≤
      (4 + 2 * (turns : ℝ) * 6) * (4 * ambient w + ambient N) * rankPower w := by
  rw [block, bill_add, bill_copies, bill_copies]
  apply (add_le_add
    (mul_le_mul_of_nonneg_left (bill_extraction N (le_refl w)) (by positivity))
    (mul_le_mul_of_nonneg_left (bill_pass N w k) (by positivity))).trans
  push_cast
  exact le_of_eq (by ring)

private theorem bill_blocks (N b k turns runs pad : ℕ) :
    bill (copies (runs * (b / (b/M) + pad)) (block N (b/M) k turns)) ≤
      ((runs:ℝ) * (4 + 2 * (turns:ℝ) * 6) * ((1 + (pad:ℝ) / 2^70) / 16384)) *
        (4 * ambient (b/M) + ambient N) * rankPower b := by
  rw [bill_copies, Nat.cast_mul]
  apply (mul_le_mul_of_nonneg_left (bill_block _ _ _ _) (by positivity)).trans
  have hm : 0 ≤ 4 * ambient (b/M) + ambient N :=
    add_nonneg (mul_nonneg (by norm_num) (ambient_nonneg _)) (ambient_nonneg _)
  have h := mul_le_mul_of_nonneg_left (slot_bound b pad)
    (show 0 ≤ (runs:ℝ) * (4 + 2 * (turns:ℝ) * 6) * (4 * ambient (b/M) + ambient N)
      by positivity)
  linarith only [h]

/-- Each axis has one change of orientation.  The two full-width actions
are counted separately from the block extractions. -/
theorem fourier_charge (b k : ℕ) :
    ((fourierList b k).map Call.weight).sum ≤ 628/1000 * (4 * (b : ℝ) ^ (3/2 : ℝ)) := by
  change bill (fourierList b k) ≤ _
  rw [fourierList, bill_add, factor]
  have base : 0 ≤ ambient b * rankPower b :=
    mul_nonneg (ambient_nonneg _) (rankPower_nonneg _)
  have actions := mul_le_mul_of_nonneg_right (double_ambient b) (rankPower_nonneg b)
  have subs := mul_le_mul_of_nonneg_right (ambient_mono (Nat.div_le_self b M))
    (rankPower_nonneg b)
  have full : bill [⟨.perm,b,2*b⟩, ⟨.perm,b,2*b⟩] = 2 * (ambient (2*b) * rankPower b) := by
    simp [bill, Call.weight, ambient, rankPower, two_mul]
  rw [full]
  have h := bill_blocks (2*b) b k 1 2 1
  push_cast at h
  linarith only [h, base, actions, subs]

/-- Three exchanges, each with three changes per block and two separately
padded sides.  In contrast to Fourier calls the ambient cap stays fixed. -/
theorem exchange_charge {b N : ℕ} (k : ℕ) (wide : b ≤ N) :
    ((exchangeList N b k).map Call.weight).sum ≤
      736/1000 * (ambient N * rankPower b / 100) := by
  change bill (exchangeList N b k) ≤ _
  rw [exchangeList]
  have base : 0 ≤ ambient N * rankPower b :=
    mul_nonneg (ambient_nonneg _) (rankPower_nonneg _)
  have subs := mul_le_mul_of_nonneg_right (small_ambient wide) (rankPower_nonneg b)
  have h := bill_blocks N b k 3 3 2
  push_cast at h
  linarith only [h, base, subs]

end Weights

open Weights

/-- Contraction for the actual list, including repeated and inverse calls. -/
theorem Call.Budget.contract {c : Call} {cs : List Call} (h : c.Budget cs) :
    (cs.map Call.weight).sum ≤ (39/40:ℝ) * c.weight := by
  induction h with
  | leaf c =>
    rw [List.map_nil, List.sum_nil]
    exact mul_nonneg (by norm_num) (bill_nonneg c)
  | @fourier b N k _ =>
    exact (fourier_charge b k).trans (mul_le_mul_of_nonneg_right (by norm_num) (by positivity))
  | @exchange b N k _ wide =>
    apply (exchange_charge k wide).trans
    exact mul_le_mul_of_nonneg_right (by norm_num)
      (div_nonneg (mul_nonneg (ambient_nonneg _) (rankPower_nonneg _)) (by norm_num))
  | @perm b N x y sum left right =>
    have h := mul_le_mul_of_nonneg_left (halves sum left right) (ambient_nonneg N)
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Call.weight]
    unfold Weights.ambient rankPower at h
    linarith only [h]
  | @gather b N x y v sum left right mid =>
    have h := mul_le_mul_of_nonneg_left (halves sum left right) (ambient_nonneg N)
    have w := mul_le_mul_of_nonneg_left (middle mid) (ambient_nonneg N)
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Call.weight]
    unfold Weights.ambient rankPower at h w
    linarith only [h, w]
  | reorder _ order ih => exact (order.map Call.weight).sum_eq.ge.trans ih
  | «omit» _ sub ih =>
    apply le_trans _ ih
    apply (sub.map Call.weight).sum_le_sum
    intro a ha
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp ha
    exact bill_nonneg c

end Fourier.Staircase
