import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Capacities for changing the indices of bands

The list of areas is sorted in decreasing order, but the circuit is charged
for all public ranks.  A discrete potential replaces the integral in the paper.
-/

noncomputable section

namespace Fourier.Staircase

/-- The (j+1)-st largest area fits its public slot, including ties and zeros. -/
theorem rankCapacity {areas : List ℕ} {w : ℕ}
    (sorted : areas.Pairwise (fun x y => y ≤ x)) (total : areas.sum ≤ w)
    (j : ℕ) (hj : j < areas.length) : areas[j] ≤ w / (j + 1) := by
  apply (Nat.le_div_iff_mul_le (by omega : 0 < j + 1)).mpr
  apply le_trans _ total
  clear total
  induction areas generalizing j with
  | nil => simp at hj
  | cons a xs ih =>
    obtain ⟨head, tail⟩ := List.pairwise_cons.mp sorted
    cases j with
    | zero => simp
    | succ i =>
      have hi : i < xs.length := Nat.lt_of_succ_lt_succ hj
      have h := head xs[i] (List.getElem_mem hi)
      rw [List.getElem_cons_succ, Nat.mul_succ, List.sum_cons, Nat.add_comm a]
      exact Nat.add_le_add (ih tail i hi) h

def rankPower (x : ℕ) : ℝ := (x : ℝ) ^ (6/5 : ℝ)

theorem rankPower_nonneg (x : ℕ) : 0 ≤ rankPower x :=
  Real.rpow_nonneg (Nat.cast_nonneg _) _

theorem rankPower_split {x : ℝ} (hx : 0 ≤ x) :
    x ^ (6/5 : ℝ) = x * x ^ (1/5 : ℝ) := by
  rw [show (6/5 : ℝ) = 1 + 1/5 by norm_num,
    Real.rpow_add_of_nonneg hx (by norm_num) (by norm_num), Real.rpow_one]

private theorem drop {w i : ℝ} (hw : 0 ≤ w) (hi : 0 < i) :
    (w / (i+1)) ^ (6/5 : ℝ) ≤ 5*w * ((w/i) ^ (1/5 : ℝ) - (w/(i+1)) ^ (1/5 : ℝ)) := by
  have he : 0 ≤ 1 + -(1 / (i + 1)) := by
    have h : 1 / (i+1) ≤ 1 := (div_le_iff₀ (by positivity)).mpr (by linarith)
    linarith
  have tangent := rpow_one_add_le_one_add_mul_self
    (show -1 ≤ -(1/(i+1)) by linarith) (by norm_num : (0 : ℝ) ≤ 1/5) (by norm_num)
  have lower := mul_le_mul_of_nonneg_left tangent
    (show 0 ≤ (w/i) ^ (1/5 : ℝ) by positivity)
  rw [← Real.mul_rpow (by positivity) he,
      show w/i * (1 + -(1/(i+1))) = w/(i+1) by field_simp; ring] at lower
  rw [rankPower_split (by positivity)]
  calc
    _ ≤ w/(i+1) * (w/i) ^ (1/5 : ℝ) :=
      mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity)
        (div_le_div_of_nonneg_left hw hi (by linarith)) (by norm_num)) (by positivity)
    _ ≤ _ := by
      rw [show w/(i+1) = w * (1/(i+1)) by ring] at lower ⊢
      linarith only [mul_le_mul_of_nonneg_left lower hw]

private theorem rankPartial (w k : ℕ) :
    ((List.range (k+1)).map fun j => rankPower (w/(j+1))).sum +
      5*(w:ℝ) * ((w:ℝ)/((k:ℝ)+1)) ^ (1/5 : ℝ) ≤ 6 * rankPower w := by
  induction k with
  | zero =>
    simp [List.range_succ, rankPower, rankPower_split (Nat.cast_nonneg _)]
    linarith
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
    have step : rankPower (w/(k+1+1)) ≤ 5*(w:ℝ) *
        (((w:ℝ)/((k:ℝ)+1)) ^ (1/5 : ℝ) - ((w:ℝ)/((k:ℝ)+1+1)) ^ (1/5 : ℝ)) := by
      apply le_trans _ (drop (Nat.cast_nonneg _) (by positivity))
      apply Real.rpow_le_rpow (by positivity) _ (by norm_num)
      simpa using (Nat.cast_div_le (m := w) (n := k+1+1) (α := ℝ))
    rw [Nat.cast_succ]
    linarith only [ih, step]

/-- The sum over the padded capacities has no logarithmic multiplier. -/
theorem rankSum (w k : ℕ) :
    ((List.range k).map fun j => rankPower (w/(j+1))).sum ≤ 6 * rankPower w := by
  cases k with
  | zero =>
    simp only [List.range_zero, List.map_nil, List.sum_nil]
    exact mul_nonneg (by norm_num) (rankPower_nonneg _)
  | succ k =>
    exact (le_add_of_nonneg_right (by positivity)).trans (rankPartial w k)

end Fourier.Staircase
