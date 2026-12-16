import Fourier.CordicAccuracy
import Mathlib.Analysis.SpecialFunctions.Complex.Arctan

/-!
# Verified public arctangent series

Each public coefficient is derived from a finite rational sum. Bounding
the absolute tail geometrically suffices on [0,1/2]. This file also
derives the approximation to pi by Machin's formula.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real Filter

def arc (x : ℚ) (N : ℕ) : ℚ :=
  ∑ n ∈ Finset.range N, (-1:ℚ)^n * x^(2*n+1) / ((2*n+1:ℕ):ℚ)

def machin (N : ℕ) : ℚ := 16*arc (1/5) N - 4*arc (1/239) N

noncomputable section

private def term (x : ℝ) (n : ℕ) := (-1:ℝ)^n * x^(2*n+1) / ((2*n+1:ℕ):ℝ)

private theorem term_bound {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/2) (n : ℕ) :
    |term x n| ≤ (1/2:ℝ)^(n+1) := by
  have hd : (1:ℝ) ≤ ((2*n+1:ℕ):ℝ) := by exact_mod_cast Nat.le_add_left 1 (2*n)
  rw [term,abs_div,abs_mul,abs_pow,abs_neg,abs_one,one_pow,one_mul,abs_pow,
    abs_of_nonneg h0,abs_of_nonneg (by positivity)]
  refine (div_le_self (by positivity) hd).trans ?_
  exact (pow_le_pow_left₀ h0 h1 _).trans (pow_le_pow_of_le_one (by norm_num)
    (by norm_num) (by omega))

private theorem partial_bound {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/2) (N k : ℕ) (h : N ≤ k) :
    |(∑ n ∈ Finset.range N, term x n) - ∑ n ∈ Finset.range k, term x n| ≤
      (1/2:ℝ)^N - (1/2:ℝ)^k := by
  induction k, h using Nat.le_induction with
  | base => simp
  | succ k _ ih =>
    rw [Finset.sum_range_succ,← sub_sub]
    refine (abs_sub _ _).trans ((add_le_add ih (term_bound h0 h1 k)).trans ?_)
    rw [pow_succ]
    linarith

theorem arc_error (x : ℚ) (h0 : 0 ≤ x) (h1 : x ≤ 1/2) (N : ℕ) :
    |(arc x N:ℝ) - arctan x| ≤ 1/2^N := by
  have lo : (0:ℝ) ≤ x := by exact_mod_cast h0
  have hi : (x:ℝ) ≤ 1/2 := by
    have q : (x:ℝ) ≤ ((1/2:ℚ):ℝ) := Rat.cast_le.mpr h1
    push_cast at q
    exact q
  have hx : ‖(x:ℝ)‖ < 1 := by rw [Real.norm_eq_abs,abs_of_nonneg lo]; linarith
  have e : (arc x N:ℝ) = ∑ n ∈ Finset.range N, term x n := by
    unfold arc term
    push_cast
    rfl
  rw [e]
  have ht : Tendsto (fun k => ∑ n ∈ Finset.range k, term x n) atTop (nhds (arctan x)) :=
    (Real.hasSum_arctan hx).tendsto_sum_nat
  apply le_of_tendsto (tendsto_const_nhds.sub ht).abs
  filter_upwards [eventually_ge_atTop N] with k hk
  exact (partial_bound lo hi N k hk).trans (by
    rw [div_pow,one_pow]
    exact sub_le_self _ (by positivity))

theorem machin_error (N : ℕ) : |(machin N:ℝ) - π| ≤ 20/2^N := by
  have a : |(arc (1/5) N:ℝ) - arctan 5⁻¹| ≤ 1/2^N := by
    simpa [one_div] using arc_error (1/5) (by norm_num) (by norm_num) N
  have b : |(arc (1/239) N:ℝ) - arctan 239⁻¹| ≤ 1/2^N := by
    simpa [one_div] using arc_error (1/239) (by norm_num) (by norm_num) N
  unfold machin
  push_cast
  rw [abs_le] at a b ⊢
  have e := four_mul_arctan_inv_5_sub_arctan_inv_239
  rw [show (20:ℝ)/2^N = 20*(1/2^N) by ring]
  constructor <;> linarith

end
end Fourier.CliffordT.Boolean.Arithmetic.Cordic
