import Fourier.FmmSquare

/-!
# Sharp bounds on the total squared Cauchy weights

The rank-one displacement identity, paired with the two weight
vectors, bounds their common squared norm by the grid diameter.
This gives the requested pointwise precision bounds without any
factor depending on the number of nodes.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Fmm.Square
open FiniteExterior Real Finset
variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)

theorem displacement (i j : I) :
    S.a i ^ 2 * S.b j ^ 2 = S.a i * S.x i * (S.geom.coeff i j * S.b j) -
      S.b j * S.y j * (S.geom.coeff i j * S.a i) := by
  have ne : (S.x i:ℝ) - S.y j ≠ 0 := sub_ne_zero.mpr (S.order.apart i j)
  rw [S.ordinary]
  field_simp

theorem moment :
    (∑ i, S.a i ^ 2) * (∑ j, S.b j ^ 2) =
      (∑ i, S.a i ^ 2 * S.x i) - ∑ j, S.b j ^ 2 * S.y j := by
  rw [sum_mul]
  simp_rw [mul_sum,S.displacement,sum_sub_distrib]
  congr 1
  · refine sum_congr rfl fun i _ => ?_
    rw [← mul_sum,S.mat_b]
    ring
  · rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    rw [← mul_sum,S.mat_a]
    ring

theorem total : (∑ i, S.a i ^ 2) ≤ (2:ℝ)^p.d := by
  by_cases h : (∑ i, S.a i ^ 2) = 0
  · rw [h];positivity
  have pos : 0 < ∑ i, S.a i ^ 2 := lt_of_le_of_ne (sum_nonneg fun _ _ => sq_nonneg _) (Ne.symm h)
  apply le_of_mul_le_mul_left _ pos
  nth_rw 2 [S.mass_eq]
  rw [S.moment,sum_mul]
  apply (sub_le_self _ (sum_nonneg fun _ _ => mul_nonneg (sq_nonneg _) (Nat.cast_nonneg _))).trans
  refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  exact_mod_cast (S.x_grid i).le

theorem both :
    (∑ i, S.a i ^ 2) ≤ (2:ℝ)^(2*p.d) ∧ (∑ j, S.b j ^ 2) ≤ (2:ℝ)^(2*p.d) := by
  have h := S.total.trans (pow_le_pow_right₀ (by norm_num) (show p.d ≤ 2*p.d by omega))
  exact ⟨h,S.mass_eq ▸ h⟩

theorem coeff_sq (i j : I) :
    S.geom.coeff i j ^ 2 ≤ S.a i ^ 2 * S.b j ^ 2 := by
  have gap1 : (1:ℝ) ≤ |(S.x i:ℝ)-S.y j| := by
    rcases (S.disjoint i j).lt_or_gt with h|h
    · apply le_trans _ (neg_le_abs _)
      have hf : (S.x i:ℝ)+1 ≤ S.y j := by exact_mod_cast h
      linarith
    · apply le_trans _ (le_abs_self _)
      have hf : (S.y j:ℝ)+1 ≤ S.x i := by exact_mod_cast h
      linarith
  rw [S.ordinary,div_pow,mul_pow,←sq_abs ((S.x i:ℝ)-S.y j)]
  exact div_le_self (by positivity) (one_le_pow₀ gap1)

theorem row_range (i : I) :
    tol (2*p.d) ≤ S.a i ^ 2 ∧ S.a i ^ 2 ≤ (2:ℝ)^(2*p.d) := by
  constructor
  · rw [tol,div_le_iff₀ (by positivity),← S.rows i]
    apply (sum_le_sum (s := univ) fun j _ => S.coeff_sq i j).trans
    rw [← mul_sum]
    exact mul_le_mul_of_nonneg_left S.both.2 (sq_nonneg _)
  · exact (single_le_sum (s := univ) (f := fun k => S.a k ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ i)).trans S.both.1

theorem col_range (j : I) :
    tol (2*p.d) ≤ S.b j ^ 2 ∧ S.b j ^ 2 ≤ (2:ℝ)^(2*p.d) := by
  constructor
  · rw [tol,div_le_iff₀ (by positivity),← S.columns j]
    apply (sum_le_sum (s := univ) fun i _ => S.coeff_sq i j).trans
    rw [← sum_mul,mul_comm]
    exact mul_le_mul_of_nonneg_left S.both.1 (sq_nonneg _)
  · exact (single_le_sum (s := univ) (f := fun k => S.b k ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ j)).trans S.both.2

end Fourier.Fmm.Square
