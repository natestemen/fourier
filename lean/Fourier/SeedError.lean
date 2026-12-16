import Fourier.SeedCount
import Mathlib.Tactic.Linarith

/-!
# Key collision error in the full coherent norm

Discarding repeated keys here is only an analytical decomposition
of the input. The physical circuit acts unitarily on all seeds.
The good vector is intentionally left subnormalized.
-/

noncomputable section
open scoped Classical
namespace Fourier.Exterior.Seed
variable {ι : Type} [Fintype ι] {k M : ℕ}

def uniform (k M : ℕ) (x : Space ι) : Space (Keys k M × ι) :=
  WithLp.toLp 2 fun a => (weight k M : ℂ) * x a.2

def distinct (k M : ℕ) (x : Space ι) : Space (Keys k M × ι) :=
  WithLp.toLp 2 fun a => if Function.Injective a.1 then (weight k M : ℂ) * x a.2 else 0

theorem scale (k M : ℕ) (x : Space ι) :
    (∑ i, ‖(weight k M : ℂ) * x i‖ ^ 2) = weight k M ^ 2 * ‖x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [norm_mul,mul_pow,Complex.norm_real,Real.norm_eq_abs,sq_abs]

theorem uniform_unit (k : ℕ) (m : 0 < M) (x : Space ι) : ‖uniform k M x‖ = ‖x‖ := by
  have eq : ‖uniform k M x‖ ^ 2 = ‖x‖ ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type]
    change (∑ _ : Keys k M, ∑ i, ‖(weight k M : ℂ) * x i‖ ^ 2) = _
    rw [scale,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← mul_assoc]
    rw [weight,inv_pow,Real.sq_sqrt (count_pos k m).le,mul_inv_cancel₀ (count_pos k m).ne',
      one_mul]
  nlinarith [norm_nonneg (uniform k M x),norm_nonneg x]

theorem collision_norm (k M : ℕ) (x : Space ι) :
    dist (uniform k M x) (distinct k M x) ^ 2 =
      (Fintype.card (Bad k M) : ℝ)*weight k M^2 * ‖x‖^2 := by
  rw [dist_eq_norm_sub,EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type,
    ← Fintype.sum_subtype_add_sum_subtype (fun a : Keys k M => Function.Injective a)]
  have yes (a : {a : Keys k M // Function.Injective a}) (i : ι) :
      (uniform k M x - distinct k M x) (a.val,i) = 0 := by
    simp [uniform,distinct,a.property]
  have no (a : Bad k M) (i : ι) :
      (uniform k M x - distinct k M x) (a.val,i) = (weight k M : ℂ)*x i := by
    simp [uniform,distinct,a.property]
  simp only [yes,no,norm_zero,ne_eq,OfNat.ofNat_ne_zero,not_false_eq_true,zero_pow,
    Finset.sum_const_zero,zero_add]
  rw [Finset.sum_const,scale,Finset.card_univ,nsmul_eq_mul,mul_assoc]

theorem collision_error {p h w : ℕ} (cap : k ≤ 2^h) (fit : 2*h + 2*p ≤ w) (x : Space ι) :
    dist (uniform k (2^w) x) (distinct k (2^w) x) ≤ ((2:ℝ)^p)⁻¹ * ‖x‖ := by
  apply le_of_sq_le_sq _ (by positivity)
  rw [collision_norm,mul_pow]
  exact mul_le_mul_of_nonneg_right (budget cap fit) (sq_nonneg _)

end Fourier.Exterior.Seed
