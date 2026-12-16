import Fourier.SeedWedge

/-!
# Tensor evolution with the sorted seeds retained

The same spectator multiplies every input column. Its norm factor
is at most one, so retaining it costs no extra approximation factor.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Seed
open Equiv
variable {k M : ℕ} {ι : Type} [Fintype ι]

theorem distinct_le (k M : ℕ) (m : 0 < M) (x : Space ι) :
    ‖distinct k M x‖ ≤ ‖x‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  conv_rhs => rw [← uniform_unit k m x]
  rw [EuclideanSpace.norm_sq_eq,EuclideanSpace.norm_sq_eq]
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases h : Function.Injective i.1
  · simp [distinct,uniform,h]
  · simp [distinct,h]

theorem placements (k M : ℕ) :
    Fintype.card (Basis (Fin M) k) * k.factorial ≤ Fintype.card (Keys k M) := by
  have t := (Fintype.card_congr (samples (Fin M) k)).trans_le
    (Fintype.card_le_of_injective _ Subtype.val_injective)
  rwa [Fintype.card_prod,Fintype.card_perm,Fintype.card_fin] at t

theorem spectator_le (k M : ℕ) (m : 0 < M) (x : Space ι) :
    ‖spectator k M x‖ ≤ ‖x‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type]
  change (∑ _ : Basis (Fin M) k, ∑ i, ‖((weight k M : ℂ) / amplitude k)*x i‖ ^ 2) ≤ _
  simp only [norm_mul,mul_pow,norm_div,Complex.norm_real,Real.norm_eq_abs,div_pow,sq_abs,
    ← Finset.mul_sum,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← EuclideanSpace.norm_sq_eq]
  rw [← mul_assoc]
  apply mul_le_of_le_one_left (sq_nonneg _)
  rw [weight,amplitude,inv_pow,inv_pow,Real.sq_sqrt (count_pos k m).le,
    Real.sq_sqrt (Nat.cast_nonneg _),div_inv_eq_mul,mul_comm _ (k.factorial : ℝ),
    mul_right_comm, mul_comm (k.factorial : ℝ), ← div_eq_mul_inv,div_le_iff₀ (count_pos k m),one_mul]
  exact_mod_cast placements k M

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]

def along (U : Matrix β α ℂ) (z : Space (Basis (Fin M) k × (Fin k → α))) :
    Space (Basis (Fin M) k × (Fin k → β)) :=
  WithLp.toLp 2 fun i =>
    ((tensor k U).toEuclideanLin (WithLp.toLp 2 fun j => z (i.1,j))) i.2

omit [LinearOrder β] in
theorem along_spectator (U : Matrix β α ℂ) (x : Space (Fin k → α)) :
    along U (spectator k M x) = spectator k M ((tensor k U).toEuclideanLin x) := by
  ext i
  change (tensor k U).toEuclideanLin (((weight k M : ℂ) / amplitude k) • x) i.2 = _
  rw [map_smul]
  rfl

theorem along_prepared (M : ℕ) (U : Matrix β α ℂ) (x : Space (Basis α k)) :
    along U (prepared M x) = prepared M ((compound k U).toEuclideanLin x) := by
  rw [prepared,prepared,along_spectator,← apply_mul,intertwine,apply_mul]

theorem prepared_le (M : ℕ) (m : 0 < M) (x : Space (Basis α k)) :
    ‖prepared M x‖ ≤ ‖x‖ := by
  exact (spectator_le _ M m _).trans_eq (norm_of_columns (wedge_columns α k) x)

end Fourier.Exterior.Seed
