import Fourier.PaddedSector

/-!
# Batched lane operators with a shared spectator

A single reference matrix is applied independently to each lane.
Costs of physical words will be charged once for the batch. A local
operator error incurs one factor of the number of lanes, including
on inputs entangled with the retained seed register.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
variable {α β γ T : Type} [Fintype α] [Fintype β] [Fintype γ] [Fintype T]
    [LinearOrder α] [LinearOrder β] [LinearOrder γ] {k : ℕ}

abbrev Block (T : Type) (k : ℕ) (α : Type) := Space (T × (Fin k → α))

def fiber (z : Block T k α) (i : T) : Space (Fin k → α) :=
  WithLp.toLp 2 fun j => z (i,j)

def action (U : Matrix β α ℂ) (z : Block T k α) : Block T k β :=
  WithLp.toLp 2 fun i => ((tensor k U).toEuclideanLin (fiber z i.1)) i.2

omit [LinearOrder β] [Fintype T] [Fintype β] in
theorem restrict (U : Matrix β α ℂ) (z : Block T k α) (i : T) :
    fiber (action U z) i = (tensor k U).toEuclideanLin (fiber z i) := rfl

omit [LinearOrder γ] [Fintype T] [Fintype γ] in
theorem compose (V : Matrix γ β ℂ) (U : Matrix β α ℂ) (z : Block T k α) :
    action (V * U) z = action V (action U z) := by
  ext i
  simp only [action,tensor_mul,apply_mul]
  rfl

omit [Fintype T] in
theorem identity (z : Block T k α) : action (1 : Matrix α α ℂ) z = z := by
  ext i
  simp [action,tensor_one,fiber]

omit [LinearOrder α] in
theorem split_norm (z : Block T k α) : ‖z‖^2 = ∑ i, ‖fiber z i‖^2 := by
  simp only [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type,fiber]

omit [LinearOrder β] in
theorem norm {U : Matrix β α ℂ} (hU : Uᴴ * U = 1) (z : Block T k α) :
    ‖action U z‖ = ‖z‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [split_norm,restrict,norm_of_columns (tensor_columns _ hU)]

theorem error {U V : Matrix β α ℂ} (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    {η : ℝ} (hη : 0 ≤ η)
    (he : ∀ x : Space α, dist (U.toEuclideanLin x) (V.toEuclideanLin x) ≤ η * ‖x‖)
    (z : Block T k α) :
    dist (action U z) (action V z) ≤ (k:ℝ)*η*‖z‖ := by
  simp only [dist_eq_norm_sub] at he ⊢
  apply le_of_sq_le_sq _ (by positivity)
  rw [split_norm,mul_pow,split_norm z,Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_pow]
  have b := tensor_error k hU hV hη he (fiber z i)
  exact pow_le_pow_left₀ (norm_nonneg _) b 2

end Fourier.Exterior.Batch
