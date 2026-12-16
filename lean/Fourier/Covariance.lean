import Fourier.Canonical

/-!
# Independent permutation of image and domain labels

The inverse on the domain side gives a transpose of the real right
matrix. Thus the two output tableaux transform with the same convention.
The theorem is on arbitrary complex input amplitudes.
-/

noncomputable section
namespace Fourier.Young
open Contents Equiv

variable {n : ℕ}

def route (a b : GroupN n) : GroupN n ≃ GroupN n :=
  (Equiv.mulLeft a).trans (Equiv.mulRight b⁻¹)

theorem route_apply (a b g : GroupN n) : route a b g = a * g * b⁻¹ := rfl

theorem covariance (a b : GroupN n) (x : GroupN n → ℂ) (μ : Shape n) (P Q : Tableau μ) :
    fourier n (x ∘ (route a b).symm) ⟨μ,P,Q⟩ =
      ∑ T : Tableau μ, ∑ S : Tableau μ,
        ((representation n).rep μ a P S : ℂ) * ((representation n).rep μ b Q T : ℂ) *
          fourier n x ⟨μ,S,T⟩ := by
  rw [fourier_apply, ← Equiv.sum_comp (route a b)]
  simp only [Function.comp_apply, Equiv.symm_apply_apply]
  simp only [route_apply,
    (representation n).mul, (representation n).inv, Matrix.mul_apply,
    Matrix.transpose_apply, Complex.ofReal_mul, Complex.ofReal_sum, fourier_apply,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro T _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro S _
  apply Finset.sum_congr rfl
  intro g _
  ring

end Fourier.Young
