import Fourier.SingletonColumnLocal

/-!
# Restricting a unitary to a full submatrix

The rows of a unitary submatrix already have mass one. Their entries
outside the selected columns vanish, so a restriction identity applies
even to inputs in superposition with other exterior assignments.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Slice

variable {I J A B : Type} [Fintype I] [Fintype J] [Fintype A] [Fintype B]

def Preserves (U : (I → ℂ) →ₗ[ℂ] J → ℂ) :=
  ∀ v w, (∑ j, conj (U v j) * U w j) = ∑ i, conj (v i) * w i

variable (U : (I → ℂ) →ₗ[ℂ] J → ℂ)

theorem row_one (h : Preserves U) (onto : Function.Surjective U) (j : J) :
    ∑ i, Complex.normSq (U (Pi.single i 1) j) = 1 := by
  obtain ⟨w,hw⟩ := onto (Pi.single j 1)
  have col (i : I) : U (Pi.single i 1) j = conj (w i) := by
    have e := h w (Pi.single i 1)
    rw [hw] at e
    simpa [Pi.single_apply] using e
  have norm := h w w
  rw [hw] at norm
  simp only [col,Complex.normSq_conj]
  apply Complex.ofReal_injective
  rw [Complex.ofReal_sum,Complex.ofReal_one]
  simpa [Pi.single_apply,Complex.normSq_eq_conj_mul_self] using norm.symm

omit [Fintype J] in
theorem expand (v : I → ℂ) (y : J) :
    U v y = ∑ x, v x * U (Pi.single x 1) y := by
  have e : ∑ i, v i • (Pi.single i 1 : I → ℂ) = v := by
    funext i
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [← e,map_sum,Finset.sum_apply]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul]

theorem restrict (V : (A → ℂ) →ₗ[ℂ] B → ℂ) (e : I → A) (inj : Function.Injective e)
    (h : Preserves U) (onto : Function.Surjective U)
    (h' : Preserves V) (onto' : Function.Surjective V) (y : J) (z : B)
    (entry : ∀ x, V (Pi.single (e x) 1) z = U (Pi.single x 1) y) (v : A → ℂ) :
    V v z = U (v ∘ e) y := by
  let d := Finset.univ.image e
  have eq : ∑ a ∈ d, Complex.normSq (V (Pi.single a 1) z) = 1 := by
    unfold d
    rw [Finset.sum_image inj.injOn]
    simp only [entry,row_one U h onto]
  have rest : ∑ a ∈ Finset.univ \ d, Complex.normSq (V (Pi.single a 1) z) = 0 := by
    rw [Finset.sum_sdiff_eq_sub (Finset.subset_univ d),row_one V h' onto',eq,sub_self]
  rw [expand V,expand U,← Finset.sum_sdiff (Finset.subset_univ d)]
  have zero : ∑ a ∈ Finset.univ \ d, v a * V (Pi.single a 1) z = 0 := by
    refine Finset.sum_eq_zero fun a ha => ?_
    have h0 := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Complex.normSq_nonneg _)).mp rest a ha
    rw [Complex.normSq_eq_zero.mp h0,mul_zero]
  rw [zero,zero_add]
  unfold d
  rw [Finset.sum_image inj.injOn]
  exact Finset.sum_congr rfl fun x _ => by rw [entry];rfl

end Fourier.RectangleSchedule.UnitGrid.Slice
