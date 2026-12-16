import Fourier.Transversal
import Fourier.Canonical
import Fourier.BranchWeights

/-!
# One-box Fourier induction

We first derive the coefficient formula by restricting the right tableau
and expanding the action of the transversal. We then identify the resulting
transform on all tags and both previous tableau indices with the composition
of two Fourier equivalences. This proves unitarity for arbitrary input
amplitudes, independently of the normalization of individual columns.
-/

noncomputable section
open scoped Classical ComplexConjugate Matrix
namespace Fourier.Young
open Contents

variable {n : ℕ} {μ : Shape n} {ν : Shape (n+1)}

theorem coset_rep (h : μ.val ≤ ν.val) (Q : Tableau ν) (T : Tableau μ)
    (i : Fin (n+1)) (g : GroupN n) :
    (representation (n+1)).rep ν (cycle i * fixLast g) Q (addLast h T) =
      ∑ P : Tableau μ, (representation (n+1)).rep ν (cycle i) Q (addLast h P) *
        (representation n).rep μ g P T := by
  have hm := congrArg (fun A => (representation (n+1)).rep ν (cycle i) * A) (restriction h g)
  dsimp only at hm
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, ← (representation _).mul] at hm
  have col (A : Matrix (Tableau ν) (Tableau ν) ℝ) (P : Tableau μ) :
      (A * inclusion h) Q P = A Q (addLast h P) := by
    simp [Matrix.mul_apply, inclusion, mul_ite]
  rw [← col ((representation (n+1)).rep ν (cycle i * fixLast g)) T, hm, Matrix.mul_apply]
  simp_rw [col]

/-- Entry of the fixed-predecessor induction matrix, with the new shape
and left tableau as output and the tag and old left tableau as input. -/
def oneBox (h : μ.val ≤ ν.val) (Q : Tableau ν) (i : Fin (n+1)) (P : Tableau μ) : ℂ :=
  ((weight μ ν * (representation (n+1)).rep ν (cycle i) Q (addLast h P) : ℝ) : ℂ)

private theorem weighted_coset (h : μ.val ≤ ν.val) (Q : Tableau ν) (T : Tableau μ)
    (i : Fin (n+1)) (g : GroupN n) (z : ℂ) :
    ((Real.sqrt ((Fintype.card (Tableau ν) : ℝ) / (n+1).factorial) *
      (representation (n+1)).rep ν (cycle i * fixLast g) Q (addLast h T) : ℝ) : ℂ) * z =
    ∑ P : Tableau μ, oneBox h Q i P *
      (((Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) *
        (representation n).rep μ g P T : ℝ) : ℂ) * z) := by
  rw [coset_rep h, ← weight_mul_sqrt μ ν, Finset.mul_sum, Complex.ofReal_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro P _
  simp only [oneBox, Complex.ofReal_mul]
  ring

/-- The actual Fourier recursion for an arbitrary coherent input. Every
right tableau occurs exactly once by the predecessor bijection. -/
theorem recurrence (x : GroupN (n+1) → ℂ) (h : μ.val ≤ ν.val) (Q : Tableau ν)
    (T : Tableau μ) :
    fourier (n+1) x ⟨ν,Q,addLast h T⟩ =
      ∑ i : Fin (n+1), ∑ P : Tableau μ, oneBox h Q i P *
        fourier n (fun g => x (cycle i * fixLast g)) ⟨μ,P,T⟩ := by
  rw [fourier_apply, ← Equiv.sum_comp (cosets n), Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  simp only [cosets_apply, weighted_coset h, fourier_apply, Finset.mul_sum]
  exact Finset.sum_comm

/-- Apply the smaller Fourier transform within each tag. -/
def tagged (n : ℕ) : (GroupN (n+1) → ℂ) ≃ₗ[ℂ] (Fin (n+1) → Label n → ℂ) where
  toFun x i := fourier n (fun g => x (cosets n (i,g)))
  invFun y g := (fourier n).symm (y ((cosets n).symm g).1) ((cosets n).symm g).2
  left_inv x := by
    funext g
    obtain ⟨⟨i,p⟩, rfl⟩ := (cosets n).surjective g
    simp only [Equiv.symm_apply_apply, LinearEquiv.symm_apply_apply]
  right_inv y := by
    funext i
    simp only [Equiv.symm_apply_apply, LinearEquiv.apply_symm_apply]
  map_add' x y := by
    funext i
    exact map_add (fourier n) (fun g => x (cosets n (i,g))) (fun g => y (cosets n (i,g)))
  map_smul' c x := by
    funext i
    exact map_smul (fourier n) c (fun g => x (cosets n (i,g)))

/-- The joint induction map is uniquely determined by the Fourier recursion. -/
def inductionStep (n : ℕ) : (Fin (n+1) → Label n → ℂ) ≃ₗ[ℂ] (Label (n+1) → ℂ) :=
  (tagged n).symm.trans (fourier (n+1))

theorem induction_step_fourier (x : GroupN (n+1) → ℂ) :
    inductionStep n (tagged n x) = fourier (n+1) x := by
  simp [inductionStep]

theorem induction_step_apply (y : Fin (n+1) → Label n → ℂ) (h : μ.val ≤ ν.val)
    (Q : Tableau ν) (T : Tableau μ) :
    inductionStep n y ⟨ν,Q,addLast h T⟩ =
      ∑ i : Fin (n+1), ∑ P : Tableau μ, oneBox h Q i P * y i ⟨μ,P,T⟩ := by
  obtain ⟨x, rfl⟩ := (tagged n).surjective y
  rw [induction_step_fourier]
  exact recurrence x h Q T

theorem induction_step_parseval (x y : Fin (n+1) → Label n → ℂ) :
    (∑ a, conj (inductionStep n x a) * inductionStep n y a) =
      ∑ i, ∑ l, conj (x i l) * y i l := by
  obtain ⟨u, rfl⟩ := (tagged n).surjective x
  obtain ⟨v, rfl⟩ := (tagged n).surjective y
  rw [induction_step_fourier, induction_step_fourier, parseval,
    ← Equiv.sum_comp (cosets n), Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  exact (parseval (n := n) (fun g => u (cosets n (i,g))) (fun g => v (cosets n (i,g)))).symm

end Fourier.Young
