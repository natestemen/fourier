import Fourier.Unitary
import Fourier.Dimension
import Fourier.Representation

/-!
# The Young QFT with all representation data supplied

The equivalence, coefficient formula, and inner product identity below
are independent of the existence of a circuit. Only the implementation
theorem at the end uses a schedule and an ideal basis computation.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young
open Contents Hybrid

def canonical (n : ℕ) : Data n where
  rep d := representation d.val
  generators d := generator_laws d.val
  dimension d := dimension d.val

/-- The exact two-index transform. Its inverse is the conjugate transpose. -/
def fourier (n : ℕ) : (GroupN n → ℂ) ≃ₗ[ℂ] (Label n → ℂ) :=
  qft (generator_laws n) (dimension n)

variable {n : ℕ}

theorem fourier_apply (x : GroupN n → ℂ) (μ : Shape n) (P Q : Tableau μ) :
    fourier n x ⟨μ,P,Q⟩ = ∑ g : GroupN n,
      ((Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) *
        (representation n).rep μ g P Q : ℝ) : ℂ) * x g :=
  qft_apply (generator_laws n) (dimension n) x μ P Q

theorem parseval (x y : GroupN n → ℂ) :
    (∑ a, conj (fourier n x a) * fourier n y a) = ∑ g, conj (x g) * y g :=
  Transform.parseval (coefficients n)
    (by simpa [GroupN, Fintype.card_perm] using dimension n) x y

theorem inverse_formula (y : Label n → ℂ) (g : GroupN n) :
    (fourier n).symm y g = ∑ l : Label n,
      ((Real.sqrt ((Fintype.card (Tableau l.1) : ℝ) / n.factorial) *
        (representation n).rep l.1 g l.2.1 l.2.2 : ℝ) : ℂ) * y l := by
  change Transform.adjoint (coefficients n) y g = _
  have he : Fintype.card (GroupN n) = n.factorial := by simp [GroupN, Fintype.card_perm]
  simp only [Transform.adjoint, Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply,
    Transform.matrix, Matrix.of_apply, Complex.star_def, Complex.conj_ofReal, he]
  rfl

variable {R : Type} [Fintype R] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
    {A B ε : ℝ} {price : Step E → ℕ} {groups : List (List (Step E))}
    {ss : List (Step E)} {peak : ℕ}
    {input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] E}
    {output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] E}

/-- Only the local circuit accounting and the ideal action on the clean
basis remain circuit hypotheses. The representation and dimension identity
are theorems for the indicated tableau convention at every size. -/
theorem canonical_batched_qft (hA : 0 ≤ A) (hB : 0 ≤ B) (hε : 0 < ε)
    (bills : Billed n (bits ε) A B price [⟨.grid, n⟩] groups [] ss peak)
    (basis : BasisProof ss input output (column (canonical n))) :
    Guarantee n (bits ε) groups.length (gateConstant A) (spaceConstant B) price ss peak ε ∧
    (∀ x : EuclideanSpace ℂ (Input n R),
      dist (run ss (input x)) (output (unitary (canonical n) x)) ≤ ε/2 * ‖x‖) ∧
    (∀ y : EuclideanSpace ℂ (Output n R),
      dist ((run ss).symm (output y)) (input ((unitary (canonical n)).symm y)) ≤
        ε/2 * ‖y‖) := by
  obtain ⟨g, err⟩ := batched_qft (canonical n) hA hB hε bills basis
  refine ⟨g, ?_, inverse_bound (canonical n) g basis⟩
  intro x
  rw [unitary_eq_target]
  exact (err x).1

end Fourier.Young
