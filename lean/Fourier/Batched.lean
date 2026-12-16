import Fourier.Superposition
import Fourier.Young

/-!
# Conditional batched Young QFT theorem

This generic theorem takes representation data as a parameter. The
specialization in Fourier.Canonical constructs the data for every public
cap and gives inverse error on the entire clean output. The local circuit
estimates and the ideal basis computation are still hypotheses.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young
open Contents Hybrid

/-- The sizes 0 through n are independent coherent sectors. -/
abbrev Input (n : ℕ) (R : Type) := (Σ d : Fin (n+1), GroupN d.val) × R
abbrev Output (n : ℕ) (R : Type) := (Σ d : Fin (n+1), Label d.val) × R

structure Data (n : ℕ) where
  rep : (d : Fin (n+1)) → YoungFamily d.val
  generators : ∀ d, Generators (rep d)
  dimension : ∀ d : Fin (n+1),
    (∑ μ : Shape d.val, Fintype.card (Tableau μ) ^ 2) = d.val.factorial

variable {n : ℕ} {R : Type} [Fintype R] (D : Data n)

/-- A column of the exact transform tensored with identity on R.
The retained size and reference are unchanged in every summand. -/
def column (a : Input n R) : EuclideanSpace ℂ (Output n R) :=
  ∑ l : Label a.1.1.val,
    qft (D.generators a.1.1) (D.dimension a.1.1) (Pi.single a.1.2 1) l •
      EuclideanSpace.basisFun (Output n R) ℂ (⟨a.1.1,l⟩,a.2)

/-- Explicit coefficients in the (shape, row tableau, column tableau) convention. -/
theorem column_formula (d : Fin (n+1)) (g : GroupN d.val) (r : R) :
    column D (⟨d,g⟩,r) =
      ∑ l : Label d.val,
        ((Real.sqrt ((Fintype.card (Tableau l.1) : ℝ) / d.val.factorial) *
          (D.rep d).rep l.1 g l.2.1 l.2.2 : ℝ) : ℂ) •
          EuclideanSpace.basisFun (Output n R) ℂ (⟨d,l⟩,r) := by
  unfold column
  apply Finset.sum_congr rfl
  rintro ⟨μ,P,Q⟩ _
  simp [qft_apply, Pi.single_apply]

def target (x : EuclideanSpace ℂ (Input n R)) := byColumns (column D) x

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
    {A B ε : ℝ} {price : Step E → ℕ} {groups : List (List (Step E))}
    {ss : List (Step E)} {peak : ℕ}
    {input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] E}
    {output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] E}

/-- An implementation theorem conditional on local bills, ideal basis
action and promises. It does not construct the inputs to these hypotheses.
The inverse is compared on the clean ideal image. -/
theorem batched_qft (hA : 0 ≤ A) (hB : 0 ≤ B) (hε : 0 < ε)
    (bills : Billed n (bits ε) A B price [⟨.grid, n⟩] groups [] ss peak)
    (basis : BasisProof ss input output (column D)) :
    Guarantee n (bits ε) groups.length (gateConstant A) (spaceConstant B) price ss peak ε ∧
    ∀ x : EuclideanSpace ℂ (Input n R),
      dist (run ss (input x)) (output (target D x)) ≤ ε/2 * ‖x‖ ∧
      dist ((run ss).symm (output (target D x))) (input x) ≤ ε/2 * ‖x‖ := by
  have g := batched_accuracy hA hB hε bills
  exact ⟨g, basis.approx g⟩

end Fourier.Young
