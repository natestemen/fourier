import Fourier.OrthogonalForm
import Fourier.PermLift
import Fourier.Young

/-!
# Constructing the real Young orthogonal representations

The lift is specified on all adjacent transpositions. Sorting-path
independence gives a homomorphism, and uniqueness fixes every matrix
entry independently of the witness chosen by the existence proof.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young
open Contents Equiv

variable {n : ℕ}

private theorem exists_action (μ : Shape n) :
    ∃ f : GroupN n →* Matrix (Tableau μ) (Tableau μ) ℝ,
      ∀ i j : Fin n, i.val + 1 = j.val → f (swap i j) = generator μ i j :=
  PermLift.lift (generator μ) (generator_sq μ) (generator_far μ) (generator_braid μ)

def orthogonalAction (μ : Shape n) := (exists_action μ).choose

theorem action_swap (μ : Shape n) (i j : Fin n) (hij : i.val + 1 = j.val) :
    orthogonalAction μ (swap i j) = generator μ i j :=
  (exists_action μ).choose_spec i j hij

theorem action_unique (μ : Shape n) (f : GroupN n →* Matrix (Tableau μ) (Tableau μ) ℝ)
    (h : ∀ i j : Fin n, i.val + 1 = j.val → f (swap i j) = generator μ i j) :
    f = orthogonalAction μ :=
  PermLift.hom_ext fun i j hij => (h i j hij).trans (action_swap μ i j hij).symm

/-- The chosen convention has nonnegative off-diagonal adjacent entries. -/
def representation (n : ℕ) : YoungFamily n where
  rep := fun μ g => orthogonalAction μ g
  one := fun μ => map_one _
  mul := fun μ g h => map_mul _ g h
  inv := fun μ => PermLift.inv_eq_transpose (orthogonalAction μ) fun i j hij => by
    rw [action_swap μ i j hij, symmetric]

theorem representation_swap (μ : Shape n) (i j : Fin n) (hij : i.val + 1 = j.val) :
    (representation n).rep μ (swap i j) = generator μ i j :=
  action_swap μ i j hij

theorem generator_laws (n : ℕ) : Generators (representation n) where
  axial := by
    intro μ i j hij T
    rw [representation_swap μ i j hij]
    exact generator_axial hij T
  support := by
    intro μ i j hij S T hne hs
    rw [representation_swap μ i j hij] at hs
    exact generator_support hij S T hne hs

/-- The coefficient identities now have no representation hypotheses. -/
def coefficients (n : ℕ) : Carrier.Orthogonal (GroupN n) (Tableau (n := n)) :=
  Schur.ofSpectrum (representation n) (spectrum (generator_laws n))

end Fourier.Young
