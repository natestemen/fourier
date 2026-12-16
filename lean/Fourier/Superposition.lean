import Fourier.Accuracy
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# From ideal basis computations to the coherent circuit bound

Only ideal equalities are extended by linearity. Physical approximation
on basis states alone would not suffice for this argument.
-/

noncomputable section
namespace Fourier.Hybrid
open scoped Classical

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]

/-- On its promised subspace, each ideal operation is the restriction
of a linear map. The physical action can leak out of this subspace. -/
def LinearOnPromise (s : Step E) : Prop :=
  ∃ (P : Submodule ℂ E) (L : E →ₗ[ℂ] E), (∀ x, s.promise x ↔ x ∈ P) ∧
    ∀ x, x ∈ P → s.ideal x = L x

variable {ι : Type*} [Fintype ι] {ss : List (Step E)}

/-- A basis proof of every ideal prefix promise suffices. -/
theorem combine (lin : ∀ s ∈ ss, LinearOnPromise s)
    (u : ι → E) (valid : ∀ i, Valid ss (u i)) (x : ι → ℂ) :
    Valid ss (∑ i, x i • u i) ∧
    spec ss (∑ i, x i • u i) = ∑ i, x i • spec ss (u i) := by
  induction ss generalizing u with
  | nil => simp [Valid, spec]
  | cons s ss ih =>
    obtain ⟨P, L, hp, he⟩ := lin s List.mem_cons_self
    have hm (i) : u i ∈ P := (hp _).mp (valid i).1
    have sum : (∑ i, x i • u i) ∈ P := P.sum_mem (fun i _ => P.smul_mem _ (hm i))
    have act : s.ideal (∑ i, x i • u i) = ∑ i, x i • s.ideal (u i) := by
      rw [he _ sum, map_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [he _ (hm i), map_smul]
    have tail := ih (fun t ht => lin _ (List.mem_cons_of_mem _ ht))
      (fun i => s.ideal (u i)) (fun i => (valid i).2)
    simp only [Valid, spec, act]
    exact ⟨⟨(hp _).mpr sum, tail.1⟩, tail.2⟩

variable {κ : Type*} [Fintype κ]

/-- Input and output are embedded isometrically into a common ambient
space including all scratch. Each column is a complete ideal output. -/
structure BasisProof (ss : List (Step E))
    (input : EuclideanSpace ℂ ι →ₗᵢ[ℂ] E)
    (output : EuclideanSpace ℂ κ →ₗᵢ[ℂ] E)
    (col : ι → EuclideanSpace ℂ κ) : Prop where
  linear : ∀ s ∈ ss, LinearOnPromise s
  promises : ∀ i, Valid ss (input (EuclideanSpace.basisFun ι ℂ i))
  action : ∀ i, spec ss (input (EuclideanSpace.basisFun ι ℂ i)) = output (col i)

def byColumns (col : ι → EuclideanSpace ℂ κ) (x : EuclideanSpace ℂ ι) :=
  ∑ i, x i • col i

variable {input : EuclideanSpace ℂ ι →ₗᵢ[ℂ] E} {output : EuclideanSpace ℂ κ →ₗᵢ[ℂ] E}
    {col : ι → EuclideanSpace ℂ κ}

theorem BasisProof.coherent (h : BasisProof ss input output col) (x : EuclideanSpace ℂ ι) :
    Valid ss (input x) ∧ spec ss (input x) = output (byColumns col x) := by
  have full := combine h.linear _ h.promises (fun i => x i)
  have expand : ∑ i, x i • input (EuclideanSpace.basisFun ι ℂ i) = input x := by
    simp_rw [← map_smul, ← map_sum]
    exact congrArg input ((EuclideanSpace.basisFun ι ℂ).sum_repr x)
  rw [expand] at full
  refine ⟨full.1, full.2.trans ?_⟩
  simp only [byColumns, map_sum, map_smul, h.action]

theorem BasisProof.approx {n p calls peak : ℕ} {A B ε : ℝ} {price : Step E → ℕ}
    (h : BasisProof ss input output col) (g : Guarantee n p calls A B price ss peak ε)
    (x : EuclideanSpace ℂ ι) :
    dist (run ss (input x)) (output (byColumns col x)) ≤ ε/2 * ‖x‖ ∧
    dist ((run ss).symm (output (byColumns col x))) (input x) ≤ ε/2 * ‖x‖ := by
  obtain ⟨valid, ideal⟩ := h.coherent x
  rw [← ideal, ← input.norm_map x]
  exact ⟨g.forward _ valid, g.inverse _ valid⟩

end Fourier.Hybrid
