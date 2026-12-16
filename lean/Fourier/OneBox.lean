import Fourier.Induction

/-!
# Unitarity of a single induction block

Hold the previous shape and right tableau fixed. In the joint induction
map the resulting columns are supported exactly on the successor sector.
Restrict their inner products to this sector, then use the branching
count to get the opposite matrix identity. Column norms alone would
leave interference between different tags unchecked.
-/

noncomputable section
namespace Fourier.Young.OneBox
open Contents
open scoped Classical ComplexConjugate Matrix

variable {n : ℕ} (μ : Shape n)

abbrev Source := Fin (n+1) × Tableau μ
abbrev Destination := Σ ν : {ν : Shape (n+1) // μ.val ≤ ν.val}, Tableau ν.val

def matrix : Matrix (Destination μ) (Source μ) ℂ :=
  Matrix.of fun a u => oneBox a.1.property a.2 u.1 u.2

theorem size : Fintype.card (Destination μ) = Fintype.card (Source μ) := by
  have h : (∑ ν : Shape (n+1) with μ.val ≤ ν.val, Fintype.card (Tableau ν)) =
      (n+1) * Fintype.card (Tableau μ) := by
    rw [Finset.sum_filter]
    simpa [inc, ite_mul] using branch_up μ
  rw [Finset.sum_subtype _ (p := fun ν : Shape (n+1) => μ.val ≤ ν.val)
    (by intro ν; simp)] at h
  rw [Fintype.card_sigma, Fintype.card_prod, Fintype.card_fin]
  exact h

variable {μ} (T : Tableau μ)

private def dest (a : Destination μ) : Label (n+1) :=
  ⟨a.1.val, a.2, addLast a.1.property T⟩

private theorem dest_inj : Function.Injective (dest T) := by
  rintro ⟨⟨ν,h⟩,S⟩ ⟨⟨κ,k⟩,R⟩ he
  have hn : ν = κ := congrArg Sigma.fst he
  subst κ
  have hs : S = R := congrArg Prod.fst (eq_of_heq (Sigma.ext_iff.mp he).2)
  subst R
  rfl

private def delta (u : Source μ) (i : Fin (n+1)) (l : Label n) : ℂ :=
  if i = u.1 ∧ l = ⟨μ,u.2,T⟩ then 1 else 0

private theorem on_block (a : Destination μ) (u : Source μ) :
    inductionStep n (delta T u) (dest T a) = matrix μ a u := by
  obtain ⟨⟨ν,h⟩,S⟩ := a
  unfold dest
  rw [induction_step_apply]
  have eq (P : Tableau μ) : (⟨μ,P,T⟩ : Label n) = ⟨μ,u.2,T⟩ ↔ P = u.2 := by
    constructor
    · intro he
      exact congrArg Prod.fst (eq_of_heq (Sigma.ext_iff.mp he).2)
    · rintro rfl
      rfl
  simp [delta, eq, matrix, ite_and, mul_ite]

private theorem off_block (u : Source μ) (a : Label (n+1)) (ha : a ∉ Set.range (dest T)) :
    inductionStep n (delta T u) a = 0 := by
  obtain ⟨ν,S,R⟩ := a
  obtain ⟨⟨κ,L,h⟩,rfl⟩ := (branchEquiv ν).surjective R
  change inductionStep n (delta T u) ⟨ν,S,addLast h L⟩ = 0
  rw [induction_step_apply]
  have ne (P : Tableau κ) : (⟨κ,P,L⟩ : Label n) ≠ ⟨μ,u.2,T⟩ := by
    intro he
    have hs : κ = μ := congrArg Sigma.fst he
    subst κ
    have hl : L = T := congrArg Prod.snd (eq_of_heq (Sigma.ext_iff.mp he).2)
    subst L
    exact ha ⟨⟨⟨ν,h⟩,S⟩, rfl⟩
  simp [delta, ne]

private theorem delta_dot (u v : Source μ) :
    (∑ i, ∑ l, conj (delta T u i l) * delta T v i l) = if u = v then 1 else 0 := by
  simp [delta, ite_and, mul_ite, Finset.sum_ite_irrel, Prod.ext_iff]
  split_ifs <;> simp_all

variable (μ)

/-- Includes orthogonality between columns with distinct permutation tags. -/
theorem columns : (matrix μ)ᴴ * matrix μ = 1 := by
  obtain ⟨T⟩ := tableau_nonempty μ
  ext u v
  rw [Matrix.one_apply, Matrix.mul_apply, ← delta_dot T, ← induction_step_parseval]
  refine Fintype.sum_of_injective (dest T) (dest_inj T) _ _ ?_ ?_
  · intro a ha
    rw [off_block T u a ha, map_zero, zero_mul]
  · intro a
    rw [on_block, on_block, Matrix.conjTranspose_apply, Complex.star_def]

theorem rows : matrix μ * (matrix μ)ᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq (Destination μ) (Source μ) ℂ (size μ)).mpr (columns μ)

end Fourier.Young.OneBox
