import Fourier.Contents
import Fourier.Schur
import Mathlib.Data.Fintype.Perm
import Mathlib.Tactic.Linarith

/-!
# Jucys–Murphy diagonalization from adjacent generator entries

The real representation laws are inputs. Of the generator formula we
use only the diagonal times the axial distance and the support off the
diagonal. Consecutive transpositions propagate the diagonal observables.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young
open Contents Equiv

abbrev GroupN (n : ℕ) := Perm (Fin n)
abbrev YoungFamily (n : ℕ) := Schur.Family (GroupN n) (Tableau (n := n))

variable {n : ℕ} (ρ : YoungFamily n)

/-- Local facts about the adjacent matrices. No joint eigenvalue, Schur
orthogonality, irreducibility or dimension formula is assumed here. -/
structure Generators : Prop where
  axial : ∀ (μ : Shape n) (i j : Fin n), i.val + 1 = j.val → ∀ T : Tableau μ,
    ρ.rep μ (swap i j) T T * (eigen μ T j - eigen μ T i) = 1
  support : ∀ (μ : Shape n) (i j : Fin n), i.val + 1 = j.val → ∀ S T : Tableau μ,
    S ≠ T → ρ.rep μ (swap i j) S T ≠ 0 → ∀ k, S.box k = T.box (swap i j k)

def earlier (i : Fin n) := Finset.univ.filter fun a => a < i
def jm (μ : Shape n) (i : Fin n) := ∑ a ∈ earlier i, ρ.rep μ (swap a i)
def weights (i : Fin n) (g : GroupN n) : ℝ := ∑ a ∈ earlier i, if swap a i = g then 1 else 0

theorem weighted (μ : Shape n) (i : Fin n) :
    ∑ g : GroupN n, weights i g • ρ.rep μ g = jm ρ μ i := by
  unfold weights jm
  ext S T
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp [ite_mul]

theorem jm_step (μ : Shape n) (i j : Fin n) (hij : i.val + 1 = j.val) :
    jm ρ μ j = ρ.rep μ (swap i j) + ρ.rep μ (swap i j) * jm ρ μ i * ρ.rep μ (swap i j) := by
  have step : earlier j = insert i (earlier i) := by
    ext a
    simp [earlier]
    omega
  unfold jm
  rw [step, Finset.sum_insert (by simp [earlier]), Matrix.mul_sum, Matrix.sum_mul]
  congr 1
  apply Finset.sum_congr rfl
  intro a ha
  have hai : a < i := (Finset.mem_filter.mp ha).2
  have haj : a ≠ j := by omega
  rw [← ρ.mul, ← ρ.mul, mul_swap_eq_swap_mul (swap i j) a i,
    swap_apply_of_ne_of_ne hai.ne haj,
    swap_apply_left, mul_assoc, swap_mul_self, mul_one]

variable {ρ} (h : Generators ρ)

include h in
theorem adjacent_diagonal (μ : Shape n) (i j : Fin n) (hij : i.val + 1 = j.val) :
    Matrix.diagonal (fun T => eigen μ T j) * ρ.rep μ (swap i j) =
      1 + ρ.rep μ (swap i j) * Matrix.diagonal (fun T => eigen μ T i) := by
  ext S T
  rw [Matrix.diagonal_mul, Matrix.add_apply, Matrix.one_apply, Matrix.mul_diagonal]
  by_cases he : S = T
  · subst S
    rw [if_pos rfl]
    linarith only [h.axial μ i j hij T]
  rw [if_neg he, zero_add, mul_comm]
  by_cases hz : ρ.rep μ (swap i j) S T = 0
  · simp [hz]
  have hb := h.support μ i j hij S T he hz j
  rw [swap_apply_right] at hb
  simp only [eigen, Tableau.content, hb]

private theorem first (μ : Shape n) (T : Tableau μ) (j : Fin n) (hj : j.val = 0) :
    eigen μ T j = 0 := by
  have he : T.box j = (0, 0) := by
    by_contra hne
    have lt : (0,0) < T.box j := lt_of_le_of_ne (by simp [Prod.le_def]) (Ne.symm hne)
    obtain ⟨i, hi, _⟩ := T.earlier j lt
    omega
  simp [eigen, Tableau.content, he]

include h in
theorem diagonal (μ : Shape n) (j : Fin n) :
    jm ρ μ j = Matrix.diagonal (fun T => eigen μ T j) := by
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    by_cases hz : j.val = 0
    · have he : earlier j = ∅ := by
        ext i
        simp [earlier]
        omega
      simp [jm, he, fun T => first μ T j hz]
    let i : Fin n := ⟨j.val - 1, by omega⟩
    have next : i.val + 1 = j.val := by dsimp [i]; omega
    have sq : ρ.rep μ (swap i j) * ρ.rep μ (swap i j) = 1 := by
      rw [← ρ.mul, swap_mul_self, ρ.one]
    have step := congrArg (fun A => A * ρ.rep μ (swap i j)) (adjacent_diagonal h μ i j next)
    dsimp only at step
    rw [mul_assoc, sq, mul_one, add_mul, one_mul] at step
    rw [jm_step ρ μ i j next, ih i (by omega), ← step]

end Fourier.Young
