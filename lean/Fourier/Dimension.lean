import Fourier.BranchCount
import Fourier.Corners
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-!
# Sum of squares of the dimensions of the Young representations

The tableau counts are obtained by repeatedly applying the incidence
operator U to the empty shape. The differential relation D U = U D + 1
for the transpose D then gives D U^(n+1) = (n+1) U^n on the empty shape.
Pairing two copies of the level-n counts proves the factorial identity.
-/

noncomputable section
namespace Fourier.Contents
open scoped Classical

private abbrev paths {n : ℕ} (μ : Shape n) := Fintype.card (Tableau μ)

private def emptyShape : Shape 0 := ⟨⊥, rfl⟩

private theorem empty_unique (μ : Shape 0) : μ = emptyShape :=
  Subtype.ext (YoungDiagram.ext (Finset.card_eq_zero.mp μ.property))

private theorem empty_paths (μ : Shape 0) : Fintype.card (Tableau μ) = 1 := by
  have hc : Fintype.card (Fin 0) = Fintype.card ↥μ.val.cells := by
    rw [Fintype.card_fin, Fintype.card_coe]
    exact μ.property.symm
  let T : Tableau μ := ⟨Fintype.equivOfCardEq hc, fun i => Fin.elim0 i⟩
  exact Fintype.card_eq_one_iff.mpr ⟨T, fun _ => Tableau.ext fun i => Fin.elim0 i⟩

private def unitShape : Shape 1 :=
  ⟨⟨{(0,0)}, by
    rintro b ⟨i,j⟩ h hb
    have : b = (0,0) := Finset.mem_singleton.mp hb
    subst b
    simpa [Prod.le_def] using h⟩, rfl⟩

private theorem unit_unique (μ : Shape 1) : μ = unitShape := by
  obtain ⟨⟨i,j⟩, h⟩ := Finset.card_eq_one.mp μ.property
  have hm : (i,j) ∈ μ.val.cells := by rw [h]; simp
  obtain ⟨hi,hj⟩ := Shape.cell_bounds μ hm
  have he : (i,j) = (0,0) := by ext <;> simp <;> omega
  rw [he] at h
  exact Subtype.ext (YoungDiagram.ext h)

private theorem first_up (μ : Shape 0) :
    (∑ ν : Shape 1, inc μ ν * paths ν) = (0+1) * paths μ := by
  rw [Fintype.sum_eq_single unitShape (fun ν h => (h (unit_unique ν)).elim), empty_unique μ]
  have hu : paths unitShape = 1 := by
    rw [paths, branch_down, Fintype.sum_eq_single emptyShape (fun ν h => (h (empty_unique ν)).elim),
      empty_paths]
    simp [inc, emptyShape]
  rw [hu, paths, empty_paths]
  simp [inc, emptyShape]

private theorem up_down {n : ℕ} (μ : Shape n) :
    (∑ κ : Shape (n+1), inc μ κ * paths κ) =
      ∑ ν : Shape n, (∑ κ : Shape (n+1), inc μ κ * inc ν κ) * paths ν := by
  have he (κ : Shape (n+1)) : paths κ = ∑ ν : Shape n, inc ν κ * paths ν :=
    branch_down κ
  simp_rw [he, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

private theorem down_up {n : ℕ} (μ : Shape (n+1)) :
    (∑ ν : Shape (n+1), (∑ κ : Shape n, inc κ μ * inc κ ν) * paths ν) =
      ∑ κ : Shape n, inc κ μ * ∑ ν : Shape (n+1), inc κ ν * paths ν := by
  simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

/-- Summing tableau counts over all one-box extensions of μ. -/
theorem branch_up {n : ℕ} (μ : Shape n) :
    (∑ ν : Shape (n+1), inc μ ν * Fintype.card (Tableau ν)) =
      (n+1) * Fintype.card (Tableau μ) := by
  induction n with
  | zero => exact first_up μ
  | succ n ih =>
    rw [up_down]
    simp_rw [differential, add_mul, Finset.sum_add_distrib]
    rw [down_up]
    have diagonal :
        (∑ ν : Shape (n+1), (if μ = ν then 1 else 0) * paths ν) = paths μ := by
      simp [ite_mul]
    rw [diagonal]
    calc
      _ = (n+1) * (∑ κ : Shape n, inc κ μ * paths κ) + paths μ := by
        rw [Finset.mul_sum]
        congr 1
        apply Finset.sum_congr rfl
        intro κ _
        rw [ih]
        exact mul_left_comm _ _ _
      _ = _ := by rw [← branch_down]; ring

/-- Both tableau indices together give exactly as many labels as permutations. -/
theorem dimension (n : ℕ) :
    (∑ μ : Shape n, Fintype.card (Tableau μ) ^ 2) = n.factorial := by
  induction n with
  | zero =>
    rw [Fintype.sum_eq_single emptyShape (fun μ h => (h (empty_unique μ)).elim),
      empty_paths, one_pow, Nat.factorial_zero]
  | succ n ih =>
    calc
      _ = ∑ ν : Shape (n+1), ∑ μ : Shape n, paths μ * (inc μ ν * paths ν) := by
        apply Finset.sum_congr rfl
        intro ν _
        rw [sq]
        conv => lhs; lhs; rw [branch_down]
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro μ _
        rw [mul_assoc, mul_left_comm]
      _ = ∑ μ : Shape n, paths μ * ((n+1) * paths μ) := by
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro μ _
        rw [← Finset.mul_sum, branch_up]
      _ = (n+1) * (∑ μ : Shape n, Fintype.card (Tableau μ) ^ 2) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro μ _
        rw [sq, mul_left_comm]
      _ = _ := by rw [ih, Nat.factorial_succ]

end Fourier.Contents
