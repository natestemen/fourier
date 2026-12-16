import Fourier.Dimension
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Plancherel amplitudes for one-box induction

Every shape admits a standard tableau, so all dimension denominators are
positive. The dimension branching rule normalizes the extension register.
Multiplying one edge amplitude by the previous Fourier normalization
gives exactly the next Fourier normalization.
-/

noncomputable section
namespace Fourier.Contents
open scoped Classical

variable {n : ℕ}

/-- A maximal cell can be deleted while preserving the lower-set property. -/
private theorem has_predecessor (ν : Shape (n+1)) :
    ∃ μ : Shape n, μ.val ≤ ν.val := by
  have pos : 0 < ν.val.cells.card := (Nat.succ_pos n).trans_eq ν.property.symm
  obtain ⟨c, hc, maximal⟩ := Finset.exists_maximal (Finset.card_pos.mp pos)
  have lower : IsLowerSet ((ν.val.cells.erase c) : Set Cell) := by
    intro b a hab hb
    obtain ⟨hne, hm⟩ := Finset.mem_erase.mp hb
    refine Finset.mem_erase.mpr ⟨?_, ν.val.isLowerSet hab hm⟩
    rintro rfl
    exact hne (le_antisymm (maximal hm hab) hab)
  refine ⟨⟨⟨ν.val.cells.erase c, lower⟩, ?_⟩, Finset.erase_subset _ _⟩
  change (ν.val.cells.erase c).card = n
  rw [Finset.card_erase_of_mem hc]
  exact congrArg Nat.pred ν.property

/-- Repeatedly delete a maximal cell, then restore the cells in reverse. -/
theorem tableau_nonempty (μ : Shape n) : Nonempty (Tableau μ) := by
  induction n with
  | zero =>
    have hc : Fintype.card (Fin 0) = Fintype.card ↥μ.val.cells := by
      rw [Fintype.card_fin, Fintype.card_coe]
      exact μ.property.symm
    exact ⟨⟨Fintype.equivOfCardEq hc, fun i => Fin.elim0 i⟩⟩
  | succ n ih =>
    obtain ⟨ν, h⟩ := has_predecessor μ
    obtain ⟨T⟩ := ih ν
    exact ⟨(T.extend h).choose⟩

theorem tableau_card_pos (μ : Shape n) : 0 < Fintype.card (Tableau μ) :=
  Fintype.card_pos_iff.mpr (tableau_nonempty μ)

/-- The formula is evaluated on the extension edges μ ≤ ν. The admissible
labels are selected by the sum or by a separate incidence predicate. -/
def weight (μ : Shape n) (ν : Shape (n+1)) : ℝ :=
  Real.sqrt ((Fintype.card (Tableau ν) : ℝ) / ((n+1) * Fintype.card (Tableau μ)))

theorem weight_pos (μ : Shape n) (ν : Shape (n+1)) : 0 < weight μ ν := by
  have hm := tableau_card_pos μ
  have hn := tableau_card_pos ν
  unfold weight
  positivity

theorem weight_sq (μ : Shape n) (ν : Shape (n+1)) :
    weight μ ν ^ 2 = (Fintype.card (Tableau ν) : ℝ) / ((n+1) * Fintype.card (Tableau μ)) :=
  Real.sq_sqrt (by positivity)

/-- The squared edge amplitudes sum to one on the legal extensions. -/
theorem sum_weight_sq (μ : Shape n) :
    (∑ ν : Shape (n+1) with μ.val ≤ ν.val, weight μ ν ^ 2) = 1 := by
  have hm := tableau_card_pos μ
  have denom : (n+1 : ℝ) * Fintype.card (Tableau μ) ≠ 0 := by positivity
  have counts : (∑ ν : Shape (n+1) with μ.val ≤ ν.val, Fintype.card (Tableau ν)) =
      (n+1) * Fintype.card (Tableau μ) := by
    rw [Finset.sum_filter]
    simpa [inc, ite_mul] using branch_up μ
  have cast : (∑ ν : Shape (n+1) with μ.val ≤ ν.val, (Fintype.card (Tableau ν) : ℝ)) =
      (n+1 : ℝ) * Fintype.card (Tableau μ) := by exact_mod_cast counts
  simp_rw [weight_sq, div_eq_mul_inv]
  rw [← Finset.sum_mul, cast, mul_inv_cancel₀ denom]

theorem sum_weight_sq_subtype (μ : Shape n) :
    (∑ ν : {ν : Shape (n+1) // μ.val ≤ ν.val}, weight μ ν.val ^ 2) = 1 := by
  have h := sum_weight_sq μ
  rw [Finset.sum_subtype _ (p := fun ν : Shape (n+1) => μ.val ≤ ν.val)
    (by intro ν; simp)] at h
  exact h

/-- Equivalent incidence form for a padded register of all next-level shapes. -/
theorem sum_inc_weight_sq (μ : Shape n) :
    (∑ ν : Shape (n+1), (inc μ ν : ℝ) * weight μ ν ^ 2) = 1 := by
  have h := sum_weight_sq μ
  rw [Finset.sum_filter] at h
  simpa [inc, ite_mul] using h

/-- The one-box scalar cancels the previous representation dimension. -/
theorem weight_mul_sqrt (μ : Shape n) (ν : Shape (n+1)) :
    weight μ ν * Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) =
      Real.sqrt ((Fintype.card (Tableau ν) : ℝ) / (n+1).factorial) := by
  have hm : (Fintype.card (Tableau μ) : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (tableau_card_pos μ).ne'
  unfold weight
  rw [← Real.sqrt_mul (by positivity), Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one]
  congr 1
  field_simp

end Fourier.Contents
