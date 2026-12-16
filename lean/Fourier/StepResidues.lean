import Fourier.StepChronology

/-!
# Compute the current entry on the full moving boundary

The local operator is rebuilt from all current content coordinates.
Splitting its residue products into selected letters and spectators
recovers the two shifted products of the signed-window proof.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Classical Matrix

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {k : ℕ} {d : Data α β} (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k))
  (i : Fin k)

private theorem split_ordered {ι : Type} [LinearOrder ι] [Fintype ι] (A : Basis ι k)
    (ρ : Perm (Fin k)) (f : ι → ℝ) :
    (∏ x, f x) = (∏ j, f (reorder A ρ j)) * ∏ x ∈ A.valᶜ, f x := by
  rw [← Finset.prod_mul_prod_compl A.val f, ← reorder_image A ρ, Finset.prod_image]
  exact (reorder_injective A ρ).injOn

omit [Fintype α] [Fintype β] in
private theorem no_cross (clear : StepClear Q τ P σ i)
    (ne : d.cols P (σ i) ≠ some (d.rows Q (τ i))) :
    ¬ (stepTable Q τ P σ i).forceOut (reorder Q.val τ i) ∧
    ¬ (stepTable Q τ P σ i).forceIn (reorder P.val σ i) := by
  constructor
  · rintro ⟨a,ha⟩
    simp only [stepTable, stepOutput_at, lt_self_iff_false, if_false] at ha
    by_cases he : a = reorder P.val σ i
    · rw [he, stepInput_at, if_neg (lt_irrefl _)] at ha
      exact ne ha
    exact clear.1 a he ha
  · rintro ⟨b,hb⟩
    simp only [stepTable, stepInput_at, lt_self_iff_false, if_false] at hb
    by_cases he : b = reorder Q.val τ i
    · rw [he, stepOutput_at, if_neg (lt_irrefl _)] at hb
      exact ne hb
    exact clear.2 b he hb

omit [Fintype α] [Fintype β] in
private theorem moving_row_gap (j : Fin k) :
    (stepTable Q τ P σ i).rowGap (reorder Q.val τ i) (reorder Q.val τ j) =
      stepRowDiff (d.rows Q ∘ τ) i j := by
  simp only [rowGap, stepTable, stepOutput_at, lt_self_iff_false, if_false,
    (reorder_injective Q.val τ).eq_iff, stepRowDiff, Function.comp_apply]
  split_ifs <;> simp

omit [Fintype α] [Fintype β] in
private theorem moving_col_gap (j : Fin k) :
    (stepTable Q τ P σ i).colGap (reorder P.val σ i) (reorder P.val σ j) =
      stepColDiff (d.cols P) σ i j := by
  simp only [colGap, stepTable, stepInput_at, lt_self_iff_false, if_false,
    (reorder_injective P.val σ).eq_iff, stepColDiff]
  cases hi : d.cols P (σ i) <;> cases hj : d.cols P (σ j) <;> split_ifs <;> simp

omit [Fintype α] [Fintype β] in
private theorem moving_row_num (free : ¬ (stepTable Q τ P σ i).forceOut (reorder Q.val τ i))
    (j : Fin k) :
    reducedGap ((stepTable Q τ P σ i).q (reorder Q.val τ i))
      ((stepTable Q τ P σ i).p (reorder P.val σ j)) =
        stepGap (d.rows Q ∘ τ) (d.cols P) σ i j := by
  rw [reducedGap, if_neg (fun h => free ⟨_,h⟩)]
  simp only [stepTable, stepOutput_at, stepInput_at, lt_self_iff_false, if_false,
    stepGap, Function.comp_apply]
  cases hj : d.cols P (σ j) <;> split_ifs <;> simp [raised,gap]
  ring

omit [Fintype α] [Fintype β] in
private theorem moving_col_num (free : ¬ (stepTable Q τ P σ i).forceIn (reorder P.val σ i))
    (j : Fin k) :
    reducedGap ((stepTable Q τ P σ i).q (reorder Q.val τ j))
      ((stepTable Q τ P σ i).p (reorder P.val σ i)) =
        stepGap (d.rows Q ∘ τ) (d.cols P) σ j i := by
  rw [reducedGap, if_neg (fun h => free ⟨_,h⟩)]
  simp only [stepTable, stepOutput_at, stepInput_at, lt_self_iff_false, if_false,
    stepGap, Function.comp_apply]
  cases hj : d.cols P (σ i) <;> split_ifs <;> simp [raised,gap]
  ring

private theorem moving_row (free : ¬ (stepTable Q τ P σ i).forceOut (reorder Q.val τ i)) :
    (stepTable Q τ P σ i).fullRowSq (reorder Q.val τ i) =
      shiftedRowSq (d.rows Q ∘ τ) (d.cols P) σ (d.rowSpectator Q P ∘ τ) i := by
  let D := stepTable Q τ P σ i
  let b := reorder Q.val τ i
  have hn : (∏ a ∈ P.val.valᶜ, reducedGap (D.q b) (D.p a)) =
      ∏ a ∈ P.val.valᶜ, reducedGap (d.q b) (d.p a) := by
    refine Finset.prod_congr rfl fun a ha => ?_
    simp only [D, b, stepTable, stepOutput_at, lt_self_iff_false, if_false,
      stepInput_off P σ i a (Finset.mem_compl.mp ha)]
    rfl
  have hd : (∏ x ∈ Q.val.valᶜ, D.rowGap b x) = ∏ x ∈ Q.val.valᶜ, d.rowGap b x := by
    refine Finset.prod_congr rfl fun x hx => ?_
    simp only [D, b, rowGap, stepTable, stepOutput_at, lt_self_iff_false, if_false,
      stepOutput_off Q τ i x (Finset.mem_compl.mp hx)]
    rfl
  rw [fullRowSq, split_ordered P.val σ, split_ordered Q.val τ, hn, hd]
  simp only [moving_row_num Q τ P σ i free, moving_row_gap]
  simp only [shiftedRowSq, Function.comp_apply,
    rowSpectator, b, reorder, div_eq_mul_inv, mul_inv]
  ring

private theorem moving_col (free : ¬ (stepTable Q τ P σ i).forceIn (reorder P.val σ i)) :
    (stepTable Q τ P σ i).fullColSq (reorder P.val σ i) =
      shiftedColSq (d.rows Q ∘ τ) (d.cols P) σ (d.colSpectator Q P) i := by
  let D := stepTable Q τ P σ i
  let a := reorder P.val σ i
  have hn : (∏ b ∈ Q.val.valᶜ, reducedGap (D.q b) (D.p a)) =
      ∏ b ∈ Q.val.valᶜ, reducedGap (d.q b) (d.p a) := by
    refine Finset.prod_congr rfl fun b hb => ?_
    simp only [D, a, stepTable, stepInput_at, lt_self_iff_false, if_false,
      stepOutput_off Q τ i b (Finset.mem_compl.mp hb)]
    rfl
  have hd : (∏ x ∈ P.val.valᶜ, D.colGap a x) = ∏ x ∈ P.val.valᶜ, d.colGap a x := by
    refine Finset.prod_congr rfl fun x hx => ?_
    simp only [D, a, colGap, stepTable, stepInput_at, lt_self_iff_false, if_false,
      stepInput_off P σ i x (Finset.mem_compl.mp hx)]
    rfl
  have hs : D.columnSign a = d.columnSign a := by
    simp only [D, a, columnSign, stepTable, stepInput_at, lt_self_iff_false, if_false]
    rfl
  rw [fullColSq, split_ordered Q.val τ, split_ordered P.val σ, hn, hd, hs]
  simp only [moving_col_num Q τ P σ i free, moving_col_gap]
  simp only [shiftedColSq,
    colSpectator, a, reorder, Function.comp_apply, div_eq_mul_inv, mul_inv]
  ring

/-- Entry of the actual full one-particle crossing. The star and the
simultaneous forced pair use the same formulas as all other letters. -/
theorem step_entry (clear : StepClear Q τ P σ i) :
    (stepTable Q τ P σ i).normalized.particle (reorder Q.val τ i) (reorder P.val σ i) =
      (residueStep (d.rows Q ∘ τ) (d.cols P) σ (d.rowSpectator Q P ∘ τ)
        (d.colSpectator Q P) i : ℂ) := by
  let D := stepTable Q τ P σ i
  let b := reorder Q.val τ i
  let a := reorder P.val σ i
  have hq : D.q b = d.rows Q (τ i) := by simp [D,b,stepTable,stepOutput_at]
  have hp : D.p a = d.cols P (σ i) := by simp [D,a,stepTable,stepInput_at]
  change D.normalized.particle b a = _
  rw [particle, Matrix.of_apply, residueStep]
  simp only [normalized, hq, hp, Function.comp_apply]
  by_cases e : d.cols P (σ i) = some (d.rows Q (τ i))
  · simp [e]
  have h := no_cross Q τ P σ i clear e
  have hf : ¬(D.normalized.forceOut b ∨ D.normalized.forceIn a) := not_or.mpr h
  unfold normalized at hf
  have hr : D.fullRowSq b = _ := moving_row Q τ P σ i h.1
  have hc : D.fullColSq a = _ := moving_col Q τ P σ i h.2
  rw [if_neg e, if_neg hf, if_neg e, hr, hc, mul_assoc]

end Fourier.SignedWindow.Data
