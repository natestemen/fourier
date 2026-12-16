import Fourier.WindowProduct

/-!
# Residues of the shifted lists

On an active step, the previous outputs have moved up by one and the future
finite inputs down by one. The products here are the selected factors of
the row residue and reciprocal column derivative. Unselected nodes and
the column sign convention are constant throughout the window and enter
as spectator factors. For a simultaneous match the step is a +1 detour.

This calculation is pointwise at the boundary and never divides by a
coincident gap. It does not require intermediate arrays to have fixed size.
-/

noncomputable section
namespace Fourier.Triangular
open Equiv
open scoped Classical

variable {h : ℕ} (q : Fin h → ℝ) (p : Fin h → Option ℝ) (σ : Perm (Fin h))

/-- The unshifted numerator with a matched pair omitted. -/
def reducedGap (x : ℝ) (y : Option ℝ) : ℝ := if y = some x then 1 else gap x y

/-- For a current row and a future input this is the gap after lowering
the input. Equivalently for a current column and a prior row it is the
gap after raising the row. -/
def stepGap (a b : Fin h) : ℝ :=
  if a < b then raised (q a) (p (σ b)) else gap (q a) (p (σ b))

def rowDiff (i a : Fin h) : ℝ := if i = a then 1 else q i - q a

def stepRowDiff (i a : Fin h) : ℝ :=
  if i = a then 1 else q i - (q a + if a < i then 1 else 0)

def colDiff (j k : Fin h) : ℝ :=
  if j = k then 1 else
  match p j, p k with
  | some x, some y => y - x
  | _, _ => 1

def stepColDiff (i b : Fin h) : ℝ :=
  if i = b then 1 else
  match p (σ i), p (σ b) with
  | some x, some y => (y - if i < b then 1 else 0) - x
  | _, _ => 1

private theorem step_gap_eq (ok : Admissible q p σ) (a b : Fin h)
    (active : a = b → p (σ b) ≠ some (q a)) :
    stepGap q p σ a b = reducedGap (q a) (p (σ b)) * safeMixed q p σ a b := by
  by_cases hm : p (σ b) = some (q a)
  · have hlt : a < b := lt_of_le_of_ne
      (le_of_not_gt (fun hb => ok.1 a b hb hm)) (fun e => active e hm)
    simp [stepGap, hlt, reducedGap, safeMixed, raised, hm]
  simp only [stepGap, reducedGap, safeMixed, mixed, if_neg hm]
  by_cases hab : a < b
  · rw [if_pos hab, if_pos hab, ← bare_mul_raised hm, ← mul_assoc, mul_comm (gap _ _),
      bare_mul_gap hm, one_mul]
  · simp [hab]

private theorem step_row_diff_eq (iq : Function.Injective q) (i a : Fin h) :
    stepRowDiff q i a = rowDiff q i a * factor q a i := by
  by_cases hai : a < i
  · have hn := sub_ne_zero.mpr (iq.ne hai.ne.symm)
    simp only [stepRowDiff, rowDiff, factor, if_neg hai.ne.symm, if_pos hai, mul_sub,
      mul_one, mul_inv_cancel₀ hn, sub_add_eq_sub_sub]
  · simp [stepRowDiff, rowDiff, factor, hai]

private theorem step_col_diff_eq (ip : Function.Injective p) (i b : Fin h) :
    stepColDiff p σ i b = colDiff p (σ i) (σ b) * oldFactor p σ i b := by
  by_cases hib : i < b
  · simp only [stepColDiff, colDiff, oldFactor, if_neg hib.ne,
      if_neg (σ.injective.ne hib.ne), if_pos hib]
    cases hi : p (σ i) with
    | none => simp
    | some x =>
      cases hb : p (σ b) with
      | none => simp
      | some y =>
        have hn : y - x ≠ 0 := sub_ne_zero.mpr (fun e =>
          hib.ne (σ.injective (ip (by rw [hi, hb, e]))))
        simp only [mul_sub, mul_one, mul_inv_cancel₀ hn]
        ring
  · by_cases he : i = b
    · simp [stepColDiff, colDiff, oldFactor, he]
    simp [stepColDiff, colDiff, oldFactor, hib, he]

/-- Spectator factors include all contributions from unselected labels.
They are the same before and after the shifts. -/
def unshiftedRowSq (r : Fin h → ℝ) (i : Fin h) : ℝ :=
  r i * (∏ j, reducedGap (q i) (p j)) / ∏ a, rowDiff q i a

def unshiftedColSq (c : Fin h → ℝ) (j : Fin h) : ℝ :=
  c j * (∏ a, reducedGap (q a) (p j)) / ∏ k, colDiff p j k

def shiftedRowSq (r : Fin h → ℝ) (i : Fin h) : ℝ :=
  r i * (∏ b, stepGap q p σ i b) / ∏ a, stepRowDiff q i a

def shiftedColSq (c : Fin h → ℝ) (i : Fin h) : ℝ :=
  c (σ i) * (∏ a, stepGap q p σ a i) / ∏ b, stepColDiff p σ i b

/-- The two residue ratios for one active step. -/
theorem shifted_row (iq : Function.Injective q) (ok : Admissible q p σ)
    (s : Spacing q p) (l : Legal q) (r : Fin h → ℝ) (i : Fin h)
    (active : p (σ i) ≠ some (q i)) :
    shiftedRowSq q p σ r i = unshiftedRowSq q p r i * localRow q p σ i ^ 2 := by
  have aux (b : Fin h) := step_gap_eq q p σ ok i b (by rintro rfl; exact active)
  simp only [shiftedRowSq, unshiftedRowSq, aux, step_row_diff_eq q iq, Finset.prod_mul_distrib,
    Equiv.prod_comp σ (fun j => reducedGap (q i) (p j)), localRow, mul_pow, ← Finset.prod_pow,
    inv_pow, Real.sq_sqrt (safeMixed_pos q p σ s ok _ _).le,
    Real.sq_sqrt (factor_pos q l _ _).le, Finset.prod_inv_distrib, div_eq_mul_inv, mul_inv]
  ring

theorem shifted_col (ip : Function.Injective p) (ok : Admissible q p σ)
    (s : Spacing q p) (l : OldLegal p σ) (c : Fin h → ℝ) (i : Fin h)
    (active : p (σ i) ≠ some (q i)) :
    shiftedColSq q p σ c i = unshiftedColSq q p c (σ i) * localCol q p σ i ^ 2 := by
  have aux (a : Fin h) := step_gap_eq q p σ ok a i (by rintro rfl; exact active)
  simp only [shiftedColSq, unshiftedColSq, aux, step_col_diff_eq p σ ip, Finset.prod_mul_distrib,
    Equiv.prod_comp σ (colDiff p (σ i)), localCol, mul_pow, ← Finset.prod_pow,
    inv_pow, Real.sq_sqrt (safeMixed_pos q p σ s ok _ _).le,
    Real.sq_sqrt (oldFactor_pos q p σ ip s l _ _).le, Finset.prod_inv_distrib, div_eq_mul_inv, mul_inv]
  ring

variable (α β r c : Fin h → ℝ) (t : ℝ → ℝ)

/-- The two unshifted residue formulas on the selected labels, with a
single omitted matching gap on a forced pair. -/
structure ResidueData : Prop where
  scale : ∀ x, t x ≠ 0
  row : ∀ i, splitRow q p α t i = Real.sqrt (unshiftedRowSq q p r i)
  col : ∀ j, splitCol q p β t j = Real.sqrt (unshiftedColSq q p c j)
  rowNonneg : ∀ i, 0 ≤ unshiftedRowSq q p r i
  colNonneg : ∀ j, 0 ≤ unshiftedColSq q p c j

/-- The local Cauchy entry computed directly on the shifted lists. -/
def residueStep (i : Fin h) : ℝ :=
  if p (σ i) = some (q i) then 1 else
  Real.sqrt (shiftedRowSq q p σ r i) * Real.sqrt (shiftedColSq q p σ c i) *
    bare (q i) (p (σ i))

theorem residueStep_eq (iq : Function.Injective q) (ip : Function.Injective p)
    (ok : Admissible q p σ) (s : Spacing q p) (l : Legal q) (lo : OldLegal p σ)
    (d : ResidueData q p α β r c t) (i : Fin h) :
    residueStep q p σ r c i = localEntry q p α β σ t i := by
  unfold residueStep
  split
  · rename_i hm
    exact (local_detour q p α β σ iq ip t d.scale i hm l (oldFactor_pos q p σ ip s lo)).symm
  · rename_i hn
    have hr : 0 ≤ localRow q p σ i :=
      mul_nonneg (Finset.prod_nonneg fun _ _ => inv_nonneg.mpr (Real.sqrt_nonneg _))
        (Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _)
    have hc : 0 ≤ localCol q p σ i :=
      mul_nonneg (Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _)
        (Finset.prod_nonneg fun _ _ => inv_nonneg.mpr (Real.sqrt_nonneg _))
    rw [shifted_row q p σ iq ok s l r i hn, shifted_col q p σ ip ok s lo c i hn,
      Real.sqrt_mul (d.rowNonneg i), Real.sqrt_mul (d.colNonneg (σ i)),
      Real.sqrt_sq hr, Real.sqrt_sq hc, ← d.row i, ← d.col (σ i),
      localEntry, baseEntry, safeBare, if_neg hn]
    ring

/-- Direct shifted-residue path sum, including active entries and +1
detours. The spectator and residue hypotheses concern only the unshifted
lists, and the order test is applied before evaluating a stream path. -/
theorem residue_sum (iq : Function.Injective q) (ip : Function.Injective p)
    (s : Spacing q p) (l : Legal q) (hf : LowerForced q p)
    (d : ResidueData q p α β r c t) :
    (∑ σ with Admissible q p σ,
      source p σ * ∏ i, residueStep q p σ r c i) =
      root q / Real.sqrt (h.factorial : ℝ) * (wired q p α β).det := by
  rw [← local_sum q p α β iq ip l s hf t d.scale]
  refine Finset.sum_congr rfl fun σ hσ => ?_
  have ok := (Finset.mem_filter.mp hσ).2
  simp only [residueStep_eq q p σ α β r c t iq ip ok s l (ok.oldLegal q p σ hf) d]

/-- The unshifted formulas are data on the reference minor. One does
not have to re-establish them separately for every presented order. -/
theorem ResidueData.permute (d : ResidueData q p α β r c t) (τ : Perm (Fin h)) :
    ResidueData (q ∘ τ) p (α ∘ τ) β (r ∘ τ) c t := by
  have rowSq (i : Fin h) :
      unshiftedRowSq (q ∘ τ) p (r ∘ τ) i = unshiftedRowSq q p r (τ i) := by
    have aux (a : Fin h) : rowDiff (q ∘ τ) i a = rowDiff q (τ i) (τ a) := by
      simp [rowDiff]
    simp only [unshiftedRowSq, aux, Equiv.prod_comp τ (rowDiff q (τ i)), Function.comp_apply]
  have colSq (j : Fin h) : unshiftedColSq (q ∘ τ) p c j = unshiftedColSq q p c j := by
    simp only [unshiftedColSq, Function.comp_apply, Equiv.prod_comp τ
      (fun a => reducedGap (q a) (p j))]
  have fc (j : Fin h) : forcedCol (q ∘ τ) p j ↔ forcedCol q p j := by
    constructor
    · rintro ⟨i, hi⟩
      exact ⟨τ i, hi⟩
    · rintro ⟨i, hi⟩
      exact ⟨τ.symm i, by simpa using hi⟩
  refine ⟨d.scale, ?_, ?_, ?_, ?_⟩
  · intro i
    rw [rowSq]
    exact d.row (τ i)
  · intro j
    rw [colSq]
    simpa only [splitCol, fc] using d.col j
  · intro i
    rw [rowSq]
    exact d.rowNonneg _
  · intro j
    rw [colSq]
    exact d.colNonneg _

end Fourier.Triangular
