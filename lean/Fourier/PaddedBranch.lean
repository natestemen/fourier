import Fourier.DiagramStep
import Fourier.PieriDetour
import Fourier.CellCoordinates

/-!
# Branching residues with arbitrary zero padding

The full equal-shape table has a matching wire for each flat step
of the padded row lengths. Deleting just those steps leaves the
ordinary removable and addable corners. The residues on the surviving
coordinates are therefore the squared Young branching amplitudes and
their reciprocal squares, independently of the padding length.
-/

noncomputable section
open scoped Classical
namespace Fourier.Boundary.Nodes.Window

open Young Young.Grid Young.PieriDetour Contents Contents.Corners
open SignedWindow SignedWindow.Data Triangular Cauchy

variable {n m : ℕ} {A B κ : YoungDiagram} {p : Cell}


section Nonempty

variable (μ : Shape (m+1)) (pad : μ.val.rowLen n = 0)

private theorem drop_bounded (i : Drop μ.val) (hz : μ.val.rowLen n = 0) : i.val < n := by
  by_contra! ge
  have := μ.val.rowLen_anti _ _ ge
  have := i.property
  omega

/-- The shared wire for a removable corner and the next addable row. -/
private def wire : Option (Drop μ.val) → Fin (n+1)
  | none => 0
  | some i => (⟨i.val, drop_bounded μ i pad⟩ : Fin n).succ

private def corners : Data (Option (Drop μ.val)) (Option (Drop μ.val)) where
  q i := upX μ (riseEquiv μ i)
  p i := i.map fun j => downY μ (dropEquiv μ j)
  row _ := 1
  col _ := 1

private theorem corner_deletion :
    Deletion (paddedTable n μ.val μ.val) (corners μ) (wire μ pad) where
  inj := by
    rintro (_|i) (_|j) he <;> simp [wire] at he ⊢
    exact Subtype.ext he
  rows := (strict_rows μ.val (n+1)).injective
  cols := padded_cols _ _
  q i := by
    have e : Adds μ.val (riseEquiv μ i).val.val (newCell μ i) :=
      ⟨newCell_out μ i, rise_cells μ i⟩
    change (μ.val.rowLen (wire μ pad i).val : ℝ) - (wire μ pad i).val = edge _
    have hi : (wire μ pad i).val = newRow μ i := by cases i <;> rfl
    rw [edge_content (A := μ) (B := (riseEquiv μ i).val) e, hi]
    simp [PieriDetour.content, newCell]
  p := by
    rintro (_|i)
    · rfl
    have e : Adds (dropEquiv μ i).val.val μ.val (endCell μ i) := by
      constructor
      · rw [drop_cells]; exact Finset.notMem_erase _ _
      · rw [drop_cells, Finset.insert_erase (end_mem μ i)]
    change some ((μ.val.rowLen i.val : ℝ) - i.val - 1) = some (edge _)
    rw [edge_content (A := (dropEquiv μ i).val) (B := μ) e]
    have hp : 1 ≤ μ.val.rowLen i.val := by have := i.property; omega
    simp [PieriDetour.content, endCell, Nat.cast_sub hp]
    ring
  dropped := by
    intro r hr
    cases r using Fin.cases with
    | zero => exact (hr ⟨none,rfl⟩).elim
    | succ i =>
      have eq : μ.val.rowLen (i.val+1) = μ.val.rowLen i.val := by
        apply le_antisymm (μ.val.rowLen_anti _ _ (Nat.le_succ _))
        exact le_of_not_gt fun h => hr ⟨some ⟨i.val,h⟩,rfl⟩
      simp [paddedTable, eq]
      ring


private theorem diagonal_omit {ι : Type} [Fintype ι] [DecidableEq ι] (i : ι) (f : ι → ℝ) :
    (∏ j, if i = j then 1 else f j) = ∏ j ∈ Finset.univ.erase i, f j := by
  rw [← Finset.filter_ne, Finset.prod_filter]
  simp only [ne_eq, ite_not]

/-- Transport the two residue products through the corner equivalences.
The zero-padding bound can be smaller or larger than the diagram size. -/
private theorem corner_squares :
    (∀ u : Up μ, (paddedTable n μ.val μ.val).fullRowSq
      (wire μ pad ((riseEquiv μ).symm u)) = weight μ u.val ^ 2) ∧
    (∀ d : Down μ, (paddedTable n μ.val μ.val).fullColSq
      (wire μ pad (some ((dropEquiv μ).symm d))) = (weight d.val μ)⁻¹ ^ 2) := by
  letI : Fintype (Drop μ.val) := Fintype.ofEquiv (Down μ) (dropEquiv μ).symm
  letI : LinearOrder (Option (Drop μ.val)) :=
    LinearOrder.lift' (wire μ pad) (corner_deletion μ pad).inj
  let r : Up μ ≃ Option (Drop μ.val) := (riseEquiv μ).symm
  let c : Option (Down μ) ≃ Option (Drop μ.val) := Equiv.optionCongr (dropEquiv μ).symm
  have hx (u : Up μ) : (corners μ).q (r u) = upX μ u := by
    simp [corners, r]
  have hy (j : Option (Down μ)) : (corners μ).p (c j) = j.map (downY μ) := by
    cases j with
    | none => rfl
    | some d =>
      change some (downY μ (dropEquiv μ ((dropEquiv μ).symm d))) = some (downY μ d)
      rw [Equiv.apply_symm_apply]
  have hne (u : Up μ) (j : Down μ) : downY μ j ≠ upX μ u := (xy_ne μ u j).symm
  obtain ⟨row, col⟩ := cell_residues μ (upX_injective μ) (xy_ne μ)
  constructor
  · intro u
    rw [(corner_deletion μ pad).row_sq, row u]
    change (corners μ).fullRowSq (r u) = rowResidue (upX μ) (downY μ) u
    rw [fullRowSq, ← Equiv.prod_comp c (fun a => reducedGap ((corners μ).q (r u))
      ((corners μ).p a)), ← Equiv.prod_comp r ((corners μ).rowGap (r u)), Fintype.prod_option]
    simp only [rowResidue, rowGap, hx, hy, Option.map_none, Option.map_some,
      reducedGap, Option.some.injEq, if_neg (hne _ _), reduceCtorEq, if_false, gap,
      one_mul, r.injective.eq_iff, diagonal_omit]
  · intro d
    rw [(corner_deletion μ pad).col_sq, col d]
    change (corners μ).fullColSq (c (some d)) = colResidue (upX μ) (downY μ) d
    rw [fullColSq, ← Equiv.prod_comp r (fun b => reducedGap ((corners μ).q b)
      ((corners μ).p (c (some d)))), ← Equiv.prod_comp c ((corners μ).colGap (c (some d))),
      Fintype.prod_option]
    simp only [colResidue, columnSign, colGap, hx, hy, Option.map_none, Option.map_some,
      reducedGap, Option.some.injEq, if_neg (hne _ _), reduceCtorEq, if_false,
      gap, one_mul, neg_one_mul, c.injective.eq_iff, diagonal_omit]

end Nonempty


private theorem dimension_small (A : YoungDiagram) (h : A.card ≤ 1) : dimension A = 1 := by
  let μ : Shape A.card := ⟨A,rfl⟩
  obtain ⟨T⟩ := tableau_nonempty μ
  refine Fintype.card_eq_one_iff.mpr ⟨T, fun U => Tableau.ext fun i => ?_⟩
  have he : T.val.symm (U.val i) = i := Fin.ext (by omega)
  exact congrArg Subtype.val ((T.val.symm_apply_eq.mp he))

private theorem empty_row (h : A.card = 0) (e : Adds A B p)
    (r : Fin (n+1)) (hr : (paddedTable n A A).q r = PieriDetour.content p) :
    (paddedTable n A A).fullRowSq r = alpha A B ^ 2 := by
  have hempty : A.cells = ∅ := Finset.card_eq_zero.mp h
  have hz (i : ℕ) : A.rowLen i = 0 := by
    by_contra! hn
    have hm : (i,0) ∈ A.cells := YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hn)
    simp [hempty] at hm
  have hp : (0,0) = p := by
    have hm : (0,0) ∈ B.cells := B.up_left_mem (Nat.zero_le _) (Nat.zero_le _) e.mem
    simpa [e.cells, hempty] using hm
  have hq : (paddedTable n A A).q r = (paddedTable n A A).q 0 := by
    rw [hr, ← hp]
    simp [PieriDetour.content, paddedTable, hz]
  have er : r = 0 := (strict_rows A (n+1)).injective hq
  subst r
  have he (i : Fin (n+1)) :
      reducedGap ((paddedTable n A A).q 0) ((paddedTable n A A).p i) =
        (paddedTable n A A).rowGap 0 i := by
    cases i using Fin.cases with
    | zero => simp [paddedTable, reducedGap, rowGap, gap]
    | succ i =>
      have := Nat.cast_nonneg (α := ℝ) i.val
      simp [paddedTable, reducedGap, rowGap, hz, gap, Ne.symm i.succ_ne_zero]
      split_ifs <;> linarith
  have hn : (∏ i, (paddedTable n A A).rowGap 0 i) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr (fun i _ =>
      (paddedTable n A A).rowGap_ne (strict_rows A (n+1)).injective 0 i)
  rw [fullRowSq, Finset.prod_congr rfl (fun i _ => he i), div_self hn, alpha,
    dimension_small A (by omega), dimension_small B (by rw [e.card,h]), h]
  norm_num


/-- A legal added cell fixes the free row by its content. Its squared
residue equals the transition probability, also for the empty shape. -/
theorem padded_row_sq (pad : A.rowLen n = 0) (e : Adds A B p)
    (r : Fin (n+1)) (hr : (paddedTable n A A).q r = PieriDetour.content p) :
    (paddedTable n A A).fullRowSq r = alpha A B ^ 2 := by
  cases h : A.card with
  | zero => exact empty_row h e r hr
  | succ m =>
    let μ : Shape (m+1) := ⟨A,h⟩
    let ν : Shape (m+2) := ⟨B,by rw [e.card,h]⟩
    let u : Up μ := ⟨ν,e.le⟩
    let a := (riseEquiv μ).symm u
    have ex : (paddedTable n A A).q (wire μ pad a) = PieriDetour.content p := by
      have eh := (corner_deletion μ pad).q a
      rw [show (corners μ).q a = upX μ u by simp [corners, a]] at eh
      exact eh.trans (edge_content (A := μ) (B := ν) e)
    have ri : r = wire μ pad a := (strict_rows A (n+1)).injective (hr.trans ex.symm)
    rw [ri]
    exact ((corner_squares μ pad).1 u).trans (congrArg (· ^ 2) (alpha_weight μ ν).symm)

/-- The finite column is the inverse branching weight, squared. -/
theorem padded_col_sq (pad : A.rowLen n = 0) (e : Adds κ A p)
    (a : Fin (n+1)) (ha : (paddedTable n A A).p a = some (PieriDetour.content p)) :
    (paddedTable n A A).fullColSq a = (alpha κ A)⁻¹ ^ 2 := by
  let μ : Shape (κ.card+1) := ⟨A,e.card⟩
  let ν : Shape κ.card := ⟨κ,rfl⟩
  let d : Down μ := ⟨ν,e.le⟩
  let i := (dropEquiv μ).symm d
  have ex : (paddedTable n A A).p (wire μ pad (some i)) = some (PieriDetour.content p) := by
    have eh := (corner_deletion μ pad).p (some i)
    rw [show (corners μ).p (some i) = some (downY μ d) by simp [corners, i]] at eh
    exact eh.trans (congrArg some (edge_content (A := ν) (B := μ) e))
  have ai : a = wire μ pad (some i) := padded_cols A A (ha.trans ex.symm)
  rw [ai]
  exact ((corner_squares μ pad).2 d).trans (congrArg (fun x : ℝ => x⁻¹ ^ 2)
    (alpha_weight ν μ).symm)

end Fourier.Boundary.Nodes.Window
