import Fourier.PieriGaps

/-!
# Comparing the padded residues with the equal-boundary table

The denominator of a row depends only on the upper shape, and that
of a column only on the lower shape. Comparing the numerators leaves
an endpoint product, even if other coordinates are blocked.
-/

noncomputable section
namespace Fourier.Young.PieriRatios
open Contents PieriDetour PieriGaps DiagramWindow
open Boundary.Nodes.Window SignedWindow.Data Triangular
open scoped Classical

variable {κ L ν μ : YoungDiagram} {a b : Cell} {n : ℕ}

theorem free_row (e : Adds ν μ b) (sub : L ≤ ν) (out : Horizontal L μ)
    (r : Fin (n+1)) (hr : r.val = b.1) : ¬ (paddedTable n L ν).forceOut r := by
  rintro ⟨i, hi⟩
  rw [row_coord e r hr] at hi
  cases i using Fin.cases with
  | zero => contradiction
  | succ i =>
    have eq : (L.rowLen i.val : ℝ) - i.val - 1 = content b := Option.some.inj hi
    exact row_gap e sub out i.val (sub_eq_zero.mpr eq.symm)

theorem free_col (e : Adds κ L a) (sub : L ≤ ν) (old : Horizontal κ ν)
    (i : Fin n) (hi : i.val = a.1) : ¬ (paddedTable n L ν).forceIn i.succ := by
  rintro ⟨j,hj⟩
  rw [col_coord e i hi] at hj
  exact col_gap e sub old j.val (sub_eq_zero.mpr (Option.some.inj hj).symm)

theorem distinct (e : Adds κ L a) (sub : L ≤ ν) (out : Horizontal L μ) (f : Adds ν μ b) :
    content b ≠ content a := by
  have h := sub_ne_zero.mp (row_gap f sub out a.1)
  rw [after e] at h
  convert h using 1
  simp [content]
  ring

private theorem row_formula (e : Adds ν μ b) (sub : L ≤ ν) (out : Horizontal L μ)
    (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).fullRowSq r =
      (∏ i : Fin n, (content b - ((L.rowLen i.val : ℝ) - i.val - 1))) /
        ∏ j, (paddedTable n ν ν).rowGap r j := by
  rw [fullRowSq, row_coord e r hr, Fin.prod_univ_succ]
  have star : reducedGap (content b) ((paddedTable n L ν).p 0) = 1 := by
    simp [paddedTable, reducedGap, gap]
  rw [star, one_mul]
  refine congrArg (fun t => t / ∏ j, (paddedTable n ν ν).rowGap r j) ?_
  refine Finset.prod_congr rfl fun i _ => ?_
  have hn := (sub_ne_zero.mp (row_gap e sub out i.val)).symm
  simp [paddedTable, reducedGap, gap, hn]

private theorem col_formula (e : Adds κ L a) (sub : L ≤ ν) (old : Horizontal κ ν)
    (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).fullColSq i.succ =
      -1 * (∏ j : Fin (n+1), ((ν.rowLen j.val : ℝ) - j.val - content a)) /
        ∏ j, (paddedTable n L L).colGap i.succ j := by
  rw [fullColSq, columnSign, col_coord e i hi, if_neg (by simp)]
  refine congrArg (fun t => -1 * t / ∏ j, (paddedTable n L L).colGap i.succ j) ?_
  refine Finset.prod_congr rfl fun j _ => ?_
  have hn := (sub_ne_zero.mp (col_gap e sub old j.val)).symm
  simp [paddedTable, reducedGap, gap, hn]

theorem row (e : Adds ν μ b) (sub : L ≤ ν) (out : Horizontal L μ)
    (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).fullRowSq r =
      (paddedTable n ν ν).fullRowSq r *
        ∏ i : Fin n, (content b - ((L.rowLen i.val : ℝ) - i.val - 1)) /
          (content b - ((ν.rowLen i.val : ℝ) - i.val - 1)) := by
  have hn : (∏ i : Fin n, (content b - ((ν.rowLen i.val : ℝ) - i.val - 1))) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun i _ => row_gap e le_rfl (single e) i.val
  rw [row_formula e sub out r hr, row_formula e le_rfl (single e) r hr,
    Finset.prod_div_distrib, div_mul_div_comm, mul_comm _ (∏ i : Fin n, (content b -
      ((L.rowLen i.val : ℝ) - i.val - 1))), mul_div_mul_right _ _ hn]

theorem col (e : Adds κ L a) (sub : L ≤ ν) (old : Horizontal κ ν)
    (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).fullColSq i.succ =
      (paddedTable n L L).fullColSq i.succ *
        ∏ j : Fin (n+1), ((ν.rowLen j.val : ℝ) - j.val - content a) /
          ((L.rowLen j.val : ℝ) - j.val - content a) := by
  have hn : (∏ j : Fin (n+1), ((L.rowLen j.val : ℝ) - j.val - content a)) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun j _ => col_gap e le_rfl (single e) j.val
  rw [col_formula e sub old i hi, col_formula e le_rfl (single e) i hi,
    Finset.prod_div_distrib, div_mul_div_comm, mul_right_comm (-1), mul_div_mul_right _ _ hn]

end Fourier.Young.PieriRatios
