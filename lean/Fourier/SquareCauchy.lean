import Fourier.Cauchy
import Fourier.Exterior

/-!
# The star-free square Cauchy transform

One row and one column come from each connected ribbon. The lower
endpoint lies strictly below the shifted upper endpoint, and distinct
intervals are separated. Interpolating the polynomial with one pole
removed proves both Gram identities, including the empty array.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.Cauchy.Square
open Finset Lagrange

variable {I : Type} [LinearOrder I] (x y : I → ℝ)

structure Strict : Prop where
  sorted : StrictMono y
  within : ∀ i, y i < x i
  between : ∀ {i j}, i < j → x i < y j

variable [Fintype I]

def rowSq (i : I) : ℝ := (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r)
def colSq (j : I) : ℝ := -(∏ i, (y j - x i)) / ∏ t ∈ univ.erase j, (y j - y t)

def transform : Matrix I I ℂ :=
  Matrix.of fun i j => ((Real.sqrt (rowSq x y i) * Real.sqrt (colSq x y j) / (x i - y j) : ℝ) : ℂ)

variable {x y} (u : Strict x y)

include u
omit [Fintype I] in
theorem Strict.upper : StrictMono x :=
  fun _ j hij => (u.between hij).trans (u.within j)

omit [Fintype I] in
theorem Strict.apart (i j : I) : x i ≠ y j := by
  rcases lt_or_ge i j with h | h
  · exact (u.between h).ne
  · exact ((u.sorted.monotone h).trans_lt (u.within i)).ne'

theorem Strict.row_pos (i : I) : 0 < rowSq x y i := by
  rw [rowSq,← mul_prod_erase _ _ (mem_univ i),mul_div_assoc,← prod_div_distrib]
  apply mul_pos (sub_pos.mpr (u.within i))
  refine prod_pos fun r hr => ?_
  rcases lt_or_gt_of_ne (mem_erase.mp hr).1 with h|h
  · exact div_pos (sub_pos.mpr ((u.within r).trans (u.upper h))) (sub_pos.mpr (u.upper h))
  · exact div_pos_of_neg_of_neg (sub_neg.mpr (u.between h)) (sub_neg.mpr (u.upper h))

theorem Strict.col_pos (j : I) : 0 < colSq x y j := by
  rw [colSq,← mul_prod_erase _ _ (mem_univ j),← neg_mul,neg_sub,mul_div_assoc,← prod_div_distrib]
  apply mul_pos (sub_pos.mpr (u.within j))
  refine prod_pos fun i hi => ?_
  rcases lt_or_gt_of_ne (mem_erase.mp hi).1 with h|h
  · exact div_pos (sub_pos.mpr (u.between h)) (sub_pos.mpr (u.sorted h))
  · exact div_pos_of_neg_of_neg (sub_neg.mpr ((u.sorted h).trans (u.within i)))
      (sub_neg.mpr (u.sorted h))

private theorem interpolate_pair (j k : I) :
    (∑ i, rowSq x y i / (x i - y j) / (x i - y k)) =
      -(∏ t ∈ univ.erase j, (y k - y t)) / ∏ i, (y k - x i) := by
  have hn : (∏ i, (y k - x i)) ≠ 0 :=
    prod_ne_zero_iff.mpr fun i _ => sub_ne_zero.mpr (u.apart i k).symm
  have deg : (nodal (univ.erase j) y).degree < ((univ : Finset I).card : WithBot ℕ) := by
    rw [degree_nodal]
    exact WithBot.coe_lt_coe.mpr (card_erase_lt_of_mem (mem_univ j))
  have line := eval_interpolate_not_at_node (s := univ) (v := x)
    (fun i => Polynomial.eval (x i) (nodal (univ.erase j) y)) (x := y k)
      (fun i _ => (u.apart i k).symm)
  rw [← eq_interpolate u.upper.injective.injOn deg] at line
  simp only [eval_nodal,nodalWeight,prod_inv_distrib] at line
  rw [line,neg_div,mul_div_cancel_left₀ _ hn,← sum_neg_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [rowSq,div_right_comm _ _ (x i - y j),← prod_erase_mul _ (fun t => x i - y t) (mem_univ j),
    mul_div_cancel_right₀ _ (sub_ne_zero.mpr (u.apart i j)),
    show y k - x i = -(x i - y k) by ring,inv_neg]
  simp only [div_eq_mul_inv]
  ring

theorem Strict.columns : (transform x y)ᴴ * transform x y = 1 := by
  ext j k
  rw [Matrix.mul_apply,Matrix.one_apply]
  simp only [Matrix.conjTranspose_apply,transform,Matrix.of_apply,← starRingEnd_apply,
    Complex.conj_ofReal,← Complex.ofReal_mul,← Complex.ofReal_sum]
  have eq : (∑ i, Real.sqrt (rowSq x y i) * Real.sqrt (colSq x y j) / (x i - y j) *
      (Real.sqrt (rowSq x y i) * Real.sqrt (colSq x y k) / (x i - y k))) =
      Real.sqrt (colSq x y j) * Real.sqrt (colSq x y k) *
        ∑ i, rowSq x y i / (x i - y j) / (x i - y k) := by
    rw [Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    conv_rhs => rw [← Real.sq_sqrt (u.row_pos i).le]
    ring
  rw [eq,interpolate_pair u]
  by_cases e : j = k
  · subst k
    have hx : (∏ i, (y j - x i)) ≠ 0 :=
      prod_ne_zero_iff.mpr fun i _ => sub_ne_zero.mpr (u.apart i j).symm
    have hy : (∏ t ∈ univ.erase j, (y j - y t)) ≠ 0 :=
      prod_ne_zero_iff.mpr fun t ht => sub_ne_zero.mpr
        (u.sorted.injective.ne (mem_erase.mp ht).1.symm)
    rw [if_pos rfl,← sq,Real.sq_sqrt (u.col_pos j).le,colSq]
    norm_cast
    field_simp
  · rw [if_neg e,prod_eq_zero (mem_erase.mpr ⟨Ne.symm e,mem_univ k⟩) (sub_self _)]
    simp

theorem Strict.rows : transform x y * (transform x y)ᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq I I ℂ rfl).mpr u.columns

theorem Strict.exterior (v : ℕ) :
    (Exterior.compound v (transform x y))ᴴ * Exterior.compound v (transform x y) = 1 ∧
    Exterior.compound v (transform x y) * (Exterior.compound v (transform x y))ᴴ = 1 :=
  ⟨Exterior.compound_columns v u.columns,Exterior.compound_rows v u.rows⟩

end Fourier.Cauchy.Square
