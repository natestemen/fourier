import Mathlib.LinearAlgebra.Lagrange
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.SemiringInverse
import Mathlib.Analysis.Complex.Basic
import Mathlib.Data.Fintype.Option
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Orthogonality of the strict one-particle Cauchy transform

For the star use the leading coefficient of the monic polynomial on the
column nodes. For two ordinary columns remove one root and interpolate at
the other. This handles both coincidence and separation of the two column
indices without differentiating a rational function. Only the squared
residues matter, so either real choice of phase is allowed at each node.
-/

noncomputable section
namespace Fourier.Cauchy
open Finset Lagrange
open scoped Matrix ComplexConjugate

variable {X Y : Type*} (x : X → ℝ) (y : Y → ℝ) (a : X → ℝ) (b : Y → ℝ)

def matrix : Matrix X (Option Y) ℂ :=
  Matrix.of fun i j => match j with
    | none => (a i : ℂ)
    | some k => ((a i * b k / (x i - y k) : ℝ) : ℂ)

variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]

omit [DecidableEq Y] in
private theorem bary (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1) (s : Finset Y) (k : Y) :
    (∑ i, ((∏ t ∈ s, (x i - y t)) / ∏ r ∈ univ.erase i, (x i - x r)) / (x i - y k)) =
      -(∏ t ∈ s, (y k - y t)) / ∏ i, (y k - x i) := by
  have hn : (∏ i, (y k - x i)) ≠ 0 :=
    prod_ne_zero_iff.mpr fun i _ => sub_ne_zero.mpr (hxy i k).symm
  have hdeg : (nodal s y).degree < ((univ : Finset X).card : WithBot ℕ) := by
    rw [degree_nodal, card_univ, hc]
    exact WithBot.coe_lt_coe.mpr (Nat.lt_succ_of_le (card_le_univ s))
  have h := eval_interpolate_not_at_node (s := univ) (v := x)
    (fun i => Polynomial.eval (x i) (nodal s y)) (x := y k) (fun i _ => (hxy i k).symm)
  rw [← eq_interpolate hx.injOn hdeg] at h
  simp only [eval_nodal, nodalWeight, prod_inv_distrib] at h
  rw [h, neg_div, mul_div_cancel_left₀ _ hn, ← sum_neg_distrib]
  apply sum_congr rfl
  intro i _
  rw [show y k - x i = -(x i - y k) by ring, inv_neg]
  simp only [div_eq_mul_inv]
  ring

omit [DecidableEq Y] in
private theorem mass (hx : Function.Injective x)
    (hc : Fintype.card X = Fintype.card Y + 1)
    (ha : ∀ i, a i ^ 2 = (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r)) :
    ∑ i, a i ^ 2 = 1 := by
  have hdeg : ((univ : Finset X).card : WithBot ℕ) = (nodal univ y).degree + 1 := by
    rw [degree_nodal, card_univ, card_univ, hc, Nat.cast_add, Nat.cast_one]
  have h := leadingCoeff_eq_sum hx.injOn hdeg
  rw [nodal_monic.leadingCoeff] at h
  simp only [ha, eval_nodal] at h ⊢
  exact h.symm

omit [DecidableEq Y] in
private theorem one_pole (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1)
    (ha : ∀ i, a i ^ 2 = (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r))
    (j : Y) :
    ∑ i, a i ^ 2 / (x i - y j) = 0 := by
  simp only [ha]
  rw [bary x y hx hxy hc univ j, prod_eq_zero (mem_univ j) (sub_self _), neg_zero, zero_div]

private theorem two_poles (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1)
    (ha : ∀ i, a i ^ 2 = (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r))
    (j k : Y) :
    (∑ i, a i ^ 2 / (x i - y j) / (x i - y k)) =
      -(∏ t ∈ univ.erase j, (y k - y t)) / ∏ i, (y k - x i) := by
  rw [← bary x y hx hxy hc (univ.erase j) k]
  apply sum_congr rfl
  intro i _
  rw [ha, div_right_comm _ _ (x i - y j), ← prod_erase_mul _ (fun t => x i - y t) (mem_univ j),
    mul_div_cancel_right₀ _ (sub_ne_zero.mpr (hxy i j))]

private theorem flip {ι : Type*} (s : Finset ι) (z : ι → ℝ) (v : ℝ) :
    (∏ i ∈ s, (v - z i)) = (-1 : ℝ) ^ s.card * ∏ i ∈ s, (z i - v) := by
  rw [← prod_const, ← prod_mul_distrib]
  exact prod_congr rfl fun _ _ => by ring

omit [DecidableEq X] in
/-- The two products change orientation by the same sign since their
numbers of factors differ by two. -/
private theorem column_residue (hc : Fintype.card X = Fintype.card Y + 1)
    (hb : ∀ j, b j ^ 2 = -(∏ i, (x i - y j)) / ∏ t ∈ univ.erase j, (y t - y j))
    (j : Y) :
    b j ^ 2 = -(∏ i, (y j - x i)) / ∏ t ∈ univ.erase j, (y j - y t) := by
  have hy : 0 < Fintype.card Y := Fintype.card_pos_iff.mpr ⟨j⟩
  have hs : (-1:ℝ) ^ Fintype.card X = (-1:ℝ) ^ (Fintype.card Y - 1) := by
    rw [show Fintype.card X = Fintype.card Y - 1 + 2 by omega, pow_add]
    norm_num
  rw [hb, flip univ x, flip (univ.erase j) y, card_erase_of_mem (mem_univ j),
    card_univ, card_univ, hs, ← mul_neg, mul_div_mul_left _ _ (by simp)]

private theorem ordinary (hx : Function.Injective x) (hy : Function.Injective y)
    (hxy : ∀ i j, x i ≠ y j) (hc : Fintype.card X = Fintype.card Y + 1)
    (ha : ∀ i, a i ^ 2 = (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r))
    (hb : ∀ j, b j ^ 2 = -(∏ i, (x i - y j)) / ∏ t ∈ univ.erase j, (y t - y j))
    (j k : Y) :
    (∑ i, (a i * b j / (x i - y j)) * (a i * b k / (x i - y k))) =
      if j = k then 1 else 0 := by
  calc
    _ = b j * b k * ∑ i, a i ^ 2 / (x i - y j) / (x i - y k) := by
      rw [Finset.mul_sum]
      apply sum_congr rfl
      intro i _
      simp only [div_eq_mul_inv]; ring
    _ = _ := by
      rw [two_poles x y a hx hxy hc ha j k]
      by_cases he : j = k
      · subst k
        have hx' : (∏ i, (y j - x i)) ≠ 0 :=
          prod_ne_zero_iff.mpr fun i _ => sub_ne_zero.mpr (hxy i j).symm
        have hy' : (∏ t ∈ univ.erase j, (y j - y t)) ≠ 0 :=
          prod_ne_zero_iff.mpr fun t ht => sub_ne_zero.mpr
            (fun err => (mem_erase.mp ht).1 (hy err.symm))
        rw [if_pos rfl, ← sq, column_residue x y b hc hb j]
        field_simp
      · rw [if_neg he, prod_eq_zero (mem_erase.mpr ⟨Ne.symm he, mem_univ k⟩) (sub_self _)]
        simp

/-- Both Gram matrices are identities. The star is `none`, and the
ordinary columns are indexed by `some j`. -/
theorem orthogonal (hx : Function.Injective x) (hy : Function.Injective y)
    (hxy : ∀ i j, x i ≠ y j) (hc : Fintype.card X = Fintype.card Y + 1)
    (ha : ∀ i, a i ^ 2 = (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r))
    (hb : ∀ j, b j ^ 2 = -(∏ i, (x i - y j)) / ∏ t ∈ univ.erase j, (y t - y j)) :
    (matrix x y a b)ᴴ * matrix x y a b = 1 ∧
      matrix x y a b * (matrix x y a b)ᴴ = 1 := by
  have hstar (j : Y) : (∑ i, a i * (a i * b j / (x i - y j))) = 0 := by
    calc
      _ = b j * ∑ i, a i ^ 2 / (x i - y j) := by
        rw [Finset.mul_sum]
        exact sum_congr rfl fun i _ => by ring
      _ = 0 := by rw [one_pole x y a hx hxy hc ha j, mul_zero]
  have hcol : (matrix x y a b)ᴴ * matrix x y a b = 1 := by
    ext j k
    rw [Matrix.mul_apply, Matrix.one_apply]
    cases j <;> cases k <;>
      simp only [Matrix.conjTranspose_apply, matrix, Matrix.of_apply, ← starRingEnd_apply,
        Complex.conj_ofReal, ← Complex.ofReal_mul, ← Complex.ofReal_sum, Option.some.injEq,
        reduceCtorEq, ↓reduceIte]
    · simp only [← sq, mass x y a hx hc ha, Complex.ofReal_one]
    · rw [hstar, Complex.ofReal_zero]
    · simp_rw [mul_comm _ (a _)]
      rw [hstar, Complex.ofReal_zero]
    · rw [ordinary x y a b hx hy hxy hc ha hb]
      split <;> simp
  refine ⟨hcol, (Matrix.mul_eq_one_comm_of_card_eq X (Option Y) ℂ ?_).mpr hcol⟩
  rw [Fintype.card_option, hc]

end Fourier.Cauchy
