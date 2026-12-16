import Fourier.Cauchy
import Fourier.GridBlock

/-!
# Recover Cauchy residues from the Young cell

The vector of row residues divided by the star column maps under the
transpose to the star basis vector, by interpolation. Orthogonal rows
then identify this vector with the star column itself. Evaluating the
same interpolation formula with one root removed recovers each ordinary
column factor from its norm. No hook-length formula is assumed.
-/

noncomputable section
namespace Fourier.Cauchy
open Finset Lagrange
open scoped Matrix

variable {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (x : X → ℝ) (y : Y → ℝ)

def rowResidue (i : X) : ℝ := (∏ j, (x i - y j)) / ∏ r ∈ univ.erase i, (x i - x r)
def colResidue (j : Y) : ℝ := -(∏ i, (x i - y j)) / ∏ t ∈ univ.erase j, (y t - y j)

omit [DecidableEq Y] in
private theorem residue_mass (hx : Function.Injective x)
    (hc : Fintype.card X = Fintype.card Y + 1) : ∑ i, rowResidue x y i = 1 := by
  have hd : ((univ : Finset X).card : WithBot ℕ) = (nodal univ y).degree + 1 := by
    rw [degree_nodal, card_univ, card_univ, hc, Nat.cast_add, Nat.cast_one]
  have h := leadingCoeff_eq_sum hx.injOn hd
  rw [nodal_monic.leadingCoeff] at h
  simpa only [rowResidue, eval_nodal] using h.symm

omit [DecidableEq Y] in
private theorem pole_evaluation (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1) (s : Finset Y) (j : Y) :
    (∑ i, ((∏ a ∈ s, (x i - y a)) / ∏ k ∈ univ.erase i, (x i - x k)) / (x i - y j)) =
      -(∏ a ∈ s, (y j - y a)) / ∏ i, (y j - x i) := by
  have hn : (∏ i, (y j - x i)) ≠ 0 :=
    prod_ne_zero_iff.mpr fun i _ => sub_ne_zero.mpr (hxy i j).symm
  have hd : (nodal s y).degree < ((univ : Finset X).card : WithBot ℕ) := by
    rw [degree_nodal, card_univ, hc]
    exact WithBot.coe_lt_coe.mpr (Nat.lt_succ_of_le (card_le_univ s))
  have e := eval_interpolate_not_at_node (s := univ) (v := x)
    (fun i => Polynomial.eval (x i) (nodal s y)) (x := y j) (fun i _ => (hxy i j).symm)
  rw [← eq_interpolate hx.injOn hd] at e
  simp only [eval_nodal, nodalWeight, prod_inv_distrib] at e
  rw [e, neg_div, mul_div_cancel_left₀ _ hn, ← sum_neg_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← neg_sub (x i) (y j), inv_neg]
  simp only [div_eq_mul_inv]
  ring

variable (a : X → ℝ) (b : Y → ℝ) (M : Matrix X (Option Y) ℝ)

/-- Orthogonality determines each squared star amplitude. -/
theorem row_residue_of_orthogonal (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1) (ha : ∀ i, a i ≠ 0)
    (star : ∀ i, M i none = a i)
    (finite : ∀ i j, M i (some j) = a i * b j / (x i - y j))
    (rows : M * Mᵀ = 1) (i : X) : a i ^ 2 = rowResidue x y i := by
  let v := fun k => rowResidue x y k / a k
  have hv : Mᵀ *ᵥ v = Pi.single none 1 := by
    funext j
    rw [Matrix.mulVec, dotProduct, Pi.single_apply]
    cases j with
    | none =>
      simp only [Matrix.transpose_apply, star, v, mul_div_cancel₀ _ (ha _), if_true]
      exact residue_mass x y hx hc
    | some j =>
      have pole : ∑ k, rowResidue x y k / (x k - y j) = 0 := by
        unfold rowResidue
        rw [pole_evaluation x y hx hxy hc univ j,
          prod_eq_zero (mem_univ j) (sub_self _), neg_zero, zero_div]
      rw [if_neg (by simp : (some j : Option Y) ≠ none), ← mul_zero (b j), ← pole, Finset.mul_sum]
      refine sum_congr rfl fun k _ => ?_
      rw [Matrix.transpose_apply, finite]
      unfold v
      have hk := ha k
      field_simp
  have he := congrArg (fun z => M *ᵥ z) hv
  simp only [Matrix.mulVec_mulVec, rows, Matrix.one_mulVec, Matrix.mulVec_single_one] at he
  have hi := congrFun he i
  rw [Matrix.col_apply, star] at hi
  exact (sq (a i)).trans ((div_eq_iff (ha i)).mp hi).symm

private theorem flip_products {ι : Type*} (s : Finset ι) (z : ι → ℝ) (v : ℝ) :
    (∏ i ∈ s, (v - z i)) = (-1 : ℝ) ^ s.card * ∏ i ∈ s, (z i - v) := by
  rw [← prod_const, ← prod_mul_distrib]
  exact prod_congr rfl fun _ _ => by ring

omit [DecidableEq X] in
private theorem reverse_signs (hc : Fintype.card X = Fintype.card Y + 1) (j : Y) :
    -(∏ t ∈ univ.erase j, (y j - y t)) / (∏ i, (y j - x i)) =
      (colResidue x y j)⁻¹ := by
  have hy : 0 < Fintype.card Y := Fintype.card_pos_iff.mpr ⟨j⟩
  have hs : (-1 : ℝ) ^ Fintype.card X = (-1 : ℝ) ^ (Fintype.card Y - 1) := by
    rw [show Fintype.card X = Fintype.card Y - 1 + 2 by omega, pow_add]
    norm_num
  rw [flip_products univ x (y j), flip_products (univ.erase j) y (y j), card_erase_of_mem (mem_univ j),
    card_univ, card_univ, hs, ← mul_neg, mul_div_mul_left _ _ (by simp), colResidue,
    inv_div, div_neg, neg_div]

/-- Removing one zero before interpolation evaluates the weighted square
of a single Cauchy column. -/
private theorem squared_pole (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1) (j : Y) :
    (∑ i, rowResidue x y i / (x i - y j) / (x i - y j)) = (colResidue x y j)⁻¹ := by
  rw [← reverse_signs x y hc j, ← pole_evaluation x y hx hxy hc (univ.erase j) j]
  refine sum_congr rfl fun i _ => ?_
  rw [rowResidue, div_right_comm _ (∏ r ∈ univ.erase i, (x i - x r)) (x i - y j),
    ← prod_erase_mul _ (fun t => x i - y t) (mem_univ j),
    mul_div_cancel_right₀ _ (sub_ne_zero.mpr (hxy i j))]

/-- The squared ordinary factors are the reciprocal-derivative residues.
No prior positivity hypothesis on the products is needed. -/
theorem col_residue_of_orthogonal (hx : Function.Injective x) (hxy : ∀ i j, x i ≠ y j)
    (hc : Fintype.card X = Fintype.card Y + 1) (ha : ∀ i, a i ≠ 0)
    (star : ∀ i, M i none = a i)
    (finite : ∀ i j, M i (some j) = a i * b j / (x i - y j))
    (rows : M * Mᵀ = 1) (cols : Mᵀ * M = 1) (j : Y) :
    b j ^ 2 = colResidue x y j := by
  have ar := row_residue_of_orthogonal x y a b M hx hxy hc ha star finite rows
  have hnorm := congrArg (fun N => N (some j) (some j)) cols
  simp only [Matrix.mul_apply, Matrix.one_apply_eq, Matrix.transpose_apply, finite] at hnorm
  have eq : b j ^ 2 * (colResidue x y j)⁻¹ = 1 := by
    rw [← squared_pole x y hx hxy hc j, Finset.mul_sum, ← hnorm]
    refine sum_congr rfl fun i _ => ?_
    rw [← ar]
    simp only [div_eq_mul_inv]
    ring
  have hz : colResidue x y j ≠ 0 := by
    intro h
    simp [h] at eq
  exact (div_eq_iff hz).mp (by simpa [div_eq_mul_inv] using eq) |>.trans (one_mul _)

end Fourier.Cauchy

namespace Fourier.Young.Grid
open Contents Cauchy
open scoped Classical Matrix

variable {n : ℕ} (μ : Shape (n+1))

/-- The star and old-letter normalizations of the actual Young crossing
are uniquely determined by the addable and removable contents. -/
theorem cell_residues
    (hx : Function.Injective (fun u : Up μ => edge u.property))
    (hxy : ∀ (u : Up μ) (d : Down μ), edge u.property ≠ edge d.property) :
    (∀ u : Up μ, weight μ u.val ^ 2 =
      rowResidue (fun v : Up μ => edge v.property) (fun d : Down μ => edge d.property) u) ∧
    (∀ d : Down μ, (weight d.val μ)⁻¹ ^ 2 =
      colResidue (fun v : Up μ => edge v.property) (fun a : Down μ => edge a.property) d) := by
  let x := fun u : Up μ => edge u.property
  let y := fun d : Down μ => edge d.property
  let a := fun u : Up μ => weight μ u.val
  let b := fun d : Down μ => (weight d.val μ)⁻¹
  have hc : Fintype.card (Up μ) = Fintype.card (Down μ) + 1 := Corners.diagonal_count μ
  have ha : ∀ i, a i ≠ 0 := fun i => (weight_pos μ i.val).ne'
  have star : ∀ i, cell μ i none = a i := fun _ => rfl
  have finite : ∀ i j, cell μ i (some j) = a i * b j / (x i - y j) := by
    intro i j
    simp [cell, a, b, x, y, div_eq_mul_inv]
  exact ⟨row_residue_of_orthogonal x y a b (cell μ) hx hxy hc ha star finite (cell_rows μ),
    col_residue_of_orthogonal x y a b (cell μ) hx hxy hc ha star finite (cell_rows μ) (cell_columns μ)⟩

/-- In the positive Young convention both square roots have fixed sign.
In particular the ordinary factor is the reciprocal of the weight of
the edge into μ, not the weight itself. -/
theorem cell_normalizations
    (hx : Function.Injective (fun u : Up μ => edge u.property))
    (hxy : ∀ (u : Up μ) (d : Down μ), edge u.property ≠ edge d.property) :
    (∀ u : Up μ, weight μ u.val =
      Real.sqrt (rowResidue (fun v : Up μ => edge v.property)
        (fun d : Down μ => edge d.property) u)) ∧
    (∀ d : Down μ, (weight d.val μ)⁻¹ =
      Real.sqrt (colResidue (fun v : Up μ => edge v.property)
        (fun a : Down μ => edge a.property) d)) := by
  obtain ⟨ha, hb⟩ := cell_residues μ hx hxy
  constructor
  · intro u
    rw [← ha, Real.sqrt_sq (weight_pos μ u.val).le]
  · intro d
    rw [← hb, Real.sqrt_sq (inv_nonneg.mpr (weight_pos d.val μ).le)]

/-- Equality of the actual cell and the residue-normalized Cauchy matrix,
in the same complex coefficient convention as the exterior transform. -/
theorem cell_eq_cauchy
    (hx : Function.Injective (fun u : Up μ => edge u.property))
    (hxy : ∀ (u : Up μ) (d : Down μ), edge u.property ≠ edge d.property) :
    (cell μ).map Complex.ofReal =
      let x := fun u : Up μ => edge u.property
      let y := fun d : Down μ => edge d.property
      matrix x y (fun i => Real.sqrt (rowResidue x y i))
        (fun j => Real.sqrt (colResidue x y j)) := by
  obtain ⟨ha, hb⟩ := cell_normalizations μ hx hxy
  ext i j
  cases j with
  | none => exact congrArg Complex.ofReal (ha i)
  | some j =>
    change ((weight μ i.val / weight j.val μ * (edge i.property - edge j.property)⁻¹ : ℝ) : ℂ) = _
    simp only [matrix, Matrix.of_apply, div_eq_mul_inv, ← ha i, ← hb j]

end Fourier.Young.Grid
