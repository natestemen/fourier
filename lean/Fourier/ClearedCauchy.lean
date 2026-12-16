import Fourier.SingularWindow
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.LinearAlgebra.Vandermonde

/-!
# Cauchy determinants with arbitrary selected ties

Interpolate the denominator-cleared columns at the negated row nodes.
The diagonal specialization computes the coefficient determinant, and
the second evaluation gives both Vandermonde factors. There is no
limiting process at a tie. The negative Vandermonde contains the
entire reversal sign, even for empty and singleton lists.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Triangular
open Finset Matrix Lagrange

variable {h : ℕ} (q p : Fin h → ℝ)

private def polys (i : Fin h) : Polynomial ℝ := nodal (univ.erase i) (-q)

private theorem eval_poly (i j : Fin h) :
    (polys q i).eval (-p j) = polynomialStage q (some ∘ p) ∅ i j := by
  rw [polys,eval_nodal,polynomialStage,Matrix.of_apply,
    ← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  simp only [piece,ite_true,one_mul]
  exact Finset.prod_congr rfl fun a ha => by
    rw [if_neg (Finset.mem_erase.mp ha).1]
    simp [gap]
    ring

private def coeffs : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j => (polys q j).coeff i.val

private theorem factor_stage :
    (polynomialStage q (some ∘ p) ∅)ᵀ = vandermonde (-p) * coeffs q := by
  ext i j
  rw [Matrix.transpose_apply,← eval_poly,Matrix.mul_apply]
  have deg : (polys q j).natDegree < h := by
    rw [polys,natDegree_nodal,Finset.card_erase_of_mem (Finset.mem_univ _),
      Finset.card_univ,Fintype.card_fin]
    have := j.isLt
    omega
  have support := Polynomial.supp_subset_range deg
  rw [Polynomial.eval,Polynomial.eval₂]
  rw [Polynomial.sum_eq_of_subset _ (fun a => zero_mul ((-p i) ^ a)) support,
    ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [vandermonde,coeffs,Matrix.of_apply,Pi.neg_apply,RingHom.id_apply,mul_comm]

theorem prod_upper (f : Fin h → Fin h → ℝ) :
    (∏ i, ∏ j ∈ Ioi i, f i j) = ∏ i, ∏ j, if i < j then f i j else 1 := by
  refine Finset.prod_congr rfl fun i _ => ?_
  have eq : Ioi i = univ.filter (fun j => i < j) := by ext; simp
  rw [eq,Finset.prod_filter]

theorem vandermonde_pair :
    (vandermonde q).det * (vandermonde (-q)).det =
      ∏ i, ∏ j, if j = i then 1 else q j - q i := by
  rw [det_vandermonde,det_vandermonde,prod_upper,prod_upper,Finset.prod_comm
    (f := fun i j => if i < j then (-q) j - (-q) i else 1),
    ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  simp only [Pi.neg_apply]
  split_ifs <;> first | rfl | omega | ring

private theorem diagonal_stage :
    (polynomialStage q (some ∘ q) ∅).det = (vandermonde q).det * (vandermonde (-q)).det := by
  have diag : polynomialStage q (some ∘ q) ∅ =
      Matrix.diagonal (fun i => ∏ j, if j = i then 1 else q j - q i) := by
    ext i j
    by_cases he : i = j
    · subst j
      simp [polynomialStage,piece,gap]
    · rw [Matrix.diagonal_apply_ne _ he,polynomialStage,Matrix.of_apply]
      apply Finset.prod_eq_zero (Finset.mem_univ j)
      simp [piece,Ne.symm he,gap]
  rw [diag,Matrix.det_diagonal,vandermonde_pair]

theorem cleared_cauchy (inj : Function.Injective q) :
    (polynomialStage q (some ∘ p) ∅).det =
      (vandermonde q).det * (vandermonde (-p)).det := by
  have eq := diagonal_stage q
  rw [← Matrix.det_transpose,factor_stage,Matrix.det_mul,mul_comm] at eq
  have hi : Function.Injective (-q) := fun i j he => inj (neg_injective he)
  have nz := Matrix.det_vandermonde_ne_zero_iff.mpr hi
  rw [← Matrix.det_transpose,factor_stage,Matrix.det_mul,mul_right_cancel₀ nz eq,mul_comm]

theorem wired_cauchy (α β : Fin h → ℝ) (inj : Function.Injective q) :
    (wired q (some ∘ p) α β).det =
      (∏ i, rowWeight q (some ∘ p) α i) * (∏ j, colWeight q (some ∘ p) β j) *
      (vandermonde q).det * (vandermonde (-p)).det := by
  rw [← det_scaled_empty _ _ _ _ inj,mul_assoc,
    mul_assoc (∏ i, rowWeight q (some ∘ p) α i),
    ← cleared_cauchy q p inj,← Matrix.det_mul_row,← Matrix.det_mul_column]
  rfl

end Fourier.Triangular
