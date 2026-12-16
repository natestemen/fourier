import Fourier.RibbonUnitary
import Fourier.SquareCauchy

/-!
# Removing positive diagonal factors

A matrix with orthonormal columns and one with orthonormal rows
coincide if they agree after positive row and column scalings.
Multiplying the scaled equation by the two adjoints gives a second
equation with the factors interchanged. Their sum has a strictly
positive common factor.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.DiagramWindow.Ribbon

variable {I J : Type} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
  (O U : Matrix I J ℂ) (left : Oᴴ * O = 1) (right : U * Uᴴ = 1)
  (a : I → ℝ) (b : J → ℝ) (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j)

include left right ha hb in
theorem cancel_scaling
    (scaled : ∀ i j, O i j * (b j : ℂ) = (a i : ℂ) * U i j) : O = U := by
  let A := Matrix.diagonal (fun i => (a i : ℂ))
  let B := Matrix.diagonal (fun j => (b j : ℂ))
  have eq : O * B = A * U := by
    ext i j
    rw [Matrix.mul_diagonal,Matrix.diagonal_mul]
    exact scaled i j
  have dual : B * Uᴴ = Oᴴ * A := by
    calc
      _ = Oᴴ * (O * B) * Uᴴ := by rw [← Matrix.mul_assoc,left,Matrix.one_mul]
      _ = _ := by rw [eq,Matrix.mul_assoc,Matrix.mul_assoc,right,Matrix.mul_one]
  ext i j
  have he := congrArg (fun M : Matrix J I ℂ => conj (M j i)) dual
  simp only [B,A,Matrix.diagonal_mul,Matrix.mul_diagonal,Matrix.conjTranspose_apply,
    ← starRingEnd_apply,map_mul,Complex.conj_ofReal,starRingEnd_self_apply] at he
  have nz : ((a i : ℂ) + (b j : ℂ)) ≠ 0 := by
    rw [← Complex.ofReal_add]
    exact Complex.ofReal_ne_zero.mpr (add_pos (ha i) (hb j)).ne'
  apply mul_left_cancel₀ nz
  linear_combination scaled i j - he

include left right ha hb in
theorem cancel_squares (phase : I → J → ℂ) (v w : I → J → ℝ)
    (realO : ∀ i j, O i j = phase i j * (|v i j| : ℝ))
    (realU : ∀ i j, U i j = phase i j * (|w i j| : ℝ))
    (sq : ∀ i j, v i j ^ 2 * b j ^ 2 = a i ^ 2 * w i j ^ 2) : O = U := by
  apply cancel_scaling O U left right a b ha hb
  intro i j
  have mag : |v i j| * b j = a i * |w i j| := by
    have e := congrArg Real.sqrt (sq i j)
    rwa [← mul_pow,← mul_pow,Real.sqrt_sq_eq_abs,Real.sqrt_sq_eq_abs,abs_mul,abs_mul,
      abs_of_pos (ha i),abs_of_pos (hb j)] at e
  rw [realO,realU,mul_assoc,← Complex.ofReal_mul,mag,Complex.ofReal_mul,mul_left_comm]

end Fourier.DiagramWindow.Ribbon
