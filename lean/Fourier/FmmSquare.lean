import Fourier.FmmStrict
import Fourier.SquareCauchy

/-!
# Square Cauchy geometry for the same multipole compiler

A square instance has two equally sized finite lists and no star.
The shared geometry has exactly the square transform as its matrix.
Removing one pole from a monic nodal polynomial identifies the image
of the column weights with the row weights, even at cardinality one.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Fmm
open FiniteExterior Real Finset

structure Square (p : Plan) (I : Type) [Fintype I] [LinearOrder I] where
  x : I → ℕ
  y : I → ℕ
  order : Cauchy.Square.Strict (fun i => x i) (fun j => y j)
  x_grid : ∀ i, x i < 2^p.d
  y_grid : ∀ j, y j < 2^p.d
  cap : Fintype.card I ≤ p.K

namespace Square
open Cauchy.Square
variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)

def a (i : I) := Real.sqrt (rowSq (fun i => S.x i) (fun j => S.y j) i)
def b (j : I) := Real.sqrt (colSq (fun i => S.x i) (fun j => S.y j) j)
theorem a_pos (i : I) : 0 < S.a i := Real.sqrt_pos.2 (S.order.row_pos i)
theorem b_pos (j : I) : 0 < S.b j := Real.sqrt_pos.2 (S.order.col_pos j)
theorem a_sq (i : I) : S.a i ^ 2 =
    (∏ j, ((S.x i:ℝ) - S.y j)) / ∏ r ∈ univ.erase i, ((S.x i:ℝ) - S.x r) :=
  Real.sq_sqrt (S.order.row_pos i).le
theorem b_sq (j : I) : S.b j ^ 2 =
    -(∏ i, ((S.y j:ℝ) - S.x i)) / ∏ t ∈ univ.erase j, ((S.y j:ℝ) - S.y t) :=
  Real.sq_sqrt (S.order.col_pos j).le

theorem x_inj : Function.Injective S.x :=
  fun _ _ e => S.order.upper.injective (congrArg Nat.cast e)
theorem y_inj : Function.Injective S.y :=
  fun _ _ e => S.order.sorted.injective (congrArg Nat.cast e)
theorem disjoint (i j : I) : S.x i ≠ S.y j :=
  fun e => S.order.apart i j (congrArg Nat.cast e)

def geom : Geometry p.d I I where
  x := S.x
  y j := some (S.y j)
  a := S.a
  b := S.b
  grid := S.x_grid
  valid i j := ⟨S.y_grid j,S.disjoint i j⟩
  posA := S.a_pos
  posB := S.b_pos

theorem ordinary (i j : I) :
    S.geom.coeff i j = S.a i * S.b j / ((S.x i:ℝ)-S.y j) := rfl

theorem as_cauchy :
    S.geom.matrix = transform (fun i => S.x i) (fun j => S.y j) := rfl

theorem orthogonal : S.geom.matrixᴴ * S.geom.matrix = 1 ∧ S.geom.matrix * S.geom.matrixᴴ = 1 :=
  ⟨S.order.columns,S.order.rows⟩

theorem columns (j : I) : ∑ i, S.geom.coeff i j ^ 2 = 1 := by
  simpa only [sq,if_pos rfl] using S.geom.dot_columns S.orthogonal.1 j j

theorem rows (i : I) : ∑ j, S.geom.coeff i j ^ 2 = 1 := by
  apply Complex.ofReal_injective
  have h := congrArg (fun A : Matrix I I ℂ => A i i) S.orthogonal.2
  simpa [Matrix.mul_apply,Matrix.conjTranspose_apply,Complex.star_def,Geometry.matrix,
    Matrix.one_apply,sq] using h

open Lagrange in
private theorem one_pole (x y : I → ℝ) (hx : Function.Injective x)
    (apart : ∀ i j, x i ≠ y j) (j : I) :
    (∑ i, rowSq x y i / (x i - y j)) = 1 := by
  have deg : ((univ : Finset I).card : WithBot ℕ) = (nodal (univ.erase j) y).degree + 1 := by
    rw [degree_nodal,← Nat.cast_one (R := WithBot ℕ),← Nat.cast_add,card_erase_add_one (mem_univ j)]
  have line := leadingCoeff_eq_sum hx.injOn deg
  rw [nodal_monic.leadingCoeff] at line
  rw [line]
  refine sum_congr rfl fun i _ => ?_
  rw [rowSq,div_right_comm _ _ (x i - y j),← prod_erase_mul _ (fun t => x i - y t) (mem_univ j),
    mul_div_cancel_right₀ _ (sub_ne_zero.mpr (apart i j)),eval_nodal]

theorem mat_b (i : I) : ∑ j, S.geom.coeff i j * S.b j = S.a i := by
  have pole := one_pole (fun j => S.y j) (fun i => S.x i) S.order.sorted.injective
    (fun j i => (S.order.apart i j).symm) i
  calc
    _ = S.a i * ∑ j, rowSq (fun j => S.y j) (fun i => S.x i) j / ((S.y j:ℝ)-S.x i) := by
      rw [mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [S.ordinary,div_mul_eq_mul_div,mul_assoc,← sq,S.b_sq,rowSq,neg_div,
        show (S.y j:ℝ) - S.x i = -((S.x i:ℝ)-S.y j) by ring,div_neg]
      ring
    _ = _ := by rw [pole,mul_one]

theorem mat_a (j : I) : ∑ i, S.geom.coeff i j * S.a i = S.b j := by
  have pole := one_pole (fun i => S.x i) (fun j => S.y j) S.order.upper.injective S.order.apart j
  calc
    _ = S.b j * ∑ i, rowSq (fun i => S.x i) (fun j => S.y j) i / ((S.x i:ℝ)-S.y j) := by
      rw [mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [S.ordinary,div_mul_eq_mul_div,mul_comm (S.a i),mul_assoc,← sq,S.a_sq,rowSq]
      ring
    _ = _ := by rw [pole,mul_one]

theorem mass_eq : (∑ i, S.a i ^ 2) = ∑ j, S.b j ^ 2 := by
  have eq := S.geom.contraction S.orthogonal.1 S.b
  simp_rw [S.mat_b] at eq
  exact eq

end Square
end Fourier.Fmm
