import Fourier.FmmGeometry
import Fourier.Cauchy

/-!
# Scale bounds for actual interlacing residues

A test against the translated coordinate times the star column bounds
the *sum* of the ordinary column residues. The row lower bound then
follows from unitarity and the integer spacing, with no loss proportional
to the number of nodes. This argument also covers a lone star.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior Real Finset
open scoped Matrix

structure Strict (p : Plan) (X Y : Type*) [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] where
  x : X → ℕ
  y : Y → ℕ
  a : X → ℝ
  b : Y → ℝ
  x_grid : ∀ i, x i < 2^p.d
  y_grid : ∀ j, y j < 2^p.d
  x_inj : Function.Injective x
  y_inj : Function.Injective y
  disjoint : ∀ i j, x i ≠ y j
  card : Fintype.card X = Fintype.card Y + 1
  cap : Fintype.card X ≤ p.K
  a_pos : ∀ i, 0 < a i
  b_pos : ∀ j, 0 < b j
  a_sq : ∀ i, a i ^ 2 = (∏ j, ((x i:ℝ) - y j)) / ∏ r ∈ univ.erase i, ((x i:ℝ) - x r)
  b_sq : ∀ j, b j ^ 2 = -(∏ i, ((x i:ℝ) - y j)) / ∏ t ∈ univ.erase j, ((y t:ℝ) - y j)

namespace Strict
variable {p : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict p X Y)

def geom : Geometry p.d X (Option Y) where
  x := S.x
  y := Option.map S.y
  a := S.a
  b := fun j => j.elim 1 S.b
  grid := S.x_grid
  valid i j := by cases j with
    | none => trivial
    | some j => exact ⟨S.y_grid j,S.disjoint i j⟩
  posA := S.a_pos
  posB j := by cases j with
    | none => exact one_pos
    | some j => exact S.b_pos j

@[simp] theorem star (i : X) : S.geom.coeff i none = S.a i := by simp [Geometry.coeff,geom,gap]

theorem ordinary (i : X) (j : Y) :
    S.geom.coeff i (some j) = S.a i * S.b j / ((S.x i:ℝ)-S.y j) := rfl

theorem as_cauchy : S.geom.matrix =
    Cauchy.matrix (fun i => S.x i) (fun j => S.y j) S.a S.b := by
  ext i j
  cases j <;> simp [Geometry.matrix,Cauchy.matrix,star,ordinary]

theorem orthogonal : S.geom.matrixᴴ * S.geom.matrix = 1 ∧ S.geom.matrix * S.geom.matrixᴴ = 1 := by
  rw [as_cauchy]
  apply Cauchy.orthogonal _ _ _ _ _ _ _ S.card S.a_sq S.b_sq
  · exact fun i j e => S.x_inj (Nat.cast_injective e)
  · exact fun i j e => S.y_inj (Nat.cast_injective e)
  · exact fun i j e => S.disjoint i j (Nat.cast_injective e)

theorem columns (j : Option Y) : ∑ i, S.geom.coeff i j ^ 2 = 1 := by
  simpa only [sq,if_pos rfl] using S.geom.dot_columns S.orthogonal.1 j j

theorem rows (i : X) : ∑ j, S.geom.coeff i j ^ 2 = 1 := by
  apply Complex.ofReal_injective
  have h := congrArg (fun A : Matrix X X ℂ => A i i) S.orthogonal.2
  simpa [Matrix.mul_apply,Matrix.conjTranspose_apply,Complex.star_def,Geometry.matrix,
    Matrix.one_apply,sq] using h

theorem total : ∑ i, S.a i ^ 2 = 1 := by simpa using S.columns none

theorem coeff_sq (i : X) (j : Option Y) :
    S.geom.coeff i j ^ 2 ≤ S.a i ^ 2 * S.geom.b j ^ 2 := by
  cases j with
  | none => simp [geom,Geometry.coeff,gap]
  | some j =>
    have ne : S.x i ≠ S.y j := S.disjoint i j
    have gap1 : (1:ℝ) ≤ |(S.x i:ℝ)-S.y j| := by
      rcases ne.lt_or_gt with h|h
      · apply le_trans _ (neg_le_abs _)
        have hf : (S.x i:ℝ)+1 ≤ S.y j := by exact_mod_cast h
        linarith
      · apply le_trans _ (le_abs_self _)
        have hf : (S.y j:ℝ)+1 ≤ S.x i := by exact_mod_cast h
        linarith
    rw [ordinary,div_pow,mul_pow,←sq_abs ((S.x i:ℝ)-S.y j)]
    exact div_le_self (by positivity) (one_le_pow₀ gap1)

def translated (i : X) := ((S.x i:ℝ)+1)*S.a i

theorem translated_norm : (∑ i, S.translated i ^ 2) ≤ (2:ℝ)^(2*p.d) := by
  calc
    _ ≤ ∑ i, ((2:ℝ)^p.d)^2 * S.a i ^ 2 := by
      apply sum_le_sum
      intro i _
      have h : (S.x i:ℝ)+1 ≤ 2^p.d := by exact_mod_cast S.x_grid i
      unfold translated
      rw [mul_pow]
      gcongr
    _ = _ := by rw [← mul_sum,S.total,mul_one,Nat.mul_comm 2,pow_mul]

theorem moment (j : Option Y) :
    S.geom.b j ≤ ∑ i, S.geom.coeff i j * S.translated i := by
  cases j with
  | none =>
    change 1 ≤ _
    rw [←S.total]
    apply sum_le_sum
    intro i _
    rw [star,translated,sq]
    nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) (S.x i)) (sq_nonneg (S.a i))]
  | some j =>
    have zero : ∑ i, S.geom.coeff i (some j) * S.a i = 0 := by
      simpa using S.geom.dot_columns S.orthogonal.1 (some j) none
    have e (i : X) : S.geom.coeff i (some j) * S.translated i =
        S.a i^2 * S.b j + (S.geom.coeff i (some j) * S.a i) * ((S.y j:ℝ)+1) := by
      have ne : (S.x i:ℝ) - S.y j ≠ 0 := sub_ne_zero.mpr
        (by exact_mod_cast S.disjoint i j)
      rw [ordinary,translated]
      field_simp
      ring
    simp only [e,sum_add_distrib,←sum_mul,zero,S.total,one_mul,zero_mul,add_zero]
    exact le_rfl

theorem column_mass : (∑ j, S.geom.b j ^ 2) ≤ (2:ℝ)^(2*p.d) := by
  let z (i : X) := ∑ j, S.geom.coeff i j * S.geom.b j
  let B := ∑ j, S.geom.b j ^ 2
  have low : B ≤ ∑ i, z i * S.translated i := by
    calc
      _ ≤ ∑ j, (∑ i, S.geom.coeff i j * S.translated i) * S.geom.b j :=
        sum_le_sum fun j _ => by
          rw [sq]; exact mul_le_mul_of_nonneg_right (S.moment j) (S.geom.posB _).le
      _ = _ := by
        simp only [z,sum_mul]
        rw [sum_comm]
        apply sum_congr rfl
        exact fun _ _ => sum_congr rfl fun _ _ => by ring
  have bp : 0 < B := sum_pos' (fun _ _ => sq_nonneg _) ⟨none,mem_univ _,sq_pos_of_pos (S.geom.posB _)⟩
  have z2 : ∑ i, z i ^ 2 = B := S.geom.contraction S.orthogonal.1 S.geom.b
  apply le_of_mul_le_mul_left _ bp
  rw [← sq]
  apply (pow_le_pow_left₀ bp.le low 2).trans
  apply (sum_mul_sq_le_sq_mul_sq univ z S.translated).trans
  rw [z2]
  exact mul_le_mul_of_nonneg_left S.translated_norm bp.le

theorem row_range (i : X) :
    tol (2*p.d) ≤ S.a i ^ 2 ∧ S.a i ^ 2 ≤ (2:ℝ)^(2*p.d) := by
  constructor
  · rw [tol,div_le_iff₀ (by positivity),←S.rows i]
    apply (sum_le_sum (s := univ) fun j _ => S.coeff_sq i j).trans
    rw [←mul_sum]
    exact mul_le_mul_of_nonneg_left S.column_mass (sq_nonneg _)
  · apply (single_le_sum (s := univ) (f := fun k => S.a k ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ i)).trans
    rw [S.total]
    exact one_le_pow₀ (by norm_num)

theorem col_range (j : Option Y) :
    tol (2*p.d) ≤ S.geom.b j ^ 2 ∧ S.geom.b j ^ 2 ≤ (2:ℝ)^(2*p.d) := by
  constructor
  · apply (show tol (2*p.d) ≤ 1 from div_le_self zero_le_one (one_le_pow₀ (by norm_num))).trans
    rw [←S.columns j]
    apply (sum_le_sum (s := univ) fun i _ => S.coeff_sq i j).trans
    rw [←sum_mul,S.total,one_mul]
  · exact (single_le_sum (s := univ) (f := fun k => S.geom.b k ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ j)).trans S.column_mass

end Strict
end Fourier.Fmm
