import Fourier.FmmTags
import Fourier.ExteriorAngles
import Fourier.CordicAccuracy

/-!
# Acceptance amplitudes for strict Cauchy geometry

Orthogonality supplies the block estimate by testing against the two
positive weight vectors. The descriptor relation and its gap bounds
supply all geometric hypotheses. The same proof treats the star and
the singleton offsets.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior Real Finset
open scoped Matrix

structure Geometry (d : ℕ) (X Y : Type*) where
  x : X → ℕ
  y : Y → Option ℕ
  a : X → ℝ
  b : Y → ℝ
  grid : ∀ i, x i < 2^d
  valid : ∀ i j, Tag.Valid d (x i) (y j)
  posA : ∀ i, 0 < a i
  posB : ∀ j, 0 < b j

namespace Geometry
variable {d : ℕ} {X Y : Type*} (G : Geometry d X Y)

def coeff (i : X) (j : Y) := G.a i * G.b j / gap (G.x i) (G.y j)
def matrix : Matrix X Y ℂ := Matrix.of fun i j => (G.coeff i j:ℂ)
def linked (t : Tag d) (i : X) (j : Y) := Tag.Link t (G.x i) (G.y j)
instance (t : Tag d) (i : X) (j : Y) : Decidable (G.linked t i j) := by
  unfold linked; infer_instance

def common (i : X) (j : Y) := Tag.tagOf d (G.x i) (G.y j)
theorem common_match (i : X) (j : Y) : G.linked (G.common i j) i j :=
  Tag.hit (G.grid i) (G.valid i j)

def rowPart (t : Tag d) (j : Y) (i : X) := if G.linked t i j then G.a i else 0
def colPart (t : Tag d) (i : X) (j : Y) := if G.linked t i j then G.b j else 0

variable [Fintype X] [Fintype Y]

def rowMass (t : Tag d) (j : Y) := ∑ i, G.rowPart t j i ^ 2
def colMass (t : Tag d) (i : X) := ∑ j, G.colPart t i j ^ 2

omit [Fintype Y] in
theorem row_nonneg (t : Tag d) (j : Y) : 0 ≤ G.rowMass t j :=
  sum_nonneg fun _ _ => sq_nonneg _
omit [Fintype X] in
theorem col_nonneg (t : Tag d) (i : X) : 0 ≤ G.colMass t i :=
  sum_nonneg fun _ _ => sq_nonneg _

variable {G} {t : Tag d} {i : X} {j : Y}

omit [Fintype Y] in
theorem row_pos (h : G.linked t i j) : 0 < G.rowMass t j :=
  sum_pos' (fun _ _ => sq_nonneg _) ⟨i,mem_univ _,by rw [rowPart,if_pos h]; exact pow_pos (G.posA _) _⟩

omit [Fintype X] in
theorem col_pos (h : G.linked t i j) : 0 < G.colMass t i :=
  sum_pos' (fun _ _ => sq_nonneg _) ⟨j,mem_univ _,by rw [colPart,if_pos h]; exact pow_pos (G.posB _) _⟩

omit [Fintype X] [Fintype Y] in
theorem gap_pos (h : G.linked t i j) : 0 < |gap (G.x i) (G.y j)| :=
  (Tag.floor_pos t).trans_le (Tag.gap_range h).1

omit [Fintype X] [Fintype Y] in
theorem sign_coeff (h : G.linked t i j) :
    Tag.sign t * G.coeff i j = G.a i * G.b j / |gap (G.x i) (G.y j)| := by
  have e := Tag.signed_gap h
  have hn := abs_pos.mp (gap_pos h)
  have hs : Tag.sign t ≠ 0 := by have := Tag.sign_sq t; intro hz; rw [hz] at this; norm_num at this
  rw [coeff,← e]
  field_simp
  nlinarith [congrArg (fun z => G.a i * G.b j * z) (Tag.sign_sq t)]

variable (G)
variable [DecidableEq Y]

omit [Fintype Y] in
theorem dot_columns (orth : G.matrixᴴ * G.matrix = 1) (j k : Y) :
    ∑ i, G.coeff i j * G.coeff i k = if j = k then 1 else 0 := by
  apply Complex.ofReal_injective
  have h := congrArg (fun A : Matrix Y Y ℂ => A j k) orth
  simpa [Matrix.mul_apply,Matrix.conjTranspose_apply,Complex.star_def,matrix,Matrix.one_apply,apply_ite Complex.ofReal]
    using h

theorem contraction (orth : G.matrixᴴ * G.matrix = 1) (v : Y → ℝ) :
    ∑ i, (∑ j, G.coeff i j * v j)^2 = ∑ j, v j^2 := by
  calc
    _ = ∑ i, ∑ j, ∑ k, G.coeff i j * G.coeff i k * (v j * v k) := by
      simp only [sq,sum_mul,mul_sum]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      apply sum_congr rfl
      intro k _
      ring
    _ = ∑ j, ∑ k, (∑ i, G.coeff i j * G.coeff i k) * (v j * v k) := by
      rw [sum_comm]
      apply sum_congr rfl
      intro j _
      rw [sum_comm]
      simp only [sum_mul]
    _ = _ := by simp [dot_columns G orth,ite_mul,sq]

omit [Fintype X] [Fintype Y] [DecidableEq Y] in
private theorem test_pair (h : G.linked t i j) (u : X) (v : Y) :
    G.rowPart t j u ^ 2 * G.colPart t i v ^ 2 ≤
      (3*Tag.floorGap t)*Tag.sign t * (G.rowPart t j u * (G.coeff u v * G.colPart t i v)) := by
  unfold rowPart colPart
  split
  · next ha =>
    split
    · next hb =>
      have rect : G.linked t u v := Tag.rectangle h ha hb
      have cap := (Tag.gap_range rect).2
      have hp := gap_pos rect
      rw [show (3*Tag.floorGap t)*Tag.sign t * (G.a u * (G.coeff u v * G.b v)) =
          (3*Tag.floorGap t) * ((G.a u*G.b v) * (Tag.sign t*G.coeff u v)) by ring,
          sign_coeff rect,← mul_div_assoc,← mul_div_assoc,le_div_iff₀ hp]
      linarith only [mul_le_mul_of_nonneg_left cap (mul_nonneg (sq_nonneg (G.a u)) (sq_nonneg (G.b v)))]
    · simp
  · simp

/-- Test the rectangular submatrix only on the two restricted weight
vectors. In particular no condition number of these vectors enters. -/
theorem rectangle_bound (orth : G.matrixᴴ * G.matrix = 1) (h : G.linked t i j) :
    √(G.rowMass t j) * √(G.colMass t i) ≤ 3*Tag.floorGap t := by
  let r := G.rowPart t j
  let c := G.colPart t i
  let z (u : X) := ∑ v, G.coeff u v * c v
  let m := √(G.rowMass t j) * √(G.colMass t i)
  have hm : 0 < m := mul_pos (sqrt_pos.mpr (row_pos h)) (sqrt_pos.mpr (col_pos h))
  have em : m^2 = G.rowMass t j * G.colMass t i := by
    unfold m
    rw [mul_pow,Real.sq_sqrt (row_pos h).le,Real.sq_sqrt (col_pos h).le]
  have test : m^2 ≤ (3*Tag.floorGap t) * (Tag.sign t * ∑ u, r u * z u) := by
    rw [em,rowMass,colMass,← mul_assoc,sum_mul]
    simp only [z,r,c,Finset.mul_sum]
    exact sum_le_sum fun u _ => sum_le_sum fun v _ => G.test_pair h u v
  have norm : Tag.sign t * (∑ u, r u * z u) ≤ m := by
    apply le_of_sq_le_sq _ hm.le
    rw [mul_pow,Tag.sign_sq,one_mul,em]
    have hs : ∑ u, z u^2 = G.colMass t i := G.contraction orth c
    exact (sum_mul_sq_le_sq_mul_sq univ r z).trans_eq (congrArg (fun v => G.rowMass t j * v) hs)
  apply le_of_mul_le_mul_right _ hm
  rw [← sq]
  exact test.trans (mul_le_mul_of_nonneg_left norm (by have := Tag.floor_pos t; positivity))

end Geometry
end Fourier.Fmm
