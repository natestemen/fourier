import Fourier.PaddedBasis

/-!
# Exterior restriction of the common padded matrix

Compression gives the desired determinant without any extra sign.
The two lifted isometries have identical cross Gram matrix, so the
same identity holds on the entire output space, with no leakage.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Padding
variable {α β : Type} [LinearOrder α] [LinearOrder β] {l k N : ℕ}
    (e : l+k = N) (U : Matrix β α ℂ)

def extend (N : ℕ) (U : Matrix β α ℂ) : Matrix (Alphabet N β) (Alphabet N α) ℂ :=
  (Matrix.fromBlocks (1 : Matrix (Fin N) (Fin N) ℂ) 0 0 U).submatrix ofLex ofLex

theorem block (Q : Basis β k) (P : Basis α k) :
    ((extend N U).submatrix (word (insert e Q)) (word (insert e P))).submatrix
        (positions e) (positions e) =
      Matrix.fromBlocks (1 : Matrix (Fin l) (Fin l) ℂ) 0 0
        (U.submatrix (word Q) (word P)) := by
  change ((extend N U).submatrix (word (fill e Q)) (word (fill e P))).submatrix _ _ = _
  rw [filled,filled]
  ext (i|i) (j|j) <;> simp [Matrix.submatrix_apply,front,back,extend,real,dummy,Matrix.one_apply]

theorem determinant (Q : Basis β k) (P : Basis α k) :
    compound N (extend N U) (insert e Q) (insert e P) = compound k U Q P := by
  have t := congrArg Matrix.det (block e U Q P)
  rw [Matrix.det_submatrix_equiv_self,Matrix.det_fromBlocks_zero₂₁,Matrix.det_one,one_mul] at t
  exact t

variable [Fintype α] [Fintype β]

omit [LinearOrder β] [Fintype α] in
theorem columns (hU : Uᴴ * U = 1) :
    (extend N U)ᴴ * extend N U = 1 := by
  rw [extend, Matrix.conjTranspose_submatrix,Matrix.submatrix_mul_equiv,
    Matrix.fromBlocks_conjTranspose,Matrix.fromBlocks_multiply]
  simp [hU,Matrix.fromBlocks_one,Matrix.submatrix_one_equiv]

def packed (α : Type) [LinearOrder α] (e : l+k = N) :
    Matrix (Basis (Alphabet N α) N) (Basis α k) ℂ :=
  Matrix.of fun Q P => if Q = insert e P then 1 else 0

theorem packed_columns : (packed α e)ᴴ * packed α e = 1 := by
  ext i j
  simp [packed,Matrix.mul_apply,Matrix.conjTranspose_apply,apply_ite star,eq_comm,
    Matrix.one_apply,(insert e).injective.eq_iff]

theorem compression :
    (packed β e)ᴴ * (compound N (extend N U) * packed α e) = compound k U := by
  ext Q P
  simp [packed,Matrix.mul_apply,Matrix.conjTranspose_apply,apply_ite star,ite_mul,mul_ite,
    determinant e U]

open scoped ComplexOrder in
theorem lift_exact (hU : Uᴴ * U = 1) :
    compound N (extend N U) * packed α e = packed β e * compound k U := by
  let A := compound N (extend N U) * packed α e
  let B := packed β e * compound k U
  have ha : Aᴴ * A = 1 := by
    unfold A
    rw [Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc (compound _ _)ᴴ,
      compound_columns _ (columns U hU),Matrix.one_mul,packed_columns]
  have hb : Bᴴ * B = 1 := by
    unfold B
    rw [Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc (packed _ _)ᴴ,
      packed_columns,Matrix.one_mul,compound_columns _ hU]
  have c : Bᴴ * A = 1 := by
    unfold A B
    rw [Matrix.conjTranspose_mul,Matrix.mul_assoc,compression,compound_columns _ hU]
  have d : Aᴴ * B = 1 := by
    simpa using congrArg Matrix.conjTranspose c
  change A = B
  apply sub_eq_zero.mp
  apply Matrix.conjTranspose_mul_self_eq_zero.mp
  rw [Matrix.conjTranspose_sub,Matrix.sub_mul,Matrix.mul_sub,Matrix.mul_sub,ha,hb,c,d]
  simp

end Fourier.Exterior.Padding
