import Fourier.ForcedBasis

/-!
# Exact determinant and phases after deleting forced pairs

Both shuffles refer to the same enumeration of the common occupied
block. Its determinant is one. The residual determinant uses only
the free rows and columns, even when the original degree is large.
-/

noncomputable section
open scoped Matrix Classical
namespace Fourier.Exterior.Split

open Equiv
variable {A B X Y F : Type} [Fintype F] [LinearOrder F] [LinearOrder A] [LinearOrder B]
    [LinearOrder X] [LinearOrder Y] {h : ℕ}
    (e : (F ⊕ X) ≃ B) (f : (F ⊕ Y) ≃ A)
    (U : Matrix B A ℂ) (V : Matrix X Y ℂ)
    (block : U.submatrix e f = Matrix.fromBlocks (1 : Matrix F F ℂ) 0 0 V)
    (Q : Full e h) (P : Full f h)

include block in
omit [LinearOrder A] [LinearOrder B] in
theorem submatrix :
    U.submatrix (splitWord e Q) (splitWord f P) =
      Matrix.fromBlocks (1 : Matrix F F ℂ) 0 0
        (V.submatrix (word (strip e Q)) (word (strip f P))) := by
  ext (i|i) (j|j)
  · exact congrFun (congrFun block (.inl i)) (.inl j)
  · exact congrFun (congrFun block (.inl i)) (.inr (word (strip f P) j))
  · exact congrFun (congrFun block (.inr (word (strip e Q) i))) (.inl j)
  · exact congrFun (congrFun block (.inr (word (strip e Q) i))) (.inr (word (strip f P) j))

theorem permuted :
    (U.submatrix (splitWord e Q) (splitWord f P)).det =
      phase (shuffle e Q) * (phase (shuffle f P) * compound h U Q.val P.val) := by
  let L := positions (fits e Q)
  let M := U.submatrix (word Q.val) (word P.val)
  have r : (M.submatrix id (shuffle f P)).det = phase (shuffle f P) * M.det :=
    Matrix.det_permute' _ _
  have t : ((M.submatrix id (shuffle f P)).submatrix (shuffle e Q) id).det =
      phase (shuffle e Q) * (M.submatrix id (shuffle f P)).det := Matrix.det_permute _ _
  have eq : U.submatrix (splitWord e Q) (splitWord f P) =
      ((M.submatrix id (shuffle f P)).submatrix (shuffle e Q) id).submatrix L L := by
    ext i j
    change U (splitWord e Q i) (splitWord f P j) =
      U (word Q.val (shuffle e Q (L i))) (word P.val (shuffle f P (L j)))
    exact congrArg₂ U (shuffle_at e Q i).symm (shuffle_at f P j).symm
  rw [eq,Matrix.det_submatrix_equiv_self,t,r]
  rfl

theorem phase_self {k : ℕ} (σ : Perm (Fin k)) : phase σ * phase σ = 1 := by
  rcases Int.units_eq_one_or (Perm.sign σ) with h | h <;> simp [phase,h]

include block in
theorem minor :
    compound h U Q.val P.val =
      phase (shuffle e Q) * (phase (shuffle f P) *
        compound (h-Fintype.card F) V (strip e Q) (strip f P)) := by
  have a := permuted e f U Q P
  rw [submatrix e f U V block,Matrix.det_fromBlocks_zero₂₁,Matrix.det_one,one_mul] at a
  change compound _ V _ _ = _ at a
  rw [a]
  symm
  calc
    _ = (phase (shuffle e Q) * phase (shuffle e Q)) * (phase (shuffle f P) *
        phase (shuffle f P)) * compound h U Q.val P.val := by ring
    _ = _ := by rw [phase_self,phase_self,one_mul,one_mul]

end Fourier.Exterior.Split
