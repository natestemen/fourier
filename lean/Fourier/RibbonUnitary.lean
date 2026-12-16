import Fourier.RibbonMatrix

/-!
# Orthogonality of the mixed exchange

The complete expansion and the real Young representation give
orthonormal columns. Reversing the signs and lengths gives the
opposite dimension bound, so the exchange is square, including
in the empty sectors. No counting formula for ribbons is used.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.DiagramWindow.Ribbon
open Contents Strip Young

variable {m h k : ℕ} {s : Orientation} {K : Shape m} {B : Shape (m+k+h)}

theorem moved_orthogonal (V : Tableau K) (R R' : Source s K B) :
    moved V R ⬝ᵥ moved V R' = if R = R' then 1 else 0 := by
  let g := exchange m h k
  let M := (representation _).rep B g
  have eq : Mᵀ * M = 1 := by
    rw [show Mᵀ = (representation _).rep B g⁻¹ from ((representation _).inv B g).symm]
    unfold M
    rw [← (representation _).mul,inv_mul_cancel,(representation _).one]
  change M *ᵥ before V R ⬝ᵥ M *ᵥ before V R' = _
  rw [← Matrix.vecMul_transpose M (before V R), ← Matrix.dotProduct_mulVec,
    Matrix.mulVec_mulVec,eq,Matrix.one_mulVec,before_orthogonal]

theorem real_entry (S : Target s K B) (R : Source s K B) :
    conj (matrix s K B S R) = matrix s K B S R := by
  obtain ⟨V⟩ := tableau_nonempty K
  rw [← overlap V,Complex.conj_ofReal]

theorem parseval (V : Tableau K) (R R' : Source s K B) :
    (∑ S, matrix s K B S R * matrix s K B S R') = ((moved V R ⬝ᵥ moved V R' : ℝ) : ℂ) := by
  rw [dotProduct,Complex.ofReal_sum]
  simp_rw [Complex.ofReal_mul,expansion V R',Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [← overlap V R S,dotProduct,Complex.ofReal_sum,Finset.sum_mul]
  exact Finset.sum_congr rfl fun Y _ => by rw [Complex.ofReal_mul]; ring

variable (s K B)

theorem columns : (matrix s K B)ᴴ * matrix s K B = 1 := by
  obtain ⟨V⟩ := tableau_nonempty K
  ext R R'
  simp only [Matrix.mul_apply,Matrix.conjTranspose_apply,Complex.star_def,real_entry,
    parseval V,moved_orthogonal,Matrix.one_apply]
  split <;> simp

private theorem le_size {N : ℕ} (D : Shape N) (e : m+k+h = N) :
    Fintype.card (Mid (dualSign s) s K D (m+h)) ≤
      Fintype.card (Mid s (dualSign s) K D (m+k)) := by
  subst N
  have hi : Function.Injective (matrix s K D).mulVecLin := by
    intro x y he
    change matrix s K D *ᵥ x = matrix s K D *ᵥ y at he
    have ha := congrArg (fun z => (matrix s K D)ᴴ *ᵥ z) he
    simpa only [Matrix.mulVec_mulVec,columns,Matrix.one_mulVec] using ha
  simpa only [Module.finrank_pi] using LinearMap.finrank_le_finrank_of_injective hi

theorem size : Fintype.card (Target s K B) = Fintype.card (Source s K B) := by
  apply le_antisymm _ (le_size (h := h) (k := k) s K B rfl)
  cases s
  · exact le_size (h := k) (k := h) .horizontal K B (Nat.add_right_comm m h k)
  · exact le_size (h := k) (k := h) .vertical K B (Nat.add_right_comm m h k)

theorem rows : matrix s K B * (matrix s K B)ᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq _ _ ℂ (size s K B)).mpr (columns s K B)

end Fourier.DiagramWindow.Ribbon
