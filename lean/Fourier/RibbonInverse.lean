import Fourier.RibbonFormula

/-!
# Reverse mixed exchange

Running the common exterior transform backwards implements the inverse
stable permutation, as an equality of entire Young vectors.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.DiagramWindow.Ribbon
open Contents Young Strip

variable {m k h : ℕ} {K : Shape m} {B : Shape (m+k+h)} {s : Orientation}
  (V : Tableau K) (S : Target s K B)

def backwards := (representation _).rep B (exchange m h k)⁻¹ *ᵥ after V S

private theorem resolve_after (Y : Tableau B) :
    (after V S Y : ℂ) =
      ∑ R : Source s K B, (moved V R Y : ℂ) * (matrix s K B)ᴴ R S := by
  simp_rw [expansion,Finset.sum_mul,mul_assoc]
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum,← Matrix.mul_apply,rows,Matrix.one_apply]
  simp

theorem backwards_expansion (Y : Tableau B) :
    (backwards V S Y : ℂ) =
      ∑ R : Source s K B, (before V R Y : ℂ) * (matrix s K B)ᴴ R S := by
  let A := (representation _).rep B (exchange m h k)⁻¹
  have undo (R : Source s K B) : A *ᵥ moved V R = before V R := by
    rw [moved,Matrix.mulVec_mulVec]
    unfold A
    rw [← (representation _).mul,inv_mul_cancel,(representation _).one,Matrix.one_mulVec]
  change ((∑ W, A Y W * after V S W : ℝ) : ℂ) = _
  simp_rw [Complex.ofReal_sum,Complex.ofReal_mul,resolve_after V S,Finset.mul_sum,← mul_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun R _ => ?_
  rw [← Finset.sum_mul]
  simp_rw [← Complex.ofReal_mul,← Complex.ofReal_sum]
  exact congrArg (fun z : ℝ => (z : ℂ) * (matrix s K B)ᴴ R S) (congrFun (undo R) Y)

variable (D : Target .horizontal K B)

theorem reverse_parameters (D : Target .horizontal K B) : Thin K.val B.val ∧
    h = (links K.val B.val).card + (h - (links K.val B.val).card) := by
  have bd := Finset.card_le_card (outputRows D).property.2.1
  rw [(outputRows D).property.2.2,Finset.card_image_of_injective _ Nat.succ_injective] at bd
  exact ⟨thin_of_last D.property.1 D.property.2,(Nat.add_sub_of_le bd).symm⟩

theorem reverse_vector (Y : Tableau B) :
    (backwards V D Y : ℂ) = ∑ R : Source .horizontal K B, (before V R Y : ℂ) *
      (exterior (reverse_parameters D).1 (reverse_parameters D).2)ᴴ R D := by
  rw [backwards_expansion,factorization (reverse_parameters D).1 (reverse_parameters D).2]

end Fourier.DiagramWindow.Ribbon
