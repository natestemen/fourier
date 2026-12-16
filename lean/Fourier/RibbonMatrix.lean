import Fourier.RibbonExchange

/-!
# The complete mixed exchange matrix

Its entries are the real Young overlaps, identified with the signed
and normalized geometric minors. The expansion below is a full vector
identity, including all forbidden midpoints of the emitted tableau.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Strip Young Young.StripSeed Young.SignedInduction

variable {m h k : ℕ} {s : Orientation} {K : Shape m} {B : Shape (m+k+h)}

def matrix (s : Orientation) (K : Shape m) (B : Shape (m+k+h)) :
    Matrix (Target s K B) (Source s K B) ℂ :=
  Matrix.of fun S R => scaled s h K.val R.val.val S.val.val B.val

variable (V : Tableau K) (R : Source s K B) (S : Target s K B)

theorem before_orthogonal (R' : Source s K B) :
    before V R ⬝ᵥ before V R' = if R = R' then 1 else 0 :=
  orthonormal rfl (Nat.add_right_comm m k h) V R R'

theorem after_orthogonal (S' : Target s K B) :
    after V S ⬝ᵥ after V S' = if S = S' then 1 else 0 := orthonormal rfl rfl V S S'

theorem after_support (Y : Tableau B) (nz : after V S Y ≠ 0) :
    ∃ T : Tableau S.val, Extends T Y := by
  obtain ⟨T,_,ht⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  exact ⟨T,vector_prefix S.property.2 rfl T Y (left_ne_zero_of_mul ht)⟩

def moved := (representation _).rep B (exchange m h k) *ᵥ before V R

theorem overlap :
    ((after V S ⬝ᵥ moved V R : ℝ) : ℂ) = matrix s K B S R := by
  have term (Y : Tableau B) : ((after V S Y * moved V R Y : ℝ) : ℂ) =
      ((after V S Y ^ 2 : ℝ) : ℂ) * matrix s K B S R := by
    by_cases z : after V S Y = 0
    · simp [z]
    obtain ⟨T,pre⟩ := after_support V S Y z
    rw [Complex.ofReal_mul,moved,transfer_at V R S T Y pre,
      Complex.ofReal_pow,sq,mul_assoc]
    rfl
  have norm : ∑ Y, after V S Y ^ 2 = 1 := state_norm rfl rfl V S
  rw [dotProduct,Complex.ofReal_sum]
  simp_rw [term]
  rw [← Finset.sum_mul,← Complex.ofReal_sum,norm,Complex.ofReal_one,one_mul]

theorem moved_support (Y : Tableau B) (nz : moved V R Y ≠ 0) :
    ∃ S : Target s K B, ∃ T : Tableau S.val, Extends T Y := by
  let U := take Y (Nat.le_add_right (m+k) h)
  have pre : Extends U.2 Y := take_extends _ _
  have he := exchange_at V R U.2 Y pre
  have right : ((OpenCell.suffix (dualSign s) U.2 Y * OpenCell.suffix s V U.2 : ℝ) : ℂ) ≠ 0 :=
    left_ne_zero_of_mul (he ▸ (show (moved V R Y : ℂ) ≠ 0 from Complex.ofReal_ne_zero.mpr nz))
  have hs : Valid s K.val U.1.val := by
    by_contra bad
    simp [OpenCell.suffix,bad] at right
  have ht : Valid (dualSign s) U.1.val B.val := by
    by_contra bad
    simp [OpenCell.suffix,bad] at right
  exact ⟨⟨U.1,hs,ht⟩,U.2,pre⟩

theorem expansion (Y : Tableau B) :
    (moved V R Y : ℂ) = ∑ S : Target s K B, (after V S Y : ℂ) * matrix s K B S R := by
  by_cases good : ∃ S : Target s K B, ∃ T : Tableau S.val, Extends T Y
  · obtain ⟨S,T,pre⟩ := good
    rw [Fintype.sum_eq_single S (by
      intro J ne
      have hz : after V J Y = 0 := by
        by_contra nz
        have eq := midpoint rfl rfl V J Y nz
        rw [take_eq Y _ T pre] at eq
        exact ne (Subtype.ext eq.symm)
      rw [hz,Complex.ofReal_zero,zero_mul])]
    exact transfer_at V R S T Y pre
  · have z : moved V R Y = 0 := Classical.byContradiction fun nz => good (moved_support V R Y nz)
    rw [z,Complex.ofReal_zero]
    symm
    apply Finset.sum_eq_zero
    intro S _
    have hz : after V S Y = 0 := Classical.byContradiction fun nz => good ⟨S,after_support V S Y nz⟩
    rw [hz,Complex.ofReal_zero,zero_mul]

end Fourier.DiagramWindow.Ribbon
