import Fourier.RibbonBasis
import Fourier.RibbonPermutation

/-!
# The exact exchange amplitude in a Young block

Specialize the open transfer to the unique star-free placement. The
matrix element is the geometric minor times the ratio of the two strip
normalizations. All branch phases come from the actual signed vectors
and the compressed tile. The outer diagrams are fixed and both
midpoints are free.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Strip Young Young.StripSeed Young.SignedInduction Young.PieriDetour
open InputStrip (Placement)

variable {m h k : ℕ} {s : Orientation} {K : Shape m} {B : Shape (m+k+h)}

abbrev Source (s : Orientation) (K : Shape m) (B : Shape (m+k+h)) :=
  Mid (dualSign s) s K B (m+h)
abbrev Target (s : Orientation) (K : Shape m) (B : Shape (m+k+h)) :=
  Mid s (dualSign s) K B (m+k)

variable (V : Tableau K) (R : Source s K B)

def before : Tableau B → ℝ := state rfl (Nat.add_right_comm m k h) V R

def after (S : Target s K B) : Tableau B → ℝ := state rfl rfl V S

def scaled (s : Orientation) (h : ℕ) (K R S B : YoungDiagram) : ℂ :=
  ((normalization K S / normalization R B : ℝ) : ℂ) *
    OpenCell.coefficient s h K R S B

private theorem source_sum (Y : Tableau B) :
    (∑ W : Tableau R.val, entry s W Y (exchange m h k) * vector R.property.1 rfl V W) =
      normalization R.val.val B.val *
        ((representation _).rep B (exchange m h k) *ᵥ before V R) Y := by
  simp only [entry_valid (κ := R.val) (ν := B) R.property.2 (Nat.add_right_comm m k h),
    SignedInduction.column,Pi.smul_apply,smul_eq_mul,Matrix.mulVec,dotProduct,before,state]
  simp only [Finset.sum_mul,Finset.mul_sum,mul_assoc]
  rw [Finset.sum_comm]

private theorem identity_entry {S : Shape (m+k)} (T : Tableau S) :
    entry s V T 1 = normalization K.val S.val * OpenCell.suffix s V T := by
  by_cases v : Valid s K.val S.val
  · rw [entry_valid v rfl,OpenCell.suffix_valid v,SignedInduction.column,(representation _).one,Matrix.one_mulVec]
    rfl
  · rw [entry,dif_neg v,OpenCell.suffix,dif_neg v,mul_zero]

theorem exchange_at {S : Shape (m+k)} (T : Tableau S) (Y : Tableau B) (pre : Extends T Y) :
    (((representation _).rep B (exchange m h k) *ᵥ before V R) Y : ℂ) =
      ((OpenCell.suffix (dualSign s) T Y * OpenCell.suffix s V T : ℝ) : ℂ) *
        scaled s h K.val R.val.val S.val B.val := by
  have he := OpenCell.sum_cell (Nat.le_add_right m k) (show m+h = m+h from rfl)
    R.property.1 V T 1 Y pre
  rw [Fintype.sum_eq_single (Placement.plain (k := h)) (by
    intro p hp
    cases p
    contradiction)] at he
  simp only [Placement.weight,one_mul,← Complex.ofReal_mul,← Complex.ofReal_sum] at he
  rw [identity_entry V T] at he
  change ((∑ W : Tableau R.val, entry s W Y (exchange m h k) * vector R.property.1 rfl V W : ℝ) : ℂ)
    = _ at he
  rw [source_sum,Complex.ofReal_mul,Complex.ofReal_mul] at he
  have nz : (normalization R.val.val B.val : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (normalization_pos R.property.2.le).ne'
  apply mul_left_cancel₀ nz
  rw [he,scaled,Complex.ofReal_mul,Complex.ofReal_div]
  field_simp

theorem transfer_at (S : Target s K B) (T : Tableau S.val)
    (Y : Tableau B) (pre : Extends T Y) :
    (((representation _).rep B (exchange m h k) *ᵥ before V R) Y : ℂ) =
      (after V S Y : ℂ) * scaled s h K.val R.val.val S.val.val B.val := by
  rw [exchange_at V R T Y pre, OpenCell.suffix_valid S.property.1,
    OpenCell.suffix_valid S.property.2, after, state_at _ _ _ _ T Y pre]

end Fourier.DiagramWindow.Ribbon
