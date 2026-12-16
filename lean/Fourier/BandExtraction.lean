import Fourier.BandAction
import Fourier.Canonical

/-!
# Fourier extraction on a translated band

The input and residual output are coordinates of the full ambient
tableau. No decomposition into abstract carrier copies is assumed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Band
open Young

variable {n m : ℕ} {μ : Shape n} {ν : Shape m} (B : Band μ ν)

/-- Amplitude after a uniform permutation, the controlled ambient action
and the full two-index subgroup Fourier transform. T is the local input
index and U is the residual ambient coordinate. -/
def extraction (T : Tableau μ) (U : Tableau ν) : Label n → ℂ :=
  fourier n fun g =>
    (((Real.sqrt (n.factorial : ℝ))⁻¹ : ℝ) : ℂ) *
      ((representation m).rep ν (B.embed g) U (B.fill T) : ℂ)

theorem extraction_entry (T S : Tableau μ) (κ : Shape n) (P Q : Tableau κ) :
    B.extraction T (B.fill S) ⟨κ,P,Q⟩ =
      (Carrier.entry (coefficients n) κ P Q μ S T : ℂ) := by
  rw [extraction, fourier_apply, Carrier.entry]
  have card : Fintype.card (GroupN n) = n.factorial := by simp [GroupN, Fintype.card_perm]
  rw [card, Complex.ofReal_mul, Complex.ofReal_sum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  rw [B.entry, ← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_mul]
  have h (a b x y : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
      Real.sqrt (a/b) * x * ((Real.sqrt b)⁻¹ * y) = Real.sqrt a / b * (x*y) := by
    rw [Real.sqrt_div ha, show Real.sqrt a / b = Real.sqrt a / (Real.sqrt b)^2 by
      rw [Real.sq_sqrt hb], div_eq_mul_inv, div_eq_mul_inv, ← inv_pow]
    ring
  exact congrArg Complex.ofReal (h _ _ _ _ (by positivity) (by positivity))

theorem extraction_inside (T S P Q : Tableau μ) :
    B.extraction T (B.fill S) ⟨μ,P,Q⟩ =
      if P = S ∧ Q = T then (Carrier.factor (Tableau (n := n)) μ : ℂ) else 0 := by
  rw [B.extraction_entry, Carrier.entry_same]
  split <;> simp

theorem extraction_other (T S : Tableau μ) {κ : Shape n} (h : κ ≠ μ) (P Q : Tableau κ) :
    B.extraction T (B.fill S) ⟨κ,P,Q⟩ = 0 := by
  rw [B.extraction_entry, Carrier.entry, (coefficients n).other κ μ h, mul_zero,
    Complex.ofReal_zero]

theorem extraction_outside (T : Tableau μ) (U : Tableau ν) (h : U ∉ Set.range B.fill) :
    B.extraction T U = 0 := by
  simp [extraction, fun g => B.outside_zero g T U h]
  rfl

end Fourier.Contents.Band
