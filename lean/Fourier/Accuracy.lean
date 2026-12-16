import Fourier.Rates

/-!
# The error parameter in the finite-gate theorem

The public compiler receives a natural number of precision bits. This
file connects that interface to an arbitrary positive real target error.
-/

noncomputable section
namespace Fourier

/-- Nonnegative ceiling of the base-two logarithm of the reciprocal. -/
def bits (ε : ℝ) : ℕ := ⌈Real.log (1 / ε) / Real.log 2⌉₊

theorem bits_le_iff {ε : ℝ} (hε : 0 < ε) (p : ℕ) :
    bits ε ≤ p ↔ tol p ≤ ε := by
  have htwo : 0 < Real.log 2 := Real.log_pos (by norm_num)
  unfold bits tol
  rw [Nat.ceil_le, div_le_iff₀ htwo, ← Real.log_pow,
    Real.log_le_log_iff (by positivity) (by positivity),
    div_le_iff₀ hε, div_le_iff₀ (by positivity), mul_comm]

theorem bits_sufficient {ε : ℝ} (hε : 0 < ε) : tol (bits ε) ≤ ε :=
  (bits_le_iff hε _).mp le_rfl

/-- The finite-size version with p determined by ε. The emitted operations,
their local bills and their promise guarantees are still hypotheses. -/
theorem batched_accuracy {E : Type*} [NormedAddCommGroup E] {n peak : ℕ}
    {A B ε : ℝ} {price : Hybrid.Step E → ℕ} {groups : List (List (Hybrid.Step E))}
    {ss : List (Hybrid.Step E)} (hA : 0 ≤ A) (hB : 0 ≤ B) (hε : 0 < ε)
    (bills : Billed n (bits ε) A B price [⟨.grid, n⟩] groups [] ss peak) :
    Guarantee n (bits ε) groups.length (gateConstant A) (spaceConstant B) price ss peak ε :=
  batched_bound hA hB (bits_sufficient hε) bills

end Fourier
