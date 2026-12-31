import Fourier.StaircaseSwitchTape
import Fourier.StaircasePrecision

/-! Explicit gate and clean scratch bounds per controlled adjacent switch. -/

namespace Fourier.Staircase.Switch.Pair
open CliffordT Boolean.Arithmetic.Cordic Synthesis Wires

variable {n w : ℕ} (a : Pair n w) (K : Routine) (t : ℕ)

/-- All temporary storage including the order bit. -/
theorem scratch_bound (w t : ℕ) : tape w t + 1 ≤ 2136*(w+t+4)^2 := by
  have cut : k₄ w ≤ 35*(w+t+4)^2 :=
    (square_size w).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))
  have h := tape_bound (k₄ w) (w+1) (angleBits t)
  rw [show w+1+angleBits t+1 = w+t+4 by unfold angleBits; omega] at h
  have pos : 0 < (w+t+4)^2 := by positivity
  unfold tape
  omega

theorem gate_bound :
    (a.circuit K t).length ≤ (67000 + K.slotCoefficient)*(w+t+4)^5 := by
  apply (a.cost K t).trans
  have cut : k₄ w ≤ 35*(w+t+4)^2 :=
    (square_size w).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))
  have ord : 2*(30*k₃ w + 1 + 17*(w+w)) + 3 ≤ 1200*(w+t+4)^2 := by
    unfold k₃ k₂ k₁
    have : w+t+4 ≤ (w+t+4)^2 := le_self_pow₀ (by omega) (by decide)
    omega
  have up : (w+t+4)^2 ≤ (w+t+4)^5 :=
    Nat.pow_le_pow_right (by omega) (by decide)
  have syn := Nat.mul_le_mul_left K.slotCoefficient
    (Nat.pow_le_pow_left (by omega : t+1 ≤ w+t+4) 5)
  rw [gates,show w+1+angleBits t+1 = w+t+4 by unfold angleBits; omega,Nat.add_mul]
  omega

/-- Substitute the actual slot precision, with a polynomial bound on
the number of padded slots and a public coordinate width. -/
theorem local_rates {b p r j : ℕ} (hr : r ≤ (b+1)^j) (hw : w ≤ sizeBits b + 1) :
    let t := localBits b p r
    let D := sizeBits b + p
    (a.circuit K t).length ≤ (67000 + K.slotCoefficient)*(j+14)^5*D^5 ∧
      tape w t + 1 ≤ 2136*(j+14)^2*D^2 := by
  let D := sizeBits b + p
  have D2 : 2 ≤ D := by unfold D sizeBits; omega
  have cap : w+localBits b p r+4 ≤ (j+14)*D := by
    have h : sizeBits b + localBits b p r ≤ (j+11)*D := localBits_le hr
    rw [show j+14 = j+11+3 by omega,Nat.add_mul]
    omega
  refine ⟨(a.gate_bound K _).trans ?_,(scratch_bound _ _).trans ?_⟩
  · rw [Nat.mul_assoc,← Nat.mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left cap _)
  · rw [Nat.mul_assoc,← Nat.mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left cap _)

end Fourier.Staircase.Switch.Pair
