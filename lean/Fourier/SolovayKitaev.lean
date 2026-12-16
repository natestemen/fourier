import Fourier.ComputedRotation
import Fourier.Precision

/-!
# Calibrating a finite-precision Solovay–Kitaev routine

The external input to this file is `Routine`, **not** a declared
constant of that type. This is the one-qubit specialization of the
mathematical output guarantees used from D. van Melkebeek and T. Watson,
*Time-Space Efficient Simulations of Quantum Computations*, Theory of
Computing 8 (2012), Theorem 4.3, §§4.3.1 and 4.3.3, in particular
Algorithm 1 and Claim 4.12 on pp. 38–40.
https://theoryofcomputing.org/articles/v008a001/v008a001.pdf#page=26

The fixed alphabet is the inverse-closed one-wire Clifford+T alphabet.
Projective density already holds for H and T, by P. Boykin et al.,
*On Universal and Fault-Tolerant Quantum Computing*, §3.
https://arxiv.org/abs/quant-ph/9906054

We use only rational matrices of rotation form as finite target inputs.
The fixed algebraic gate approximations are internal to the routine.
The input precision is linear in the requested bit count (a power of
the requested tolerance). The theorem's reduction to SU(2) can require
a fixed shift in output precision. The level invariant below squares
the recurrence e' = c e^(3/2) and uses the normalization E = c² e.
The initial radius can be decreased to make E₀ ≤ 1/2. At positive
depth the previous normalized error exceeds the adjusted tolerance
by minimality of the chosen depth and c ≥ 1. Five subcalls emit gates,
while the first call with the output flag off contributes none.

The interface retains one function of finite data, not a new sequence
chosen separately for each real target. Its classical running time and
the construction of the external routine are not formalized here.
-/

namespace Fourier.CliffordT.Synthesis
open Rotation

/-- Uniform calibration parameters independent of the input unitary. -/
structure Calibration where
  cutoff : ℕ
  padding : ℕ
  inputFactor : ℕ
  base : ℕ

namespace Calibration

def requested (c : Calibration) (s : ℕ) := max c.cutoff (s+1)
def inputBits (c : Calibration) (p : ℕ) := c.inputFactor * (p+1)
def coefficient (c : Calibration) := max 1 (5 * c.base * (c.cutoff + c.padding + 1)^4)
def price (c : Calibration) (s : ℕ) := c.coefficient * (s+1)^4

theorem positive (c : Calibration) : 1 ≤ c.coefficient := le_max_left _ _

theorem requested_bound (c : Calibration) (s : ℕ) :
    c.requested s + c.padding ≤ (c.cutoff+c.padding+1)*(s+1) := by
  unfold requested
  rw [Nat.mul_succ]
  have : s ≤ (c.cutoff + c.padding + 1)*s := Nat.le_mul_of_pos_left _ (by omega)
  omega

theorem input_bound (c : Calibration) (s : ℕ) :
    c.inputBits (c.requested s) ≤ c.inputFactor * (c.cutoff+2) * (s+1) := by
  rw [inputBits,mul_assoc]
  apply Nat.mul_le_mul_left
  unfold requested
  rw [Nat.mul_succ]
  have : s ≤ (c.cutoff + 2)*s := Nat.le_mul_of_pos_left _ (by omega)
  omega

end Calibration

/-- Level radii after absorbing the constant in the improvement step. -/
structure Levels where
  E : ℕ → ℝ
  nonneg : ∀ j, 0 ≤ E j
  initial : E 0 ≤ 1/2
  improve : ∀ j, E (j+1)^2 ≤ E j^3

noncomputable section

namespace Levels

/-- Integer powers avoid rounding the real exponent log_{3/2}(5). -/
theorem decay (L : Levels) (j : ℕ) :
    L.E j ^ (2^j : ℕ) ≤ (1/2:ℝ) ^ (3^j : ℕ) := by
  induction j with
  | zero => simpa using L.initial
  | succ j ih =>
    rw [pow_succ 2 j,mul_comm _ 2,pow_mul,pow_succ 3 j,pow_mul]
    apply (pow_le_pow_left₀ (sq_nonneg _) (L.improve j) (2^j)).trans
    rw [← pow_mul,mul_comm 3,pow_mul]
    exact pow_le_pow_left₀ (pow_nonneg (L.nonneg _) _) ih _

theorem depth (L : Levels) {j p : ℕ} (h : tol p < L.E j) :
    3^j < p * 2^j := by
  have e := (pow_lt_pow_left₀ h (tol_nonneg _) (show (2:ℕ)^j ≠ 0 by positivity)).trans_le
    (L.decay j)
  rw [show tol p = (1/2:ℝ)^p by simp [tol],← pow_mul] at e
  exact lt_of_not_ge fun he => (not_le_of_gt e)
    (pow_le_pow_of_le_one (by norm_num) (by norm_num) he)

private theorem five (j : ℕ) : 5^j * (2^j)^4 ≤ (3^j)^4 := by
  rw [← pow_mul,mul_comm j 4,pow_mul,← mul_pow,← pow_mul,mul_comm j 4,pow_mul]
  exact Nat.pow_le_pow_left (by decide) _

/-- Explicit quartic word bound for the five output branches per level. -/
theorem price (L : Levels) (c : Calibration) {ℓ s : ℕ}
    (minimal : ℓ = 0 ∨ tol (c.requested s + c.padding) < L.E (ℓ-1)) :
    c.base * 5^ℓ ≤ c.price s := by
  have count : 5^ℓ ≤ 5 * (c.requested s + c.padding)^4 := by
    cases ℓ with
    | zero =>
      have hp : 1 ≤ c.requested s + c.padding := by unfold Calibration.requested; omega
      have := Nat.pow_le_pow_left hp 4
      simpa using (show 1 ≤ 5 * (c.requested s + c.padding)^4 by omega)
    | succ j =>
      have h := L.depth (minimal.resolve_left (Nat.succ_ne_zero _))
      have e := (five j).trans (Nat.pow_le_pow_left h.le 4)
      rw [mul_pow] at e
      rw [pow_succ',Nat.mul_le_mul_left_iff (by decide : 0 < 5)]
      exact Nat.le_of_mul_le_mul_right e (by positivity)
  calc
    _ ≤ c.base * (5 * ((c.cutoff+c.padding+1)*(s+1))^4) :=
      Nat.mul_le_mul_left _ (count.trans
        (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (c.requested_bound s) _)))
    _ = 5 * c.base * (c.cutoff+c.padding+1)^4 * (s+1)^4 := by ring
    _ ≤ c.price s := Nat.mul_le_mul_right _ (le_max_right _ _)

end Levels

/-- The finite matrix [[c,−s],[s,c]] represented by its two rationals.
It need not itself be unitary. -/
def matrix (cs : ℚ × ℚ) : Qubit →L[ℂ] Qubit :=
  (cs.1 : ℂ) • (1 : Qubit →L[ℂ] Qubit) + (cs.2 : ℂ) • op J

/-- The finite-precision output specification used from the published
algorithm. In particular the hypotheses do not postulate a quartic
bound or any rotation library indexed by angles. -/
structure Routine where
  cal : Calibration
  levels : Levels
  emit : ℕ → ℚ × ℚ → Circuit 1
  correct : ∀ (p : ℕ), cal.cutoff ≤ p → ∀ (cs : ℚ × ℚ) (U : Unitary 1),
    ‖op U - matrix cs‖ ≤ tol (cal.inputBits p) →
    ∃ ℓ, (ℓ = 0 ∨ tol (p + cal.padding) < levels.E (ℓ-1)) ∧
      (emit p cs).length ≤ cal.base * 5^ℓ ∧
      ∃ z : ℂ, ‖z‖ = 1 ∧ ‖op U - z • op (eval (emit p cs))‖ ≤ tol p

private theorem phase_swap {A B : Qubit →L[ℂ] Qubit} {z : ℂ} (hz : ‖z‖ = 1) :
    ‖B - z⁻¹ • A‖ = ‖A - z • B‖ := by
  have nz : z ≠ 0 := norm_ne_zero_iff.mp (by rw [hz]; norm_num)
  rw [norm_sub_rev,← show z⁻¹ • (A - z • B) = z⁻¹ • A - B by
    rw [smul_sub,smul_smul,inv_mul_cancel₀ nz,one_smul],norm_smul,norm_inv,hz,inv_one,one_mul]

theorem requested_tol (c : Calibration) (s : ℕ) : tol (c.requested s) ≤ tol s / 2 := by
  rw [tol,tol,div_div,← pow_succ]
  exact one_div_le_one_div_of_le (by positivity)
    (pow_le_pow_right₀ (by norm_num) (le_max_right _ _))

/-- A finite pair of coefficients within the requested input accuracy
suffices for the exact library interface used by the emitted circuit. -/
theorem Routine.certified (K : Routine) (s : ℕ) (a : ℝ) (cs : ℚ × ℚ)
    (near : ‖op (rot (a/2)) - matrix cs‖ ≤ tol (K.cal.inputBits (K.cal.requested s))) :
    Certified (K.emit (K.cal.requested s) cs) a (tol s/2) (K.cal.price s) := by
  obtain ⟨ℓ,hℓ,len,z,hz,err⟩ := K.correct (K.cal.requested s) (le_max_left _ _) cs _ near
  refine ⟨len.trans (K.levels.price K.cal hℓ),by unfold tol; positivity,
    z⁻¹,by rw [norm_inv,hz,inv_one],?_⟩
  rw [phase_swap hz]
  exact err.trans (requested_tol _ _)

end
end Fourier.CliffordT.Synthesis
