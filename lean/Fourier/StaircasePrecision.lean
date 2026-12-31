import Fourier.Accuracy

/-!
# Precision for the recursion in Theorem 1.1

There are at most 16000 n^(3/2) positive-width invocations. The
rounding tests use only integers. The local number of slots can vary
from call to call and includes masked operations.
-/

namespace Fourier.Staircase
open Layout

def callLog (n : ℕ) := (ceilLog (n^3) + 1) / 2
def callBits (n p : ℕ) := p + 15 + callLog n
def localBits (n p r : ℕ) := callBits n p + ceilLog r

theorem callLog_le_iff {n k : ℕ} : callLog n ≤ k ↔ n^3 ≤ 2^(2*k) := by
  rw [← ceilLog_le_iff]
  unfold callLog
  omega

theorem call_cover (n : ℕ) : (n : ℝ)^(3/2 : ℝ) ≤ 2^callLog n := by
  have h : (n : ℝ)^3 ≤ 2^(2*callLog n) := by
    exact_mod_cast (callLog_le_iff (n := n)).mp le_rfl
  apply le_of_sq_le_sq _ (by positivity)
  rw [← Real.rpow_mul_natCast (Nat.cast_nonneg n),
      show (3/2:ℝ) * ((2:ℕ):ℝ) = 3 by norm_num,
      ← pow_mul, Nat.mul_comm (callLog n)]
  simpa using h

theorem local_sum (n p r : ℕ) : (r : ℝ) * tol (localBits n p r) ≤ tol (callBits n p) := by
  have hr : (r : ℝ) ≤ 2^ceilLog r := by exact_mod_cast ceilLog_cover r
  refine (mul_le_mul_of_nonneg_right hr (tol_nonneg _)).trans ?_
  unfold localBits tol
  rw [pow_add, mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

theorem global_sum (n p : ℕ) :
    16000 * (n : ℝ)^(3/2 : ℝ) * tol (callBits n p) ≤ tol p / 2 := by
  have h : 16000 * (n : ℝ)^(3/2 : ℝ) ≤ 2^14 * (2:ℝ)^callLog n :=
    mul_le_mul (by norm_num) (call_cover n) (by positivity) (by positivity)
  refine (mul_le_mul_of_nonneg_right h (tol_nonneg _)).trans ?_
  unfold callBits tol
  rw [pow_add, pow_add, mul_one_div, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

theorem localBits_le {n p r j : ℕ} (hr : r ≤ (n+1)^j) :
    sizeBits n + localBits n p r ≤ (j + 11) * (sizeBits n + p) := by
  have cover := ceilLog_cover (n+1)
  have hc : callLog n ≤ 2 * ceilLog (n+1) := by
    apply callLog_le_iff.mpr
    refine (Nat.pow_le_pow_left ((Nat.le_succ n).trans cover) 3).trans ?_
    rw [← Nat.pow_mul]
    exact Nat.pow_le_pow_of_le (by decide) (by omega)
  have hs : ceilLog r ≤ ceilLog (n+1) * j := by
    apply ceilLog_le_iff.mpr
    rw [Nat.pow_mul]
    exact hr.trans (Nat.pow_le_pow_left cover j)
  unfold sizeBits localBits callBits
  rw [Nat.add_mul, Nat.mul_add j, Nat.mul_add j, Nat.mul_comm j (ceilLog _)]
  omega

end Fourier.Staircase
