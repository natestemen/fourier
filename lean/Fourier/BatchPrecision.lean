import Fourier.FmmGate
import Fourier.PaddedSector

/-!
# Guard precision for the physical lane alphabet

Every launch samples d+1 partner bits, then rotates its acceptance
flag. The two extra guard bits below pay for all d+2 rotations, even
in the one-mode case. They are internal to the particle implementation.
The exterior code and the caller's tolerance are unchanged.
-/

noncomputable section
namespace Fourier.FiniteExterior.Plan
open Layout Hybrid
variable (a : Plan)

def guarded : Plan := { a with r := a.r+2 }

theorem guard_depth : a.guarded.D ≤ 2*a.D := by
  simp only [guarded,D]
  omega

theorem guard_bits : a.guarded.b = a.b+2 := by
  have ho : 1 ≤ a.J := by unfold J; exact Nat.two_pow_pos _
  have c : 272 ≤ a.C := by
    have t : 34 ≤ 8*a.rounds+2 := by unfold rounds; omega
    have low := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul_left 8 a.positive)
      (show 1 ≤ a.d+1 by omega)) t
    unfold C
    omega
  have h : 8 ≤ ceilLog (2*a.C) := by
    by_contra! sm
    have : 2*a.C ≤ 2^7 := ceilLog_le_iff.mp (by omega)
    omega
  change max 8 (a.r+2+ceilLog (2*a.C)) = max 8 (a.r+ceilLog (2*a.C))+2
  omega

theorem guard_turns : a.s+2 ≤ a.guarded.s := by
  have e : a.S ≤ a.guarded.S := by
    change a.K*(a.b+1)*(a.launches*(a.d+1)+2*a.f) ≤
      a.K*(a.guarded.b+1)*(a.launches*(a.d+1)+2*a.f)
    rw [guard_bits]
    gcongr
    omega
  have t : ceilLog (2*a.S) ≤ ceilLog (2*a.guarded.S) :=
    ceilLog_le_iff.mpr ((Nat.mul_le_mul_left 2 e).trans (ceilLog_cover _))
  change a.r + ceilLog (2*a.S) + 2 ≤ a.r + 2 + ceilLog (2*a.guarded.S)
  omega

theorem guard_unit : 4*a.guarded.u = a.u := by
  rw [u,guard_bits,u,tol,tol,pow_add]
  ring

theorem guard_synth : 4*a.guarded.δ ≤ a.δ := by
  have e : (2:ℝ)^(a.s+2) ≤ 2^a.guarded.s :=
    pow_le_pow_right₀ (by norm_num) a.guard_turns
  rw [pow_add] at e
  unfold δ tol
  rw [← mul_div_assoc,div_le_div_iff₀ (by positivity) (by positivity)]
  linarith only [e]

theorem guarded_level :
    2 * Fmm.Gate.allowance a.guarded ≤
      8*a.u + ((a.b:ℝ)+1)*a.δ := by
  have b : 1 ≤ a.b := by unfold b; omega
  have le : (a.guarded.b:ℝ)+1 ≤ 2*((a.b:ℝ)+1) := by
    rw [guard_bits,Nat.cast_add]
    have t : (1:ℝ) ≤ a.b := by exact_mod_cast b
    norm_num
    linarith
  have l := mul_le_mul_of_nonneg_right le (show 0 ≤ a.guarded.δ from tol_nonneg _)
  have m := mul_le_mul_of_nonneg_left a.guard_synth (show 0 ≤ (a.b:ℝ)+1 by positivity)
  unfold Fmm.Gate.allowance
  linarith only [l,m,a.guard_unit,show 0 ≤ a.u from tol_nonneg _]

theorem guarded_walk :
    (a.launches:ℝ)*((a.d:ℝ)+2)*(a.K*Fmm.Gate.allowance a.guarded) ≤
      a.K*a.particleError + a.S*a.δ := by
  have b : 0 ≤ Fmm.Gate.allowance a.guarded := by
    unfold Fmm.Gate.allowance u δ tol
    positivity
  have count : (a.d:ℝ)+2 ≤ ((a.d:ℝ)+1)*2 := by linarith [Nat.cast_nonneg (α := ℝ) a.d]
  have t : ((a.d:ℝ)+2)*Fmm.Gate.allowance a.guarded ≤
      ((a.d:ℝ)+1)*(8*a.u+((a.b:ℝ)+1)*a.δ) := (mul_le_mul_of_nonneg_right count b).trans
    (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left a.guarded_level (by positivity))
  have r : (a.launches:ℝ) ≤ 8*(a.rounds:ℝ)+2 := by
    exact_mod_cast (show a.launches ≤ 8*a.rounds+2 by unfold launches; omega)
  have p := mul_le_mul_of_nonneg_left t (show 0 ≤ (a.K:ℝ)*a.launches by positivity)
  have q := mul_le_mul_of_nonneg_right r
    (show 0 ≤ (a.K:ℝ)*((a.d:ℝ)+1)*(8*a.u) by unfold u tol; positivity)
  have f : 0 ≤ (a.K:ℝ)*((a.b:ℝ)+1)*(2*a.f)*a.δ := by unfold δ tol; positivity
  unfold particleError launchError S
  push_cast
  linarith only [p,q,f]

end Fourier.FiniteExterior.Plan
