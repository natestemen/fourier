import Fourier.CordicSeries

/-!
# Executable public CORDIC coefficients

At stage zero the exact scaled increment is S/2. Later stages use g+10
terms of each rational series and round the resulting rational quotient
to a nonnegative integer. All constants depend solely on public widths.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real

def scaledQuotient (g : ℕ) : ℕ → ℚ
  | 0 => 2^g/2
  | i+1 => 2*2^g * arc (1/2^(i+1)) (g+10) / machin (g+10)

def coefficient (g i : ℕ) : ℕ := ⌊scaledQuotient g i + 1/2⌋₊

private theorem quotient_accuracy {S a p α : ℝ} (hs : 1 ≤ S)
    (hα : 0 ≤ α) (hα' : α ≤ 1)
    (ha : |a - α| ≤ 1/(S*1024)) (hp : |p-π| ≤ 20/(S*1024)) :
    |(2*S*a/p)*(π/(2*S)) - α| ≤ π/(2*S)/2 := by
  have hs' : 0 < S := by linarith
  have ep := hp
  rw [le_div_iff₀ (by positivity)] at ha hp
  have pp : 1 ≤ p := by
    have h : (20:ℝ)/(S*1024) ≤ 1 := by rw [div_le_iff₀ (by positivity)]; linarith
    linarith [two_le_pi,(abs_le.mp ep).1]
  have pp' : 0 < p := by linarith
  have err : |a*π-α*p| ≤ |a-α| * 4 + |p-π| := by
    rw [show a*π-α*p = (a-α)*π - α*(p-π) by ring]
    apply (abs_sub _ _).trans
    rw [abs_mul,abs_mul,abs_of_nonneg hα,abs_of_pos pi_pos]
    exact add_le_add (mul_le_mul_of_nonneg_left pi_upper (abs_nonneg _))
      (mul_le_of_le_one_left (abs_nonneg _) hα')
  have e : (2*S*a/p)*(π/(2*S)) - α = (a*π-α*p)/p := by field_simp
  rw [e,abs_div,abs_of_pos pp',div_le_iff₀ pp']
  apply err.trans
  rw [show π/(2*S)/2*p = π*p/(4*S) by ring,le_div_iff₀ (by positivity)]
  linarith [mul_le_mul two_le_pi pp (by norm_num : (0:ℝ) ≤ 1) pi_pos.le]

theorem scaled_accurate (g i : ℕ) :
    |(scaledQuotient g i:ℝ)*(π/(2*2^g)) - alpha i| ≤ π/(2*2^g)/2 := by
  cases i with
  | zero =>
    rw [scaledQuotient,alpha_zero]
    push_cast
    rw [show (2:ℝ)^g/2*(π/(2*2^g)) = π/4 by field_simp; norm_num,sub_self,abs_zero]
    positivity
  | succ i =>
    have h : (1:ℚ)/2^(i+1) ≤ 1/2 := by
      rw [pow_succ,div_le_div_iff₀ (by positivity) (by positivity)]
      have : (1:ℚ) ≤ 2^i := one_le_pow₀ (by norm_num)
      linarith
    have ha := arc_error (1/2^(i+1)) (by positivity) h (g+10)
    have hp := machin_error (g+10)
    rw [pow_add (2:ℝ) g 10,show (2:ℝ)^10 = 1024 by norm_num] at ha hp
    have he : ((1/2^(i+1):ℚ):ℝ) = slope (i+1) := by unfold slope; push_cast; rfl
    rw [he] at ha
    rw [scaledQuotient,Rat.cast_div,Rat.cast_mul,Rat.cast_mul,Rat.cast_pow,Rat.cast_ofNat]
    exact quotient_accuracy (one_le_pow₀ (by norm_num)) (alpha_pos _).le
      ((alpha_le _).trans (slope_le _)) ha hp

private theorem round_nearest (q : ℚ) (f α : ℝ) (hf : 0 < f) (ha : 0 ≤ α)
    (e : |(q:ℝ)*f - α| ≤ f/2) : |(⌊q + 1/2⌋₊:ℝ)*f - α| ≤ f := by
  rw [abs_le] at e
  have hqr : (0:ℝ) ≤ (q:ℝ)+1/2 := by
    apply nonneg_of_mul_nonneg_left _ hf
    linarith
  have hq : (0:ℚ) ≤ q + 1/2 := by
    apply (Rat.cast_le (K := ℝ)).mp
    push_cast
    exact hqr
  have hl : ((⌊q+1/2⌋₊:ℕ):ℝ) ≤ ((q + 1/2:ℚ):ℝ) := by
    exact_mod_cast Nat.floor_le hq
  have hh : ((q + 1/2:ℚ):ℝ) < ((⌊q + 1/2⌋₊:ℕ):ℝ) + 1 := by
    exact_mod_cast Nat.lt_floor_add_one (q + 1/2)
  push_cast at hl hh
  rw [abs_le]
  constructor <;> linarith [mul_le_mul_of_nonneg_right hl hf.le,
    mul_le_mul_of_nonneg_right hh.le hf.le]

theorem coefficient_accurate (g : ℕ) : Accurate (2^g) (coefficient g) := by
  intro i
  exact round_nearest _ _ _ (by positivity) (alpha_pos i).le (scaled_accurate g i)

theorem coefficient_envelope (g : ℕ) : Envelope g (coefficient g) :=
  accurate_envelope (coefficient_accurate g)

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
