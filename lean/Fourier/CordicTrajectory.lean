import Fourier.ProbabilityProgram
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Comparison with the real trajectory using the computed signs

A complex multiplication represents each ideal shear. It has norm
equal to its scalar gain. Integer arithmetic contributes a vector of
norm at most two per step. Factoring out the gains bounds the discrepancy
without assuming that any sign test agrees with the ideal trajectory.
-/

noncomputable section

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real

def slope (i : ℕ) : ℝ := 1 / 2^i
def alpha (i : ℕ) := arctan (slope i)
def gain (i : ℕ) := √(1+(slope i)^2)

theorem slope_pos (i : ℕ) : 0 < slope i := by unfold slope; positivity

theorem slope_le (i : ℕ) : slope i ≤ 1 := by
  rw [slope,div_le_iff₀ (by positivity),one_mul]
  exact one_le_pow₀ (by norm_num)

theorem alpha_pos (i : ℕ) : 0 < alpha i := arctan_pos.mpr (slope_pos i)

theorem alpha_le (i : ℕ) : alpha i ≤ slope i := by
  simpa [alpha] using le_tan (alpha_pos i).le (arctan_lt_pi_div_two (slope i))

theorem alpha_zero : alpha 0 = π/4 := by simp [alpha,slope]

theorem pi_upper : π ≤ 4 := by
  have := alpha_le 0
  rw [alpha_zero,slope] at this
  norm_num at this
  linarith

theorem alpha_quarter (i : ℕ) : alpha i ≤ π/4 :=
  (arctan_mono (slope_le _)).trans_eq arctan_one

theorem alpha_double (i : ℕ) : alpha i ≤ 2*alpha (i+1) := by
  have h : 2*slope (i+1) = slope i := by
    rw [slope,slope,pow_succ]
    ring
  have h0 := slope_pos (i+1)
  have h1 : slope (i+1) < 1 := by linarith [slope_le i]
  rw [alpha,alpha,two_mul_arctan (by linarith : -1 < slope (i+1)) h1]
  apply arctan_mono
  rw [h,le_div_iff₀ (by nlinarith : 0 < 1 - slope (i+1)^2)]
  nlinarith [mul_nonneg (slope_pos i).le (sq_nonneg (slope (i+1)))]

theorem gain_ge (i : ℕ) : 1 ≤ gain i := by
  rw [gain,Real.le_sqrt (by norm_num) (by positivity)]
  nlinarith [sq_nonneg (slope i)]

def offset (v : Point) (i : ℕ) := if v.y < 0 then alpha i else -alpha i

def residual (v : Point) (c : ℕ → ℤ) (θ : ℝ) : ℕ → ℝ
  | 0 => θ
  | i+1 => residual v c θ i + offset (run v c i) i

def growth : ℕ → ℝ
  | 0 => 1
  | i+1 => growth i * gain i

theorem growth_ge (i : ℕ) : 1 ≤ growth i := by
  induction i with
  | zero => exact le_rfl
  | succ i ih => exact one_le_mul_of_one_le_of_one_le ih (gain_ge i)

def phase (s θ : ℝ) : ℂ := s * Complex.exp ((θ:ℂ)*Complex.I)

theorem phase_im (s θ : ℝ) : (phase s θ).im = s * sin θ := by
  simp [phase,Complex.exp_mul_I,← Complex.ofReal_cos,← Complex.ofReal_sin]

theorem phase_re (s θ : ℝ) : (phase s θ).re = s * cos θ := by
  simp [phase,Complex.exp_mul_I,← Complex.ofReal_cos,← Complex.ofReal_sin]

theorem phase_mul (r s a b : ℝ) : phase r a * phase s b = phase (r*s) (a+b) := by
  simp only [phase,Complex.ofReal_mul,Complex.ofReal_add,add_mul,Complex.exp_add]
  ring

theorem phase_norm (s θ : ℝ) (h : 0 ≤ s) : ‖phase s θ‖ = s := by
  rw [phase,norm_mul,Complex.norm_exp_ofReal_mul_I,Complex.norm_real,Real.norm_eq_abs,
    abs_of_nonneg h,mul_one]

def coord (v : Point) : ℂ := (v.x : ℂ) + (v.y : ℂ)*Complex.I

@[simp] theorem coord_re (v : Point) : (coord v).re = v.x := by simp [coord]
@[simp] theorem coord_im (v : Point) : (coord v).im = v.y := by simp [coord]

theorem phase_gain_re (v : Point) (i : ℕ) : (phase (gain i) (offset v i)).re = 1 := by
  have h : 0 < gain i := by linarith [gain_ge i]
  rw [phase_re,offset]
  split <;> simp only [Real.cos_neg,alpha,cos_arctan]
  all_goals
    change gain i * (1 / gain i) = 1
    field_simp

theorem phase_gain_im (v : Point) (i : ℕ) :
    (phase (gain i) (offset v i)).im = if v.y < 0 then slope i else -slope i := by
  have h : 0 < gain i := by linarith [gain_ge i]
  rw [phase_im,offset]
  split <;> simp only [Real.sin_neg,alpha,sin_arctan]
  · change gain i * (slope i / gain i) = slope i
    field_simp
  · change gain i * -(slope i / gain i) = -slope i
    field_simp

theorem norm_two {z : ℂ} (hre : |z.re| ≤ 1) (him : |z.im| ≤ 1) : ‖z‖ ≤ 2 := by
  calc
    ‖z‖ = ‖(z.re:ℂ) + (z.im:ℂ)*Complex.I‖ := by rw [Complex.re_add_im]
    _ ≤ ‖(z.re:ℂ)‖ + ‖(z.im:ℂ)*Complex.I‖ := norm_add_le _ _
    _ ≤ 2 := by
      rw [norm_mul,Complex.norm_I,Complex.norm_real,Complex.norm_real,
        Real.norm_eq_abs,Real.norm_eq_abs]
      linarith

theorem floor_discrepancy (z : ℤ) (i : ℕ) :
    0 ≤ (z:ℝ)*slope i - ((z / 2^i : ℤ):ℝ) ∧
    (z:ℝ)*slope i - ((z / 2^i : ℤ):ℝ) ≤ 1 := by
  have hp : 0 < (2:ℤ)^i := by positivity
  have e := Int.emod_add_mul_ediv z ((2:ℤ)^i)
  have lo := Int.emod_nonneg z hp.ne'
  have hi := Int.emod_lt_of_pos z hp
  have hlo : (2:ℝ)^i * ((z / 2^i : ℤ):ℝ) ≤ z := by
    exact_mod_cast (show (2:ℤ)^i * (z / 2^i) ≤ z by omega)
  have hhi : (z:ℝ) ≤ (2:ℝ)^i * ((z / 2^i : ℤ):ℝ) + (2:ℝ)^i := by
    exact_mod_cast (show z ≤ (2:ℤ)^i * (z / 2^i) + 2^i by omega)
  rw [slope,← mul_div_assoc,mul_one,sub_nonneg,le_div_iff₀ (by positivity),sub_le_iff_le_add,
    div_le_iff₀ (by positivity)]
  constructor <;> linarith

theorem local_error (v : Point) (i : ℕ) (c : ℤ) :
    ‖coord (advance v i c) - coord v * phase (gain i) (offset v i)‖ ≤ 2 := by
  obtain ⟨xl,xh⟩ := floor_discrepancy v.x i
  obtain ⟨yl,yh⟩ := floor_discrepancy v.y i
  apply norm_two
  · rw [Complex.sub_re,Complex.mul_re,phase_gain_re,phase_gain_im,coord_re,coord_re,coord_im,advance]
    split <;> simp only [Int.cast_add,Int.cast_sub,abs_le] <;> constructor <;> linarith
  · rw [Complex.sub_im,Complex.mul_im,phase_gain_re,phase_gain_im,coord_im,coord_im,coord_re,advance]
    split <;> simp only [Int.cast_add,Int.cast_sub,abs_le] <;> constructor <;> linarith

/-- There is no assumption on any of the computed directions. -/
theorem trajectory (v : Point) (c : ℕ → ℤ) (θ M : ℝ)
    (initial : ‖coord v - phase M θ‖ ≤ 2) (i : ℕ) :
    ‖coord (run v c i) - phase (M * growth i) (residual v c θ i)‖ ≤ 2*(i+1:ℝ)*growth i := by
  induction i with
  | zero => simpa [run,residual,growth]
  | succ i ih =>
    let a := phase (gain i) (offset (run v c i) i)
    have h : ‖a‖ = gain i := phase_norm _ _ (by linarith [gain_ge i])
    have e := norm_sub_le (coord (run v c (i+1)) - coord (run v c i)*a)
      ((phase (M*growth i) (residual v c θ i) - coord (run v c i))*a)
    rw [sub_mul,sub_sub_sub_cancel_right,← sub_mul,norm_mul,h,norm_sub_rev (phase _ _)] at e
    have hphase : phase (M*growth i) (residual v c θ i) * a =
        phase (M*growth (i+1)) (residual v c θ (i+1)) := by
      rw [phase_mul,residual,growth,mul_assoc]
    rw [hphase] at e
    apply e.trans
    have h₁ : ‖coord (run v c (i+1)) - coord (run v c i)*a‖ ≤ 2 := local_error _ _ _
    have h₂ := mul_le_mul_of_nonneg_right ih (by linarith [gain_ge i] : 0 ≤ gain i)
    have h₃ := growth_ge (i+1)
    rw [growth] at h₃ ⊢
    push_cast
    linarith

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
