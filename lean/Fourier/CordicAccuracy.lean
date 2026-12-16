import Fourier.CordicInitial
import Fourier.Layout

/-!
# A uniform arithmetic error bound for the actual angle tape

The output precision b fixes the number of stages and all guard widths.
In particular no scale is chosen by examining the input. Half-angle
error is at most 3/(2 times 2^b), including controls and invalid ratios.
The only coefficient requirement is accuracy within one scaled unit.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real Layout

def steps (b : ℕ) := b+3
def extra (b : ℕ) := 3 + ceilLog (steps b + 1)
def scaleBits (b : ℕ) := b + extra b + 1

theorem scale_exact (b : ℕ) : (2:ℕ)^scaleBits b = 16*(2^ceilLog (steps b+1))*2^b := by
  unfold scaleBits extra
  rw [pow_add,pow_add,pow_add]
  ring

theorem scale_le (b : ℕ) : scaleBits b ≤ 2*b+8 := by
  have : ceilLog (steps b+1) ≤ steps b+1 := ceilLog_le_iff.mpr Nat.lt_two_pow_self.le
  unfold scaleBits extra steps at *
  omega

theorem step_cap (b : ℕ) : (steps b:ℤ) ≤ 2^scaleBits b := by
  have h : steps b + 1 ≤ 2^ceilLog (steps b+1) := ceilLog_cover _
  have h' : steps b ≤ 2^scaleBits b := by
    rw [scale_exact]
    exact le_trans (by omega) (Nat.le_mul_of_pos_right _ (by positivity))
  exact_mod_cast h'

theorem scale_cover (b : ℕ) : 16*(steps b:ℝ)*2^b ≤ 2^scaleBits b := by
  have h : steps b ≤ 2^ceilLog (steps b+1) := le_trans (Nat.le_succ _) (ceilLog_cover _)
  have hl : 16*steps b*2^b ≤ 2^scaleBits b := by rw [scale_exact]; gcongr
  exact_mod_cast hl

noncomputable section

theorem pi_bound : π ≤ 10/3 := by
  have h (x : ℝ) (hx : 0 ≤ x) : arctan x ≤ x := by
    simpa using le_tan (arctan_nonneg.mpr hx) (arctan_lt_pi_div_two x)
  linarith [two_mul_arctan_inv_3_add_arctan_inv_7,
    h 3⁻¹ (by positivity),h 7⁻¹ (by positivity)]

theorem accurate_envelope {g : ℕ} {c : ℕ → ℕ} (h : Accurate (2^g) c) : Envelope g c := by
  intro i
  suffices (c i:ℤ)-1 ≤ 2^g / 2^i by omega
  rw [Int.le_ediv_iff_mul_le (by positivity)]
  have a := (abs_le.mp (h i)).2
  have b := alpha_le i
  rw [slope] at b
  have t : ((c i:ℝ)-1)*(π/(2*2^g)) ≤ 1 / 2^i := by linarith
  have e : ((c i:ℝ)-1)*π*2^i ≤ 2*2^g := by
    rw [← mul_div_assoc,div_le_div_iff₀ (by positivity) (by positivity)] at t
    linarith
  have z : ((c i:ℝ)-1)*2^i ≤ 2^g := by
    by_cases u : 1 ≤ (c i:ℝ)
    · linarith [mul_nonneg (sub_nonneg.mpr two_le_pi)
        (mul_nonneg (sub_nonneg.mpr u) (by positivity : 0 ≤ (2:ℝ)^i))]
    · exact le_trans (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)) (by positivity)
  exact_mod_cast z

/-- Ideal choice, also witnessing consistency of the single-unit contract.
A numerical generator may choose either neighbor if it verifies this bound. -/
def exactConstants (g i : ℕ) : ℕ := ⌊alpha i / (π/(2*2^g))⌋₊

theorem exact_accurate (g : ℕ) : Accurate (2^g) (exactConstants g) := by
  intro i
  let t := π/(2*2^g)
  have ht : 0 < t := by unfold t; positivity
  have h0 := alpha_pos i
  have low : (exactConstants g i:ℝ) ≤ alpha i/t := Nat.floor_le (by positivity)
  have hi : alpha i/t < (exactConstants g i:ℝ)+1 := Nat.lt_floor_add_one _
  rw [le_div_iff₀ ht] at low
  rw [div_lt_iff₀ ht] at hi
  change |(exactConstants g i:ℝ)*t-alpha i| ≤ t
  rw [abs_le]
  constructor <;> linarith

private theorem ratio_bound {A B : ℕ} (h : A < B) (b : ℕ) :
    (2:ℝ)^scaleBits b ≤ (2:ℝ)^scaleBits b * √(B:ℝ) := by
  apply le_mul_of_one_le_right (by positivity)
  have hb : (1:ℝ) ≤ B := by exact_mod_cast (show 1 ≤ B by omega)
  simpa using Real.sqrt_le_sqrt hb

theorem final_residual (b A B : ℕ) (h : A < B) (c : ℕ → ℤ) :
    |residual (start (scaleBits b) A (B-A)) c (target A B) (steps b)| ≤ 1/(2*2^b) := by
  let M := (2:ℝ)^scaleBits b * √(B:ℝ)
  let D := 1/(4*(2:ℝ)^b)
  have hM : (2:ℝ)^scaleBits b ≤ M := ratio_bound h b
  have hp : 0 < M := lt_of_lt_of_le (by positivity) hM
  have hθ : |target A B| ≤ π/2 := by rw [abs_of_nonneg (target_nonneg _ _)]; exact target_le _ _
  have hd : 0 ≤ D := by unfold D; positivity
  have hd' : D ≤ π/4 := by
    unfold D
    rw [div_le_iff₀ (by positivity)]
    have : 1 ≤ (2:ℝ)^b := one_le_pow₀ (by norm_num)
    nlinarith [two_le_pi]
  have he : 4*((↑(b+2:ℕ):ℝ)+1) ≤ M*D := by
    unfold D
    rw [← mul_div_assoc,le_div_iff₀ (by positivity)]
    have h' := (scale_cover b).trans hM
    unfold steps at h'
    push_cast at h' ⊢
    linarith
  have e := residual_bound _ c _ M D (initial_error (scaleBits b) h) (b+2) hp hθ hd hd' he
  refine e.trans ?_
  have ha := alpha_le (b+2)
  rw [slope,pow_add] at ha
  unfold D
  linarith [show 1/(4*(2:ℝ)^b) + 1/(2^b*2^2) = 1/(2*2^b) by ring]

theorem accumulator_bound (b : ℕ) :
    (steps b:ℝ) * (π/(2*2^scaleBits b)) ≤ 1/(8*2^b) := by
  rw [← mul_div_assoc,div_le_div_iff₀ (by positivity) (by positivity)]
  have h := mul_le_mul_of_nonneg_right pi_upper (by positivity : 0 ≤ (steps b:ℝ)*2^b)
  linarith [scale_cover b]

theorem raw_angle_error (b A B : ℕ) (h : A < B) (c : ℕ → ℕ)
    (hc : Accurate (2^scaleBits b) c) :
    |(rawSpec b (extra b) c (steps b) A (B-A):ℝ)*(π/2^(b+1)) - target A B| ≤
      3/(2*2^b) := by
  let g := scaleBits b
  let v := start g A (B-A)
  let cs := fun d => (c d:ℤ)
  let z := (run v cs (steps b)).a
  let θ := target A B
  let R := residual v cs θ (steps b)
  let f := π/(2*2^g)
  have a : |(z:ℝ)*f + R - θ| ≤ 1/(8*2^b) :=
    (accumulator v c θ _ hc rfl (steps b)).trans (accumulator_bound b)
  have t : |R| ≤ 1/(2*2^b) := final_residual b A B h cs
  have h₁ : |(z:ℝ)*f - θ| ≤ 1/(8*2^b) + 1/(2*2^b) := by
    rw [abs_le] at a t ⊢
    constructor <;> linarith
  have h₂ := (clipped_angle z g θ (target_nonneg _ _) (target_le _ _)).trans h₁
  have h₃ := rounded_angle b (extra b) z
  refine (abs_sub_le _ _ _).trans ((add_le_add h₃ h₂).trans ?_)
  have hpi : π/(4*2^b) ≤ (10/3)/(4*(2:ℝ)^b) :=
    div_le_div_of_nonneg_right pi_bound (by positivity)
  apply (add_le_add_left hpi _).trans
  field_simp
  norm_num

def desired (en : Bool) (A B : ℕ) : ℝ :=
  if en then if A < B then target A B else 0 else 0

theorem angle_error (b A B : ℕ) (en : Bool) (c : ℕ → ℕ)
    (hc : Accurate (2^scaleBits b) c) :
    |(spec b (extra b) c (steps b) en A B:ℝ)*(π/2^(b+1)) - desired en A B| ≤
      3/(2*2^b) := by
  unfold spec resolved desired
  by_cases he : en = true
  · rw [if_pos he,if_pos he]
    by_cases h : A < B
    · rw [if_pos h,if_pos h]
      by_cases ha : A = 0
      · subst A
        simp only [if_true,Nat.cast_pow,Nat.cast_ofNat,target,Nat.cast_zero,zero_div,
          Real.sqrt_zero,arccos_zero]
        rw [show (2:ℝ)^b*(π/2^(b+1)) = π/2 by rw [pow_succ]; field_simp,sub_self,abs_zero]
        positivity
      · rw [if_neg ha]
        exact raw_angle_error b A B h c hc
    · simp only [if_neg h,Nat.cast_zero,zero_mul,sub_zero,abs_zero]
      positivity
  · simp only [if_neg he,Nat.cast_zero,zero_mul,sub_zero,abs_zero]
    positivity

end
end Fourier.CliffordT.Boolean.Arithmetic.Cordic
