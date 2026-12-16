import Fourier.CordicResidual

/-!
# The two endpoints of the vectoring computation

The starting coordinates approximate the correct polar vector even at
small positive denominators. At the other end, clipping to [0,2^g] can
only improve the answer, and rounding loses at most half an output unit.
-/

noncomputable section
namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real

def target (A B : ℕ) : ℝ := arccos (√((A:ℝ)/B))

theorem target_nonneg (A B : ℕ) : 0 ≤ target A B := arccos_nonneg _

theorem target_le (A B : ℕ) : target A B ≤ π/2 :=
  (arccos_le_arccos (Real.sqrt_nonneg _)).trans_eq arccos_zero

theorem target_cos {A B : ℕ} (h : A < B) : √(B:ℝ) * cos (target A B) = √(A:ℝ) := by
  have hb : 0 < (B:ℝ) := by exact_mod_cast (show 0 < B by omega)
  have ha : (A:ℝ)/B ≤ 1 := by rw [div_le_iff₀ hb,one_mul]; exact_mod_cast h.le
  have lim : √((A:ℝ)/B) ≤ 1 := by simpa using Real.sqrt_le_sqrt ha
  rw [target,cos_arccos (by linarith [Real.sqrt_nonneg ((A:ℝ)/B)]) lim,
    Real.sqrt_div (by positivity)]
  exact mul_div_cancel₀ _ (Real.sqrt_ne_zero'.mpr hb)

theorem target_sin {A B : ℕ} (h : A < B) : √(B:ℝ) * sin (target A B) = √((B-A:ℕ):ℝ) := by
  have hb : 0 < (B:ℝ) := by exact_mod_cast (show 0 < B by omega)
  have ha : (A:ℝ) ≤ B := by exact_mod_cast h.le
  have e : 1 - (A:ℝ)/B = (B-A)/B := by field_simp
  rw [target,sin_arccos,Real.sq_sqrt (by positivity),e,Real.sqrt_div (sub_nonneg.mpr ha),
    Nat.cast_sub h.le]
  exact mul_div_cancel₀ _ (Real.sqrt_ne_zero'.mpr hb)

theorem root_approx (g A : ℕ) :
    |((Nat.sqrt (2^(2*g)*A):ℕ):ℝ) - 2^g * √(A:ℝ)| ≤ 1 := by
  let N := 2^(2*g)*A
  let T := 2^g * √(A:ℝ)
  have e : T^2 = (N:ℝ) := by
    unfold N T
    push_cast
    rw [mul_pow,Real.sq_sqrt (by positivity),← pow_mul,mul_comm g 2]
  have hi : (N:ℝ) < ((N.sqrt:ℝ)+1)^2 := by exact_mod_cast Nat.lt_succ_sqrt' _
  have lo : (N.sqrt:ℝ)^2 ≤ (N:ℝ) := by rw [sq]; exact_mod_cast Nat.sqrt_le _
  have ht : 0 ≤ T := by unfold T; positivity
  change |(N.sqrt:ℝ)-T| ≤ 1
  rw [abs_sub_le_iff]
  constructor <;> nlinarith [le_of_sq_le_sq (lo.trans_eq e.symm) ht]

theorem initial_error (g : ℕ) {A B : ℕ} (h : A < B) :
    ‖coord (start g A (B-A)) - phase (2^g*√(B:ℝ)) (target A B)‖ ≤ 2 := by
  apply norm_two
  · rw [Complex.sub_re,coord_re,phase_re,mul_assoc,target_cos h]
    simpa only [start,Int.cast_natCast] using root_approx g A
  · rw [Complex.sub_im,coord_im,phase_im,mul_assoc,target_sin h]
    simpa only [start,Int.cast_natCast] using root_approx g (B-A)

theorem rounded_units (b u : ℕ) (z : ℤ) :
    |(index b u z:ℝ)*2^(u+1) - (min z.toNat (2^(b+u+1)):ℕ)| ≤ 2^u := by
  let a := min z.toNat (2^(b+u+1))
  let q := index b u z
  have lo : q*2^(u+1) ≤ a+2^u := Nat.div_mul_le_self _ _
  have hi : a+2^u < q*2^(u+1) + 2^(u+1) := by
    have h := Nat.mod_lt (a+2^u) (by positivity : 0 < 2^(u+1))
    have e : (a+2^u)%2^(u+1) + q*2^(u+1) = a+2^u := by
      rw [Nat.mul_comm q]
      exact Nat.mod_add_div _ _
    omega
  have hi' : a ≤ q*2^(u+1) + 2^u := by rw [pow_succ] at hi ⊢; omega
  change |(q:ℝ)*2^(u+1) - (a:ℝ)| ≤ 2^u
  rw [abs_sub_le_iff,sub_le_iff_le_add',sub_le_iff_le_add']
  exact ⟨by exact_mod_cast lo,by exact_mod_cast hi'⟩

theorem rounded_angle (b u : ℕ) (z : ℤ) :
    |(index b u z:ℝ)*(π/2^(b+1)) -
      ((min z.toNat (2^(b+u+1)):ℕ):ℝ)*(π/(2*2^(b+u+1)))| ≤ π/(4*2^b) := by
  let f := π/(2*2^(b+u+1))
  have hf : 0 ≤ f := by unfold f; positivity
  have ef : π/2^(b+1) = 2^(u+1) * f := by
    unfold f
    rw [pow_succ _ b,pow_succ _ u,pow_succ _ (b+u),pow_add]
    field_simp
  have eh : π/(4*2^b) = 2^u*f := by
    unfold f
    rw [pow_succ,pow_add]
    field_simp
    norm_num
  rw [ef,eh,← mul_assoc,← sub_mul,abs_mul,abs_of_nonneg hf]
  exact mul_le_mul_of_nonneg_right (rounded_units _ _ _) hf

theorem clipped_angle (z : ℤ) (g : ℕ) (θ : ℝ) (lo : 0 ≤ θ) (hi : θ ≤ π/2) :
    |((min z.toNat (2^g):ℕ):ℝ)*(π/(2*2^g)) - θ| ≤ |(z:ℝ)*(π/(2*2^g)) - θ| := by
  let f := π/(2*2^g)
  have hf : 0 ≤ f := by unfold f; positivity
  have em : (2:ℝ)^g*f = π/2 := by unfold f; field_simp
  by_cases hz : z ≤ 0
  · rw [Int.toNat_of_nonpos hz,min_eq_left (Nat.zero_le _),Nat.cast_zero,zero_mul,
      abs_of_nonpos (by linarith)]
    have neg : (z:ℝ)*f ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by exact_mod_cast hz) hf
    exact le_trans (by change -(0-θ) ≤ -((z:ℝ)*f-θ); linarith) (neg_le_abs _)
  have ec : (z.toNat:ℝ) = z := by exact_mod_cast Int.toNat_of_nonneg (le_of_not_ge hz)
  rcases le_total z.toNat (2^g) with h | h
  · rw [min_eq_left h,ec]
  · rw [min_eq_right h,Nat.cast_pow,Nat.cast_ofNat,em,abs_of_nonneg (sub_nonneg.mpr hi)]
    have h' : (2:ℝ)^g ≤ z.toNat := by exact_mod_cast h
    rw [ec] at h'
    have e := mul_le_mul_of_nonneg_right h' hf
    exact le_trans (by change π/2-θ ≤ (z:ℝ)*f-θ; linarith) (le_abs_self _)

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
