import Fourier.CordicTrajectory

/-!
# Residual angle under imperfect direction tests

The sign can be wrong whenever a rounded y is close to zero. The actual
trajectory bounds the offending residual, and the arctangent doubling
inequality prevents this uncertainty accumulating over the steps.
-/

noncomputable section
namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Real

private theorem sine_half {r : ℝ} (hr : r ≤ π/2) (h : 0 ≤ r) : r/2 ≤ sin r := by
  have e : (1:ℝ)/2 ≤ 2/π := by
    rw [le_div_iff₀ pi_pos]
    linarith [pi_upper]
  have u := mul_le_mul_of_nonneg_right e h
  linarith [mul_le_sin h hr]

private theorem miss {r M G D E : ℝ} (hm : 0 ≤ M) (hg : 0 < G) (hd : 0 ≤ D)
    (he : 2*E ≤ M*D) (hr : r ≤ π/2) (h : M*G*sin r ≤ E*G) (hM : 0 < M) : r ≤ D := by
  by_cases h0 : 0 ≤ r
  · have a : M*G*(r/2) ≤ E*G :=
      (mul_le_mul_of_nonneg_left (sine_half hr h0) (mul_nonneg hm hg.le)).trans h
    have q : M*(r/2) ≤ E := le_of_mul_le_mul_right (by linarith) hg
    apply le_of_mul_le_mul_left _ hM
    linarith
  · linarith

theorem vector_decision (v : Point) (c : ℕ → ℤ) (θ M D : ℝ)
    (initial : ‖coord v - phase M θ‖ ≤ 2) (i : ℕ) (hm : 0 < M) (hd : 0 ≤ D)
    (hD : 4*(i+1:ℝ) ≤ M*D) (hr : |residual v c θ i| ≤ π/2) :
    if (run v c i).y < 0 then residual v c θ i ≤ D else -residual v c θ i ≤ D := by
  have e := (Complex.abs_im_le_norm _).trans (trajectory v c θ M initial i)
  rw [Complex.sub_im,coord_im,phase_im,abs_sub_le_iff] at e
  have hg : 0 < growth i := by linarith [growth_ge i]
  have he : 2*(2*(i+1:ℝ)) ≤ M*D := by linarith
  rw [abs_le] at hr
  split
  · next y =>
      have hy : ((run v c i).y:ℝ) ≤ 0 := by exact_mod_cast y.le
      exact miss hm.le hg hd he hr.2 (by linarith) hm
  · next y =>
      have hy : (0:ℝ) ≤ (run v c i).y := by exact_mod_cast (not_lt.mp y)
      exact miss hm.le hg hd he (by linarith) (by rw [sin_neg]; linarith) hm

private theorem corrected (r a D : ℝ) (neg : Prop) [Decidable neg]
    (hr : |r| ≤ 2*a + D) (test : if neg then r ≤ D else -r ≤ D) :
    |r + (if neg then a else -a)| ≤ a + D := by
  rw [abs_le] at hr ⊢
  split at test <;> rename_i h
  · rw [if_pos h]; constructor <;> linarith
  · rw [if_neg h]; constructor <;> linarith

theorem residual_bound (v : Point) (c : ℕ → ℤ) (θ M D : ℝ)
    (initial : ‖coord v - phase M θ‖ ≤ 2) (i : ℕ) (hm : 0 < M)
    (hθ : |θ| ≤ π/2) (hd : 0 ≤ D) (small : D ≤ π/4)
    (hD : 4*(i+1:ℝ) ≤ M*D) : |residual v c θ (i+1)| ≤ alpha i + D := by
  induction i with
  | zero =>
    rw [residual,offset]
    apply corrected
    · rw [residual,alpha_zero]
      linarith
    · exact vector_decision _ _ _ _ _ initial _ hm hd hD hθ
  | succ i ih =>
    push_cast at hD
    have hD' : 4*(i+1:ℝ) ≤ M*D := by linarith
    have bound := ih hD'
    have hr : |residual v c θ (i+1)| ≤ π/2 := by linarith [alpha_quarter i]
    rw [residual,offset]
    apply corrected
    · linarith [alpha_double i]
    · exact vector_decision _ _ _ _ _ initial _ hm hd (by push_cast; linarith) hr

/-- Unit angular error of the public integer array, in scaled units. -/
def Accurate (S : ℝ) (c : ℕ → ℕ) : Prop :=
  ∀ d, |(c d:ℝ)*(π/(2*S)) - alpha d| ≤ π/(2*S)

theorem accumulator (v : Point) (c : ℕ → ℕ) (θ S : ℝ) (h : Accurate S c)
    (ha : v.a = 0) (i : ℕ) :
    let cs := fun d => (c d:ℤ)
    |((run v cs i).a:ℝ)*(π/(2*S)) + residual v cs θ i - θ| ≤ i*(π/(2*S)) := by
  induction i with
  | zero => simp [run,residual,ha]
  | succ i ih =>
    dsimp only at ih ⊢
    rw [run,residual,advance,offset]
    have hi := h i
    rw [abs_le] at ih hi ⊢
    split <;> push_cast <;> constructor <;> linarith

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
