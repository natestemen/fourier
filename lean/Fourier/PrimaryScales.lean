import Fourier.Plateau
import Fourier.Layout

/-!
# Public scales and the direct/recursive panel decision

Both rounding operations use natural ceilings. The short-interval
test is an integer comparison. On the recursive branch the two
ceilings are positive and at most the public width.
-/

noncomputable section
namespace Fourier.Primary
open PanelScale
set_option exponentiation.threshold 8192

def Deep (b N : ℕ) : Prop := 2^4096 < b ∧ b ≤ N ∧ N^3 < b^8
def cutWidth (b N : ℕ) := ⌈Z b N⌉₊
def steps (b N : ℕ) := ⌈L b N⌉₊

variable {b N : ℕ}

theorem shallow (h : ¬Deep b N) (fit : b ≤ N) :
    b ≤ 2^4096 ∨ b^8 ≤ N^3 := by
  unfold Deep at h
  omega

theorem small_direct (h : b^8 ≤ N^3) : (b : ℝ)^2 ≤ b * Z b N := by
  have t : (b : ℝ) ≤ Z b N := by
    apply (pow_le_pow_iff_left₀ (by positivity) (by unfold Z; positivity)
      (show (10:ℕ) ≠ 0 from by decide)).mp
    rw [tenth, show 10 = 2 + 8 from rfl,pow_add]
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast h) (by positivity)
  rw [pow_two]
  exact mul_le_mul_of_nonneg_left t (by positivity)

namespace Deep
variable (h : Deep b N)
include h

theorem schedule : Layout.Schedule b := Layout.schedule h.1
theorem pos : 0 < b := (Nat.pow_pos (by decide)).trans h.1
theorem ambient : 0 < N := h.pos.trans_le h.2.1
theorem zpos : 0 < Z b N := Z_pos h.pos h.ambient
theorem lpos : 0 < L b N :=
  div_pos (pow_pos h.zpos _) (Real.sqrt_pos.mpr (Nat.cast_pos.mpr h.ambient))

theorem cut_pos : 0 < cutWidth b N := Nat.ceil_pos.mpr h.zpos
theorem steps_pos : 0 < steps b N := Nat.ceil_pos.mpr h.lpos
theorem cut_le : cutWidth b N ≤ b := Nat.ceil_le.mpr (below h.pos h.ambient h.2.2.le)

theorem below_sqrt : Z b N ≤ Real.sqrt N := by
  have hn := h.ambient
  apply (pow_le_pow_iff_left₀ h.zpos.le (by positivity) (show (5 : ℕ) ≠ 0 by decide)).mp
  rw [fifth,show 5 = 2 * 2 + 1 from rfl,pow_succ,pow_mul,Real.sq_sqrt (by positivity),sq]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h.2.1) (by positivity)) (by positivity)

theorem steps_cut : steps b N ≤ cutWidth b N := by
  apply Nat.ceil_mono
  unfold L
  rw [div_le_iff₀ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr h.ambient)),sq]
  exact mul_le_mul_of_nonneg_left h.below_sqrt h.zpos.le

theorem steps_le : steps b N ≤ b := h.steps_cut.trans h.cut_le

theorem cut_square : b ≤ cutWidth b N ^ 2 := by
  have e : (b : ℝ) ≤ (cutWidth b N : ℝ)^2 :=
    (above h.2.1).trans (pow_le_pow_left₀ h.zpos.le (Nat.le_ceil _) _)
  exact_mod_cast e

theorem one_z : 1 ≤ Z b N := by
  have u : (1:ℝ) ≤ b := by exact_mod_cast h.pos
  have v := u.trans (above h.2.1)
  nlinarith [h.zpos]

theorem one_l : 1 ≤ L b N := by
  have e : (1 : ℝ) ≤ b := by exact_mod_cast h.pos
  have f : (1 : ℝ) ≤ N := by exact_mod_cast h.ambient
  rw [L,le_div_iff₀ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr h.ambient)),one_mul]
  apply (pow_le_pow_iff_left₀ (by positivity) (sq_nonneg _) (show (5:ℕ) ≠ 0 by decide)).mp
  rw [← pow_mul,show 2 * 5 = 10 from rfl,tenth]
  have g : Real.sqrt N ≤ N := by
    nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ N by positivity)]
  rw [show 5 = 2 * 2 + 1 from rfl,pow_succ,pow_mul,Real.sq_sqrt (by positivity)]
  exact (mul_le_mul_of_nonneg_left g (sq_nonneg _)).trans
    (le_mul_of_one_le_left (by positivity) (one_le_pow₀ e))

theorem cut_price : (cutWidth b N : ℝ) ≤ 2 * Z b N := by
  have := Nat.ceil_lt_add_one h.zpos.le
  unfold cutWidth
  linarith [h.one_z]

theorem steps_price : (steps b N : ℝ) ≤ 2 * L b N := by
  have := Nat.ceil_lt_add_one h.lpos.le
  unfold steps
  linarith [h.one_l]

end Deep
end Fourier.Primary
