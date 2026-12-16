import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Orthogonal generator relations on content words

Work first on arbitrary functions of a word of real numbers, so all
six local orders can be evaluated. We will restrict to standard tableaux
using vanishing of the off-diagonal coefficient on forbidden exchanges.
-/

noncomputable section
namespace Fourier.Word
open Equiv

abbrev W (n : ℕ) := Fin n → ℝ

/-- Positive Young off-diagonal coefficient at axial distance x. -/
def mix (x : ℝ) := Real.sqrt (1 - x⁻¹ ^ 2)

theorem mix_neg (x : ℝ) : mix (-x) = mix x := by simp [mix]

theorem mix_sq {x : ℝ} (h : 1 ≤ x^2) : mix x ^ 2 = 1 - x⁻¹ ^ 2 := by
  apply Real.sq_sqrt
  rw [inv_pow]
  exact sub_nonneg.mpr (inv_le_one_of_one_le₀ h)

theorem mix_unit {x : ℝ} (h : x = 1 ∨ x = -1) : mix x = 0 := by
  rcases h with rfl | rfl <;> norm_num [mix]

variable {n : ℕ} (i j k l : Fin n)

def flip (w : W n) : W n := fun a => w (swap i j a)
def gap (w : W n) := w j - w i

def step (f : W n → ℝ) (w : W n) :=
  (gap i j w)⁻¹ * f w + mix (gap i j w) * f (flip i j w)

theorem flip_twice (w : W n) : flip i j (flip i j w) = w := by
  funext a
  simp [flip, swap_apply_self]

theorem gap_flip (w : W n) : gap i j (flip i j w) = -gap i j w := by
  simp [gap, flip]

theorem twice (f : W n → ℝ) (w : W n) (hx : 1 ≤ gap i j w ^ 2) :
    step i j (step i j f) w = f w := by
  simp only [step, gap_flip, inv_neg, mix_neg, flip_twice]
  linear_combination f w * mix_sq hx

theorem disjoint (hij : i < j) (hjk : j < k) (hkl : k < l) (f : W n → ℝ) (w : W n) :
    step i j (step k l f) w = step k l (step i j f) w := by
  have he : flip k l (flip i j w) = flip i j (flip k l w) := by
    have p := mul_swap_eq_swap_mul (swap i j) k l
    rw [swap_apply_of_ne_of_ne (show k ≠ i by omega) (by omega),
        swap_apply_of_ne_of_ne (show l ≠ i by omega) (by omega)] at p
    funext a
    exact congrArg w (DFunLike.congr_fun p a)
  have hk : gap k l (flip i j w) = gap k l w := by
    unfold gap flip
    rw [swap_apply_of_ne_of_ne (show l ≠ i by omega) (by omega),
      swap_apply_of_ne_of_ne (show k ≠ i by omega) (by omega)]
  have hi : gap i j (flip k l w) = gap i j w := by
    unfold gap flip
    rw [swap_apply_of_ne_of_ne (show j ≠ k by omega) (by omega),
      swap_apply_of_ne_of_ne (show i ≠ k by omega) (by omega)]
  simp only [step, hk, hi, he]
  ring

/-- The two paths evaluate f at the same six words. The only rational
identity needed is 1/(xy) = (1/x + 1/y)/(x+y). -/
private theorem three_terms (a b c p q r v u t m s z : ℝ)
    (hp : p^2 = 1 - a^2) (hq : q^2 = 1 - b^2) (hc : a*b = (a+b)*c) :
    a * (b * (a*v + p*u) + q * (c*t + r*m)) +
      p * (c * (-a*u + p*v) + r * (b*s + q*z)) =
    b * (a * (b*v + q*t) + p * (c*u + r*s)) +
      q * (c * (-b*t + q*v) + r * (a*m + p*z)) := by
  linear_combination c*v*hp - c*v*hq + ((a-b)*v + p*u - q*t)*hc

theorem braid (hij : i < j) (hjk : j < k) (f : W n → ℝ) (w : W n)
    (hx : 1 ≤ gap i j w ^ 2) (hy : 1 ≤ gap j k w ^ 2) (hz : gap i k w ≠ 0) :
    step i j (step j k (step i j f)) w = step j k (step i j (step j k f)) w := by
  have tr : flip i j (flip j k (flip i j w)) = flip j k (flip i j (flip j k w)) := by
    have p : swap i j * swap j k * swap i j = swap j k * swap i j * swap j k := by
      rw [mul_swap_eq_swap_mul (swap i j) j k, swap_apply_right,
        swap_apply_of_ne_of_ne (show k ≠ i by omega) (by omega), mul_assoc, swap_mul_self,
        mul_one, swap_mul_swap_mul_swap hij.ne (by omega), swap_comm]
    funext a
    exact congrArg w (DFunLike.congr_fun p a)
  have l1 (v : W n) : gap j k (flip i j v) = gap i k v := by
    unfold gap flip
    rw [swap_apply_right, swap_apply_of_ne_of_ne (show k ≠ i by omega) (by omega)]
  have r1 (v : W n) : gap i j (flip j k v) = gap i k v := by
    unfold gap flip
    rw [swap_apply_left, swap_apply_of_ne_of_ne (show i ≠ j by omega) (by omega)]
  have l2 : gap i k (flip i j w) = gap j k w := by
    unfold gap flip
    rw [swap_apply_left, swap_apply_of_ne_of_ne (show k ≠ i by omega) (by omega)]
  have r2 : gap i k (flip j k w) = gap i j w := by
    unfold gap flip
    rw [swap_apply_right, swap_apply_of_ne_of_ne (show i ≠ j by omega) (by omega)]
  have rel : (gap i j w)⁻¹ * (gap j k w)⁻¹ =
      ((gap i j w)⁻¹ + (gap j k w)⁻¹) * (gap i k w)⁻¹ := by
    have h1 : gap i j w ≠ 0 := by intro h; rw [h] at hx; norm_num at hx
    have h2 : gap j k w ≠ 0 := by intro h; rw [h] at hy; norm_num at hy
    field_simp
    unfold gap
    ring
  simp only [step, l1, r1, l2, r2, gap_flip, inv_neg, mix_neg, flip_twice, tr]
  exact three_terms _ _ _ _ _ _ _ _ _ _ _ _ (mix_sq hx) (mix_sq hy) rel

end Fourier.Word
