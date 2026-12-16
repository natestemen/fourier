import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Local contraction of the three-halves recursion

These inequalities are real-valued and allow rounded widths. The two
split terms count transfers at the chunk and slab scales respectively.
The factors of four and 256² include both child types, the change of
ambient cap and the smallest frame coefficient. See the finite-resource
argument, equations (3)–(4).
-/

namespace Fourier

private theorem raised_fifth {x : ℝ} (hx : 0 ≤ x) :
    (x ^ (6 / 5 : ℝ)) ^ (5 : ℕ) = x ^ (6 : ℕ) := by
  rw [← Real.rpow_mul_natCast hx, ← Real.rpow_natCast x 6]
  norm_num

private theorem scale_bound {x b A C : ℝ} (hx : 0 ≤ x) (hb : 0 ≤ b)
    (hC : 0 ≤ C) (h : A ^ 5 * x ^ 6 ≤ C ^ 5 * b ^ 6) :
    A * x ^ (6 / 5 : ℝ) ≤ C * b ^ (6 / 5 : ℝ) := by
  by_contra! hlt
  have hp := pow_lt_pow_left₀ hlt (mul_nonneg hC (Real.rpow_nonneg hb _))
    (show (5 : ℕ) ≠ 0 by decide)
  rw [mul_pow, mul_pow, raised_fifth hx, raised_fifth hb] at hp
  exact (not_lt_of_ge h) hp

/-- The chunk term costs at most one sixty-fourth of the parent budget. -/
theorem chunk_contraction {b w : ℝ} (hb : 0 ≤ b) (hw : 0 ≤ w)
    (hw' : w * 2^160 ≤ b) :
    4 * 256 * 256^2 * (2^160 * w^(6/5 : ℝ)) ≤ 1/64 * b^(6/5 : ℝ) := by
  rw [← mul_assoc]
  refine scale_bound hw hb (by norm_num) ?_
  calc
    _ = (1/64 : ℝ)^5 * (w * 2^160)^6 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) hw' 6) (by norm_num)

set_option exponentiation.threshold 1024 in
/-- The ceiling in the slab width is paid for by allowing twice the
parent width in the last hypothesis. -/
theorem slab_contraction {b t J u : ℝ} (hb : 0 ≤ b) (ht : 1 ≤ t) (hu : 0 ≤ u)
    (hJ : J = 2^820*t^25) (hu' : u*2^160*J ≤ 2*b) :
    4 * 256 * 256^2 * ((2^160)^2 * t^5 * J * u^(6/5 : ℝ)) ≤
      1/256 * b^(6/5 : ℝ) := by
  have ht0 : 0 ≤ t := le_trans zero_le_one ht
  have hJ0 : 0 ≤ J := by rw [hJ]; positivity
  rw [← mul_assoc]
  refine scale_bound hu hb (by norm_num) ?_
  calc
    _ = (1/1024 : ℝ)^5 * (u*2^160*J)^6 := by rw [hJ]; ring
    _ ≤ (1/1024 : ℝ)^5 * (2*b)^6 :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hu' 6) (by norm_num)
    _ = ((1/1024 : ℝ)^5 * 2^6) * b^6 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

/-- The two extraction scales together satisfy the common frame bound. -/
theorem split_contraction {b w t J u : ℝ} (hb : 0 ≤ b) (hw : 0 ≤ w)
    (ht : 1 ≤ t) (hu : 0 ≤ u) (hJ : J = 2^820*t^25)
    (hw' : w*2^160 ≤ b) (hu' : u*2^160*J ≤ 2*b) :
    4 * 256 * 256^2 * (2^160 * w^(6/5 : ℝ) + (2^160)^2 * t^5 * J * u^(6/5 : ℝ)) ≤
      31/32 * b^(6/5 : ℝ) := by
  rw [mul_add]
  refine le_trans (add_le_add (chunk_contraction hb hw hw')
    (slab_contraction hb ht hu hJ hu')) ?_
  rw [← add_mul]
  exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

private theorem bisect_term {b x : ℝ} (hb : 0 ≤ b) (hx : 0 ≤ x)
    (hx' : x ≤ 3*b/4) :
    b * x^(6/5 : ℝ) ≤ (19/20 * x) * b^(6/5 : ℝ) := by
  refine scale_bound hx hb (by positivity) ?_
  have h : x ≤ (19/20 : ℝ)^5 * b := by linarith
  calc
    _ = (b^5*x^5)*x := by ring
    _ ≤ (b^5*x^5)*((19/20 : ℝ)^5*b) := mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by ring

/-- The worse of the two bisection recurrences pays for two gathers. -/
theorem bisect_contraction {b x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (hs : x+y = b) (hx' : x ≤ 3*b/4) (hy' : y ≤ 3*b/4) :
    x^(6/5 : ℝ) + y^(6/5 : ℝ) + (2/256)*b^(6/5 : ℝ) ≤
      31/32 * b^(6/5 : ℝ) := by
  have hb : 0 ≤ b := hs ▸ add_nonneg hx hy
  rcases hb.eq_or_lt with hz | hb'
  · have hx0 : x = 0 := by linarith
    have hy0 : y = 0 := by linarith
    rw [hx0, hy0, ← hz, Real.zero_rpow (by norm_num : (6/5 : ℝ) ≠ 0)]
    norm_num
  have h := add_le_add (bisect_term hb hx hx') (bisect_term hb hy hy')
  rw [← mul_add, ← add_mul, ← mul_add, hs, mul_comm (19/20 : ℝ), mul_assoc] at h
  have hsum := (mul_le_mul_iff_right₀ hb').mp h
  refine le_trans (add_le_add hsum (le_refl _)) ?_
  rw [← add_mul]
  exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

/-- Cutting the width to at most three quarters releases one tenth
of the parent stack allocation, for the exponent 2/5. -/
theorem space_decay {x b : ℝ} (hx : 0 ≤ x) (hle : x ≤ 3*b/4) :
    x ^ (2/5 : ℝ) ≤ 9/10 * b ^ (2/5 : ℝ) := by
  have hb : 0 ≤ b := by linarith
  have raised {a : ℝ} (ha : 0 ≤ a) :
      (a ^ (2/5 : ℝ)) ^ (5 : ℕ) = a ^ (2 : ℕ) := by
    rw [← Real.rpow_mul_natCast ha, ← Real.rpow_natCast a 2]
    norm_num
  by_contra! hlt
  have hp := pow_lt_pow_left₀ hlt (by positivity) (show (5 : ℕ) ≠ 0 by decide)
  rw [mul_pow, raised hx, raised hb] at hp
  apply (not_lt_of_ge _ hp)
  calc
    _ ≤ (3*b/4)^2 := pow_le_pow_left₀ hx hle 2
    _ = (3/4 : ℝ)^2 * b^2 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

end Fourier
