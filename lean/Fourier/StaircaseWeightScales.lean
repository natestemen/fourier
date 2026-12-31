import Fourier.StaircaseRank
import Fourier.StaircaseWeightLists

/-!
# Scale comparisons for the simultaneous induction

All fractional powers are over nonnegative reals.  The integer cut and the
number of block slots are retained until after bounding their product.
-/

noncomputable section
namespace Fourier.Staircase.Weights

def ambient (b : ℕ) := (b : ℝ) ^ (3/10 : ℝ)
def fifth (b : ℕ) := (b : ℝ) ^ (1/5 : ℝ)

theorem ambient_nonneg (b : ℕ) : 0 ≤ ambient b := Real.rpow_nonneg (Nat.cast_nonneg _) _
theorem fifth_nonneg (b : ℕ) : 0 ≤ fifth b := Real.rpow_nonneg (Nat.cast_nonneg _) _

theorem factor (b : ℕ) : (b : ℝ) ^ (3/2 : ℝ) = ambient b * rankPower b := by
  unfold ambient rankPower
  rw [← Real.rpow_add_of_nonneg (Nat.cast_nonneg b) (by norm_num) (by norm_num)]
  norm_num

theorem ambient_mono {x y : ℕ} (h : x ≤ y) : ambient x ≤ ambient y :=
  Real.rpow_le_rpow (Nat.cast_nonneg _) (Nat.cast_le.mpr h) (by norm_num)

private theorem tenth (b : ℕ) : ambient b ^ 10 = (b : ℝ) ^ 3 := by
  unfold ambient
  rw [← Real.rpow_mul_natCast (Nat.cast_nonneg _), ← Real.rpow_natCast _ 3]
  norm_num

private theorem fifth_pow (b : ℕ) : fifth b ^ 5 = (b : ℝ) := by
  unfold fifth
  rw [← Real.rpow_mul_natCast (Nat.cast_nonneg _)]
  norm_num

theorem double_ambient (b : ℕ) : ambient (2*b) ≤ 5/4 * ambient b := by
  have hb := ambient_nonneg b
  apply (pow_le_pow_iff_left₀ (ambient_nonneg _) (by positivity) (by decide : 10 ≠ 0)).mp
  rw [mul_pow, tenth, tenth, Nat.cast_mul, Nat.cast_ofNat, mul_pow]
  exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

private theorem floor_bound (b : ℕ) : ((b / M : ℕ) : ℝ) * 2^70 ≤ b := by
  have h : ((b / M : ℕ) : ℝ) * (M : ℝ) ≤ b := by exact_mod_cast Nat.div_mul_le_self b M
  simpa only [M, Nat.cast_pow, Nat.cast_ofNat] using h

theorem small_ambient {b N : ℕ} (h : b ≤ N) : ambient (b / M) ≤ 1/1024 * ambient N := by
  apply le_trans _ (mul_le_mul_of_nonneg_left (ambient_mono h)
    (show (0 : ℝ) ≤ 1/1024 by norm_num))
  have hb := ambient_nonneg b
  apply (pow_le_pow_iff_left₀ (ambient_nonneg _) (by positivity) (by decide : 10 ≠ 0)).mp
  rw [mul_pow, tenth, tenth]
  have hpow := pow_le_pow_left₀ (by positivity) (floor_bound b) 3
  rw [mul_pow] at hpow
  linarith only [hpow, show 0 ≤ (b : ℝ)^3 by positivity]

/-- The floor in the block width is harmless when we count whole slots.
The extra slot on either side accounts for a possible incomplete block. -/
theorem slot_bound (b pad : ℕ) :
    ((b / (b/M) + pad : ℕ) : ℝ) * rankPower (b/M) ≤
      ((1 + (pad:ℝ) / 2^70) / 16384) * rankPower b := by
  let w := b / M
  have fifth_scale : fifth w ≤ 1/16384 * fifth b := by
    have hb := fifth_nonneg b
    apply (pow_le_pow_iff_left₀ (fifth_nonneg _) (by positivity) (by decide : 5 ≠ 0)).mp
    rw [mul_pow, fifth_pow, fifth_pow]
    linarith only [floor_bound b]
  have complete : ((b/w : ℕ) : ℝ) * w ≤ b := by exact_mod_cast Nat.div_mul_le_self b w
  have slots : ((b / w + pad : ℕ) : ℝ) * w ≤ (1 + (pad:ℝ) / 2^70) * b := by
    rw [Nat.cast_add, add_mul]
    linarith only [complete, mul_le_mul_of_nonneg_left (floor_bound b) (Nat.cast_nonneg (α := ℝ) pad)]
  rw [rankPower, rankPower, rankPower_split (Nat.cast_nonneg _),
    rankPower_split (Nat.cast_nonneg _), ← mul_assoc]
  apply (mul_le_mul slots fifth_scale (fifth_nonneg _) (by positivity)).trans
  change _ ≤ _ * ((b : ℝ) * fifth b)
  exact le_of_eq (by ring)

private theorem fifth_half {x b : ℕ} (h : 100*x ≤ 51*b) :
    fifth x ≤ 7/8 * fifth b := by
  have hb := fifth_nonneg b
  apply (pow_le_pow_iff_left₀ (fifth_nonneg _) (by positivity) (by decide : 5 ≠ 0)).mp
  rw [mul_pow, fifth_pow, fifth_pow]
  have h' : 100*(x:ℝ) ≤ 51*(b:ℝ) := by exact_mod_cast h
  linarith only [h', Nat.cast_nonneg (α := ℝ) b]

private theorem half_term {x b : ℕ} (h : 100*x ≤ 51*b) :
    rankPower x ≤ (x:ℝ) * (7/8 * fifth b) := by
  rw [rankPower, rankPower_split (Nat.cast_nonneg _)]
  exact mul_le_mul_of_nonneg_left (fifth_half h) (Nat.cast_nonneg _)

theorem halves {x y b : ℕ} (total : x+y = b) (left : 100*x ≤ 51*b)
    (right : 100*y ≤ 51*b) : rankPower x + rankPower y ≤ 7/8 * rankPower b := by
  apply (add_le_add (half_term left) (half_term right)).trans
  rw [← add_mul, ← Nat.cast_add, total, rankPower, rankPower_split (Nat.cast_nonneg _)]
  unfold fifth
  exact le_of_eq (by ring)

theorem middle {x b : ℕ} (h : 100*x ≤ 51*b) : rankPower x ≤ 1/2 * rankPower b := by
  apply (half_term h).trans
  have h' : 100*(x:ℝ) ≤ 51*(b:ℝ) := by exact_mod_cast h
  rw [rankPower, rankPower_split (Nat.cast_nonneg _)]
  change _ ≤ 1/2 * ((b:ℝ) * fifth b)
  linarith only [mul_le_mul_of_nonneg_right h' (fifth_nonneg b),
    mul_nonneg (Nat.cast_nonneg (α := ℝ) b) (fifth_nonneg b)]

end Fourier.Staircase.Weights
