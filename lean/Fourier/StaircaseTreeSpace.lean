import Fourier.StaircaseCall

/-!
# Peak storage in the recursion with ranked intervals

At a fixed width, a Fourier call may invoke a permutation and a permutation
may invoke a gather. A falling width pays for a fresh chain of these calls.
The coefficients below account for all three cases using one potential.
-/

noncomputable section
namespace Fourier.Staircase

/-- The two permitted same-width transitions and the strict decrease. -/
def Call.Child (f c : Call) : Prop :=
  100 * c.width ≤ 51 * f.width ∨
    (c.width = f.width ∧
      ((f.kind = .fourier ∧ c.kind = .perm) ∨ (f.kind = .perm ∧ c.kind = .gather)))

def spaceScale (b : ℕ) : ℝ := (b : ℝ)^(2/5 : ℝ)

def Kind.rooms : Kind → ℝ
  | .fourier => 13
  | .perm => 12
  | .gather | .exchange => 11

def Call.reserve (f : Call) := f.kind.rooms * spaceScale f.width

theorem spaceScale_nonneg (b : ℕ) : 0 ≤ spaceScale b :=
  Real.rpow_nonneg (by positivity) _

theorem Call.reserve_self (f : Call) : spaceScale f.width ≤ f.reserve := by
  have hr : 1 ≤ f.kind.rooms := by cases f.kind <;> norm_num [Kind.rooms]
  exact le_mul_of_one_le_left (spaceScale_nonneg _) hr

private theorem spaceScale_shrink {a b : ℕ} (h : 100 * a ≤ 51 * b) :
    spaceScale a ≤ (10/13 : ℝ) * spaceScale b := by
  have h' : (100 : ℝ) * a ≤ 51 * (b : ℝ) := by exact_mod_cast h
  have raised (x : ℕ) : spaceScale x ^ 5 = (x : ℝ) ^ (2 : ℕ) := by
    unfold spaceScale
    rw [← Real.rpow_mul_natCast (Nat.cast_nonneg x), ← Real.rpow_natCast (x : ℝ) 2]
    norm_num
  by_contra! hlt
  have hp := pow_lt_pow_left₀ hlt (mul_nonneg (by norm_num) (spaceScale_nonneg b))
    (show (5 : ℕ) ≠ 0 by decide)
  rw [mul_pow, raised a, raised b] at hp
  apply not_lt_of_ge _ hp
  calc
    (a : ℝ) ^ 2 ≤ (51/100 * (b : ℝ)) ^ 2 :=
      pow_le_pow_left₀ (by positivity) (by linarith only [h']) _
    _ ≤ _ := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)

/-- Only the current child is live alongside its parent. -/
theorem Call.Child.stack {f c : Call} (h : f.Child c) :
    c.reserve + spaceScale f.width ≤ f.reserve := by
  rcases h with h | ⟨hw, ⟨hf,hc⟩ | ⟨hf,hc⟩⟩
  · have up : c.kind.rooms ≤ 13 := by cases c.kind <;> norm_num [Kind.rooms]
    have lo : 11 ≤ f.kind.rooms := by cases f.kind <;> norm_num [Kind.rooms]
    unfold Call.reserve
    linarith only [mul_le_mul_of_nonneg_right up (spaceScale_nonneg c.width),
      mul_le_mul_of_nonneg_right lo (spaceScale_nonneg f.width), spaceScale_shrink h]
  all_goals
    simp only [Call.reserve, hw, hf, hc, Kind.rooms]
    linarith

private theorem two_rpow : (2 : ℝ) ^ (3/5 : ℝ) ≤ 8/5 := by
  by_contra! h
  have hp := pow_lt_pow_left₀ h (by norm_num) (show (5 : ℕ) ≠ 0 by decide)
  rw [← Real.rpow_mul_natCast (by norm_num : (0 : ℝ) ≤ 2),
    show (3/5:ℝ) * ((5:ℕ):ℝ) = 3 by norm_num] at hp
  norm_num at hp

/-- The common ambient capacity is twice the root width. -/
theorem root_space (n : ℕ) :
    (Call.mk .fourier n n).reserve * (2 * (n : ℝ))^(3/5 : ℝ) ≤ 21 * (n : ℝ) := by
  simp only [Call.reserve, Kind.rooms, spaceScale]
  rw [Real.mul_rpow (by norm_num) (Nat.cast_nonneg n),
    ← mul_assoc, mul_right_comm (13 * _), mul_assoc (13 : ℝ)]
  calc
    _ = 13 * (2 : ℝ)^(3/5 : ℝ) * n := by
      rw [← Real.rpow_add_of_nonneg (Nat.cast_nonneg n) (by norm_num) (by norm_num),
        show (2/5:ℝ) + 3/5 = 1 by norm_num, Real.rpow_one]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith only [two_rpow]) (by positivity)

end Fourier.Staircase
