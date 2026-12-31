import Fourier.StaircaseTreeSpace

/-!
# Local costs for the four operations

The factors below are the entries in the local charge table, with the
precision powers suppressed. Bisections may use the same gate precision
power as the other two rows. The exchange scale is
`Z = N^(3/10) b^(1/5)`.
-/

noncomputable section
namespace Fourier.Staircase

def Call.Z (c : Call) : ℝ :=
  (c.ambient : ℝ)^(3/10 : ℝ) * (c.width : ℝ)^(1/5 : ℝ)

def Call.work (c : Call) : ℝ :=
  match c.kind with
  | .fourier => (c.width : ℝ)^(3/2 : ℝ)
  | .exchange => c.width * c.Z
  | .perm | .gather => c.width

def Call.live (c : Call) : ℝ :=
  match c.kind with
  | .exchange => c.Z^2
  | .fourier | .perm | .gather => c.width

theorem Call.Z_nonneg (c : Call) : 0 ≤ c.Z := by unfold Call.Z; positivity

theorem Call.Z_one {c : Call} (hv : c.Valid) : 1 ≤ c.Z := by
  have hw : (1 : ℝ) ≤ c.width := by exact_mod_cast hv.1
  have hn : (1 : ℝ) ≤ c.ambient := by exact_mod_cast hv.1.trans hv.2
  exact one_le_mul_of_one_le_of_one_le
    (Real.one_le_rpow hn (by norm_num)) (Real.one_le_rpow hw (by norm_num))

theorem Call.Z_work (c : Call) :
    c.width * c.Z =
      (c.ambient : ℝ)^(3/10 : ℝ) * (c.width : ℝ)^(6/5 : ℝ) := by
  unfold Call.Z
  rw [mul_left_comm, show (6/5 : ℝ) = 1 + 1/5 by norm_num,
    Real.rpow_add_of_nonneg (Nat.cast_nonneg _) (by norm_num) (by norm_num), Real.rpow_one]

theorem Call.Z_square (c : Call) :
    c.Z^2 = spaceScale c.width * (c.ambient : ℝ)^(3/5 : ℝ) := by
  unfold Call.Z spaceScale
  rw [mul_pow, ← Real.rpow_mul_natCast (Nat.cast_nonneg _),
    ← Real.rpow_mul_natCast (Nat.cast_nonneg _),mul_comm]
  norm_num

theorem Call.Z_space {c : Call} (hv : c.Valid) : (c.width : ℝ) ≤ c.Z^2 := by
  rw [c.Z_square]
  have hm : (c.width : ℝ)^(3/5 : ℝ) ≤ (c.ambient : ℝ)^(3/5 : ℝ) :=
    Real.rpow_le_rpow (Nat.cast_nonneg _) (Nat.cast_le.mpr hv.2) (by norm_num)
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hm (spaceScale_nonneg _))
  unfold spaceScale
  rw [← Real.rpow_add_of_nonneg (Nat.cast_nonneg _) (by norm_num) (by norm_num),
    show (2/5:ℝ) + 3/5 = 1 by norm_num,Real.rpow_one]

/-- The integer cutoff controls the entire quadratic history of a direct
exchange, including in the work register. -/
theorem Call.direct {c : Call} (h : c.width^8 ≤ c.ambient^3) :
    (c.width : ℝ)^2 ≤ c.width * c.Z ∧ c.width * c.Z ≤ c.Z^2 := by
  have hz : (c.width : ℝ) ≤ c.Z := by
    by_contra! hlt
    have hp := pow_lt_pow_left₀ hlt c.Z_nonneg (show (10 : ℕ) ≠ 0 by decide)
    unfold Call.Z at hp
    rw [mul_pow, ← Real.rpow_mul_natCast (Nat.cast_nonneg _),
      ← Real.rpow_mul_natCast (Nat.cast_nonneg _),
      show (3/10:ℝ) * ((10:ℕ):ℝ) = ((3:ℕ):ℝ) by norm_num,
      show (1/5:ℝ) * ((10:ℕ):ℝ) = ((2:ℕ):ℝ) by norm_num,
      Real.rpow_natCast,Real.rpow_natCast] at hp
    have hn : (c.width : ℝ)^8 ≤ (c.ambient : ℝ)^3 := by exact_mod_cast h
    apply not_lt_of_ge _ hp
    rw [show 10 = 8+2 by decide, pow_add]
    exact mul_le_mul_of_nonneg_right hn (by positivity)
  rw [pow_two,pow_two]
  exact ⟨mul_le_mul_of_nonneg_left hz (Nat.cast_nonneg _),
    mul_le_mul_of_nonneg_right hz c.Z_nonneg⟩

theorem Call.work_le {c : Call} (hv : c.Valid) : c.work ≤ 100 * c.weight := by
  have h := le_mul_of_one_le_right (Nat.cast_nonneg c.width) (Call.Z_one hv)
  unfold Call.work Call.weight
  rw [← c.Z_work]
  cases c.kind <;> simp only
  · have h₁ : 0 ≤ (c.width : ℝ)^(3/2 : ℝ) := by positivity
    linarith only [h₁]
  all_goals linarith only [h,Nat.cast_nonneg (α := ℝ) c.width]

theorem Call.live_le {c : Call} {n : ℕ} (hv : c.Valid) (h : c.ambient ≤ 2*n) :
    c.live ≤ spaceScale c.width * (2 * (n : ℝ))^(3/5 : ℝ) := by
  have h₁ : c.live ≤ c.Z^2 := by
    unfold Call.live
    cases c.kind <;> first | exact Call.Z_space hv | exact le_rfl
  refine h₁.trans ?_
  rw [c.Z_square]
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow (Nat.cast_nonneg _) (by exact_mod_cast h) (by norm_num))
    (spaceScale_nonneg _)

end Fourier.Staircase
