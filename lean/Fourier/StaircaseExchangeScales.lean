import Fourier.StaircaseExchangeCompose

/-!
# Rounded public sizes of the two virtual rectangles

The open sweeps use the ambient square-root scale whereas ordinary
events use the smaller cut width. We bound the products before adding
the two types of events. In particular no ambient square-root factor
is paid on every ordinary ribbon.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open Primary PanelScale

variable {b m : ℕ}

def call (b m : ℕ) : Call := ⟨.exchange,b,m⟩

def ambient (m : ℕ) := ⌈Real.sqrt m⌉₊

theorem valid (big : M ≤ b) (wide : b ≤ m) : (call b m).Valid :=
  ⟨(show 1 ≤ M by decide).trans big,wide⟩

theorem scale_eq (b m : ℕ) : (call b m).Z = Z b m := mul_comm _ _

theorem live_eq (b m : ℕ) : (call b m).live = Z b m ^ 2 := by
  rw [← scale_eq];rfl

theorem work_eq (b m : ℕ) : (call b m).work = b * Z b m := by
  rw [← scale_eq];rfl

theorem z_one (big : M ≤ b) (wide : b ≤ m) : 1 ≤ Z b m :=
  (Call.Z_one (valid big wide)).trans_eq (scale_eq b m)

theorem positive (big : M ≤ b) : 0 < b := (by decide : 0 < M).trans_le big

theorem l_one (big : M ≤ b) (wide : b ≤ m) : 1 ≤ L b m := by
  have hb := Nat.one_le_cast (α := ℝ) |>.mpr (positive big)
  have hm := Nat.one_le_cast (α := ℝ) |>.mpr ((positive big).trans_le wide)
  rw [L,le_div_iff₀ (Real.sqrt_pos.mpr (by linarith : 0 < (m:ℝ))),one_mul,
    space,Real.sqrt_eq_rpow]
  apply (Real.rpow_le_rpow_of_exponent_le hm (by norm_num : (1:ℝ)/2 ≤ 3/5)).trans
  exact le_mul_of_one_le_left (by positivity) (Real.one_le_rpow hb (by norm_num))

theorem rounded {x : ℝ} (h : 1 ≤ x) : (⌈x⌉₊ : ℝ) ≤ 2*x := by
  have := Nat.ceil_lt_add_one (zero_le_one.trans h)
  linarith

theorem cut_price (big : M ≤ b) (wide : b ≤ m) : (cutWidth b m : ℝ) ≤ 2*Z b m :=
  rounded (z_one big wide)

theorem step_price (big : M ≤ b) (wide : b ≤ m) : (steps b m : ℝ) ≤ 2*L b m :=
  rounded (l_one big wide)

theorem ambient_price (pos : 0 < m) : (ambient m : ℝ) ≤ 2*Real.sqrt m := by
  apply rounded
  rw [← Real.sqrt_one]
  exact Real.sqrt_le_sqrt (by exact_mod_cast pos)

theorem chain_price (big : M ≤ b) (wide : b ≤ m) :
    (steps b m : ℝ) * ambient m ≤ 4*Z b m^2 := by
  have hp : 0 < (m:ℝ) := Nat.cast_pos.mpr ((positive big).trans_le wide)
  have hl := l_one big wide
  apply (mul_le_mul (step_price big wide) (ambient_price ((positive big).trans_le wide))
    (Nat.cast_nonneg _) (by linarith)).trans_eq
  rw [L]
  field_simp [Real.sqrt_pos.mpr hp]
  ring

theorem slot_price (b m : ℕ) : (slots b m : ℝ) * cutWidth b m ≤ 5*(b:ℝ) := by
  have h : slots b m * cutWidth b m ≤ 5*b := Nat.div_mul_le_self _ _
  exact_mod_cast h

theorem open_price (big : M ≤ b) (wide : b ≤ m) :
    (bits b m : ℝ) * ambient m ≤ 20*(call b m).work := by
  have z := zero_le_one.trans (z_one big wide)
  have slot : (slots b m : ℝ)*Z b m ≤ 5*(b:ℝ) :=
    (mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg _)).trans (slot_price _ _)
  rw [bits,Nat.cast_mul,mul_assoc]
  calc
    _ ≤ (slots b m : ℝ) * (4*Z b m^2) :=
      mul_le_mul_of_nonneg_left (chain_price big wide) (Nat.cast_nonneg _)
    _ = 4*((slots b m : ℝ)*Z b m)*Z b m := by ring
    _ ≤ 4*(5*(b:ℝ))*Z b m :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left slot (by norm_num)) z
    _ = _ := by rw [work_eq];ring

end Fourier.Staircase.Exchange.Budget
