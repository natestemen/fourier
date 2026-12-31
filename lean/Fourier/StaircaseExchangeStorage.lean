import Fourier.StaircaseExchangeErase
import Fourier.StaircaseExchangeVolumes

/-!
# Charging the entire moving frontier

There are at most five times as many real slots in one bank as
there are virtual steps. Thus retaining a compressed diagram even
at every real vertex is affordable on the open arrays.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun
open Budget PanelScale Primary

variable {b m N : ℕ}

theorem real_slots (big : M ≤ b) (wide : b ≤ m) : slots b m ≤ 5*steps b m := by
  have pos := (positive big).trans_le wide
  have hp := Real.sqrt_pos.mpr (Nat.cast_pos (α := ℝ) |>.mpr pos)
  have z := Z_pos (positive big) pos
  have low : Z b m ≤ Real.sqrt m := by
    rw [← grid]
    exact mul_le_mul_of_nonneg_right
      (Real.rpow_le_rpow (by positivity) (Nat.cast_le.mpr wide) (by norm_num)) (by positivity)
  have small : Z b m ^ 2 ≤ (m:ℝ) :=
    (pow_le_pow_left₀ z.le low 2).trans_eq (Real.sq_sqrt (by positivity))
  have cap : (b:ℝ) ≤ L b m * Z b m := by
    rw [L,div_mul_eq_mul_div,le_div_iff₀ hp]
    apply le_of_mul_le_mul_right _ (pow_pos z 2)
    calc
      _ = ((b:ℝ) * Z b m ^ 2) * Real.sqrt m := by ring
      _ ≤ ((b:ℝ)*m) * Real.sqrt m := by gcongr
      _ = _ := by rw [← fifth];ring
  have s : (slots b m:ℝ)*Z b m ≤ 5*(b:ℝ) :=
    (mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg _)).trans (slot_price _ _)
  have t : (slots b m:ℝ) ≤ 5*(steps b m:ℝ) := by
    apply le_of_mul_le_mul_right _ z
    rw [mul_assoc]
    exact s.trans (mul_le_mul_of_nonneg_left
      (cap.trans (mul_le_mul_of_nonneg_right (Nat.le_ceil _) z.le)) (by norm_num))
  exact_mod_cast t

theorem bits_le (small : m ≤ 2*N) : sizeBits m ≤ 2*sizeBits N := by
  have h : Fourier.Layout.ceilLog (m+1) ≤ 1+Fourier.Layout.ceilLog (N+1) := by
    apply Fourier.Layout.ceilLog_le_iff.mpr
    rw [pow_add,pow_one]
    have := Fourier.Layout.ceilLog_cover (N+1)
    omega
  unfold sizeBits;omega

theorem file_bound (big : M ≤ b) (wide : b ≤ m) (small : m ≤ 2*N) :
    file m (slots b m) (steps b m) ≤ records b m*(44*sizeBits N) := by
  have len : 2*slots b m+steps b m ≤ 11*steps b m := by have := real_slots big wide;omega
  have chain : spineSize m (slots b m) (steps b m) ≤
      (steps b m*ambient m)*(44*sizeBits N) := by
    unfold spineSize vertexSize RectangleSchedule.UnitGrid.Chunks.Binary.width
    have a := bits_le small
    apply (Nat.mul_le_mul len (Nat.mul_le_mul_left (ambient m) (Nat.add_le_add a a))).trans
    exact le_of_eq (by ring)
  have p : 0 < 44*sizeBits N := by unfold sizeBits;omega
  have hits : 2*slots b m*steps b m ≤ Pending.size (bits b m) := by
    rw [Nat.mul_assoc,bits,Pending.size];omega
  rw [file]
  apply (Nat.add_le_add (hits.trans (Nat.le_mul_of_pos_right _ p)) chain).trans
  rw [← Nat.add_mul]
  exact Nat.mul_le_mul_right _ (by unfold records;omega)

end Fourier.Staircase.Exchange.OpenRun
