import Fourier.StaircaseExchangeCapacity
import Fourier.StaircaseExchangePhysical

/-!
# Public dimensions of the physical pending operation

Both virtual ties reuse the same word. The number of wires is linear
in the public width. This includes both banks and their two parity
qubits. The gate count includes swapping the entire padded banks.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Contents Secondary Young.Cut.Panel

variable {b m : ℕ}

theorem cut_positive (big : M ≤ b) (wide : b ≤ m) : 0 < Primary.cutWidth b m := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  exact Nat.ceil_pos.mpr (PanelScale.Z_pos hb (hb.trans_le wide))

theorem steps_fit (big : M ≤ b) (wide : b ≤ m) : Primary.steps b m ≤ Primary.cutWidth b m := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  have hm := hb.trans_le wide
  have z : PanelScale.Z b m ≤ Real.sqrt m := by
    rw [← PanelScale.grid]
    exact mul_le_mul_of_nonneg_right
      (Real.rpow_le_rpow (by positivity) (Nat.cast_le.mpr wide) (by norm_num)) (by positivity)
  apply Nat.ceil_mono
  rw [PanelScale.L,div_le_iff₀ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hm)),sq]
  exact mul_le_mul_of_nonneg_left z (PanelScale.Z_pos hb hm).le

theorem cut_fit (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) :
    Primary.cutWidth b m ≤ b := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  exact Nat.ceil_le.mpr (PanelScale.below hb (hb.trans_le wide) dense.le)

def slots (b m : ℕ) := capacity b (Primary.cutWidth b m)
def bits (b m : ℕ) := slots b m * Primary.steps b m
def pending (b m : ℕ) := Pending.word (slots b m) (Primary.steps b m)

theorem bits_fit (big : M ≤ b) (wide : b ≤ m) : bits b m ≤ 5*b :=
  (Nat.mul_le_mul_left _ (steps_fit big wide)).trans (Nat.div_mul_le_self _ _)

theorem pending_wires (big : M ≤ b) (wide : b ≤ m) :
    Pending.size (bits b m) ≤ 12*b := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  have h := bits_fit big wide
  unfold Pending.size
  omega

theorem pending_gates (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) :
    (pending b m).length ≤ 40*b := by
  have h := bits_fit big wide
  have q := (steps_fit big wide).trans (cut_fit big wide dense)
  rw [pending,Pending.word_cost,show Primary.steps b m * (7*slots b m+5) =
    7 * bits b m + 5 * Primary.steps b m by unfold bits; ring]
  omega

theorem pending_twice (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) :
    (exceptions (sweep (primary (blockWidth b) (Primary.cutWidth b m) (bands b)) (chunks b))).length *
      (pending b m).length ≤ 80*b := by
  rw [← List.length_map (f := exception),two_primary]
  change 2 * (pending b m).length ≤ _
  have h := pending_gates big wide dense
  omega

variable {N : ℕ} {P : Plan N} {t : Job} {A : Shapes P (blockWidth b) (chunks b)}

theorem slots_fit (big : M ≤ b) (wide : b ≤ m)
    (cov : Covers P (bands b) (chunks b) (volume A)) (inside : P.x+P.y ≤ b)
    (ht : t ∈ sweep (primary (blockWidth b) (Primary.cutWidth b m) (bands b)) (chunks b))
    (same : t.virtual) :
    (word A (Primary.cutWidth b m) t.left t.xs).length ≤ slots b m ∧
      (word A (Primary.cutWidth b m) t.right t.ys).length ≤ slots b m :=
  exceptional_capacity (cut_positive big wide) cov inside ht same

end Fourier.Staircase.Exchange
