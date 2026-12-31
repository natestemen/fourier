import Fourier.StaircaseExchangeScales

/-!
# Weighted operation and live-record counts

The ordinary streams, all four open sweeps, and the two pending
Clifford words have separate charges. The real-record banks and
the temporary virtual chain are retained during an active exchange,
so they are added in the space count. The two virtual ties are serial.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open Primary PanelScale

variable {b m : ℕ}

def regular (b : ℕ) := Stream.count b + 2*Stream.activeCount b

def volume (b m : ℕ) :=
  regular b*cutWidth b m + 8*bits b m*ambient m + 2*(pending b m).length

def records (b m : ℕ) :=
  2*b + 2*(slots b m*cutWidth b m) + steps b m*ambient m + Pending.size (bits b m) +
    2*cutWidth b m

def factor : ℝ := 1040*(M:ℝ) + 240

theorem regular_eq (b : ℕ) : regular b = 520*M*b := by
  unfold regular Stream.count Stream.activeCount
  ring

theorem work_lower (big : M ≤ b) (wide : b ≤ m) : (b:ℝ) ≤ (call b m).work := by
  rw [work_eq]
  exact le_mul_of_one_le_right (Nat.cast_nonneg _) (z_one big wide)

theorem regular_price (big : M ≤ b) (wide : b ≤ m) :
    (regular b : ℝ)*cutWidth b m ≤ 1040*(M:ℝ)*(call b m).work := by
  apply (mul_le_mul_of_nonneg_left (cut_price big wide) (Nat.cast_nonneg _)).trans_eq
  rw [regular_eq,work_eq];push_cast;ring

theorem volume_bound (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8) :
    (volume b m : ℝ) ≤ factor * (call b m).work := by
  have hp : ((pending b m).length : ℝ) ≤ 40*(b:ℝ) := by
    exact_mod_cast pending_gates big wide dense
  rw [volume,factor]
  push_cast
  linarith only [regular_price big wide,open_price big wide,hp,work_lower big wide]

theorem record_bound (big : M ≤ b) (wide : b ≤ m) :
    (records b m : ℝ) ≤ 32*(call b m).live := by
  have pending : (Pending.size (bits b m) : ℝ) ≤ 12*(b:ℝ) := by
    exact_mod_cast pending_wires big wide
  have hz : Z b m ≤ Z b m^2 := by
    rw [sq]; exact le_mul_of_one_le_right (zero_le_one.trans (z_one big wide)) (z_one big wide)
  rw [records,live_eq]
  push_cast at pending ⊢
  linarith only [slot_price b m,chain_price big wide,PanelScale.above wide,pending,
    cut_price big wide,hz]

theorem regular_slots {N n₁ n₂ : ℕ} {P : Young.Cut.Panel.Plan N}
    {P₁ : Young.Cut.Panel.Plan n₁} {P₂ : Young.Cut.Panel.Plan n₂} {x : ℕ}
    (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (A : Secondary.Shapes P (blockWidth b) (chunks b))
    (B : Secondary.Shapes P₁ (blockWidth b) (chunks b))
    (C : Secondary.Shapes P₂ (blockWidth b) (chunks b)) :
    (Stream.outer b m x A).length + (Stream.inner b x B).length +
      (Stream.inner b x C).length = regular b := by
  rw [Stream.outer_length hx big wide,Stream.inner_length hx big,Stream.inner_length hx big,
    regular,two_mul,Nat.add_assoc]

end Fourier.Staircase.Exchange.Budget
