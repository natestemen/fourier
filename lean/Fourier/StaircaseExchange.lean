import Fourier.StaircaseExchangeTie
import Fourier.StaircaseTreeLocal

/-!
# The large stable exchange on a Young interval

The primary sweep uses two virtual ties in total. Each uses a single
ordinary sweep at the same public scales with no same-sign job.
The bisection or tableau action invoking the exchange may leave a
prefix and suffix outside the two adjacent intervals. All indices
are restored before those registers are used again.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Contents Young Carrier.Circuit Contents.Reading.Bank
open Young.Cut.Panel (Plan)

variable {N v j s z l : ℕ} {P : Plan N} {B : Shape N}

def apply (B : Shape N) (P : Plan N) (v j s z l : ℕ) (pos : 0 < l) :=
  ranked B P v j (virtual B v j s l pos) z (clamp v z) (primary v z s)

theorem apply_exact (pos : 0 < l) (stop : s = ranks v) (cap : P.x+P.y ≤ v*j)
    (z : ℕ) (u : Tableau B → ℂ) :
    apply B P v j s z l pos u = put (Reading.Bank.blank _) (young B P.perm u) :=
  ranked_clean cap (primary_regular v z s) (by rw [primary_keys,stop])
    (fun _ _ _ => virtual_exact B pos stop j) z u

def blockWidth (b : ℕ) := b / M
def chunks (b : ℕ) := b / blockWidth b + 1
def bands (b : ℕ) := (blockWidth b).log2 + 1

variable {b m : ℕ}

theorem block_pos (big : M ≤ b) : 0 < blockWidth b :=
  (Nat.le_div_iff_mul_le (by decide : 0 < M)).mpr (by simpa)

theorem band_cover (b : ℕ) : blockWidth b < 2^bands b := Nat.lt_log2_self

theorem chunk_cover (big : M ≤ b) : b ≤ blockWidth b * chunks b := by
  rw [chunks]
  exact (Nat.lt_mul_div_succ b (block_pos big)).le

theorem spacing_pos (big : M ≤ b) (wide : b ≤ m) : 0 < Primary.steps b m := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  have hm := hb.trans_le wide
  exact Nat.ceil_pos.mpr (div_pos (pow_pos (PanelScale.Z_pos hb hm) _)
    (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hm)))

theorem bin_separation (big : M ≤ b) (wide : b ≤ m) :
    blockWidth b < Primary.cutWidth b m ^ 2 := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  have hz := PanelScale.Z_pos hb (hb.trans_le wide)
  have le : (b:ℝ) ≤ (Primary.cutWidth b m : ℝ)^2 :=
    (PanelScale.above wide).trans (pow_le_pow_left₀ hz.le (Nat.le_ceil _) _)
  exact (Nat.div_lt_self hb (by decide : 1 < M)).trans_le (by exact_mod_cast le)

def large (B : Shape N) (P : Plan N) (b m : ℕ) (big : M ≤ b) (wide : b ≤ m) :=
  apply B P (blockWidth b) (chunks b) (bands b) (Primary.cutWidth b m) (Primary.steps b m)
    (spacing_pos big wide)

theorem large_exact (big : M ≤ b) (wide : b ≤ m) (cap : P.x+P.y ≤ b)
    (u : Tableau B → ℂ) :
    large B P b m big wide u = put (Reading.Bank.blank _) (young B P.perm u) :=
  apply_exact (spacing_pos big wide) rfl (cap.trans (chunk_cover big)) _ u

end Fourier.Staircase.Exchange
