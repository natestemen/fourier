import Fourier.StaircaseActiveControlSeed
import Fourier.StaircaseFourierSpectators

/-!
# A counter reservation in the retained tag

The two ties reuse the same register. Its size includes the two
original lengths, both clean answers and the entire subtraction tape.
Only the difference from the parent prefix is charged here.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open Budget CliffordT Primary

variable {N p m b d u s keep : ℕ}

abbrev digits (N : ℕ) := 2+sizeBits N

def enlarged (N b m d : ℕ) :=
  let w := digits N
  d+(w+w)+Counter.tape (bits b m) w+(w+w)

abbrev room (N p b m d u : ℕ) := workspace N p b m (enlarged N b m d) u

theorem same : width N p ((N+1)^4) m u d (Exchange.slots b m) (steps b m) (digits N) =
    room N p b m d u := by
  unfold room workspace width total Rect.total Rect.width Prefix.full Prefix.size enlarged bits
  ring

theorem tag_bound (big : M ≤ b) (wide : b ≤ m)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6)) :
    enlarged N b m d + 1 ≤ keep + records b m*((s+108)*(sizeBits N+p)^6) := by
  have le := Nat.mul_le_mul_right (digits N) (bits_fit big wide)
  have h : 1 ≤ b := (by decide : 1 ≤ M).trans big
  have hb : 2*b ≤ records b m := by unfold records;omega
  have hd : digits N ≤ 2*(sizeBits N+p)^6 := by
    apply le_trans _ (Nat.mul_le_mul_left 2 (Nat.le_self_pow (by decide) _))
    unfold digits sizeBits
    omega
  have h1 := Nat.mul_le_mul_right (digits N) h
  have h2 := Nat.mul_le_mul (show b ≤ records b m by omega) hd
  unfold enlarged Counter.tape
  dsimp only
  rw [show bits b m * (5*digits N) = 5*(bits b m*digits N) by ring, Nat.add_mul s,
    Nat.mul_add (records b m)]
  simp only [Nat.mul_assoc,Nat.one_mul] at le h1 h2 tag ⊢
  rw [Nat.mul_left_comm (records b m) 2] at h2
  rw [Nat.mul_left_comm (records b m) 108]
  omega

theorem live (K : Synthesis.Routine) (small : m ≤ 2*N) (big : M ≤ b) (wide : b ≤ m)
    (tag : d+1 ≤ keep + records b m*(s*(sizeBits N+p)^6)) :
    room N p b m d u - keep ≤ records b m*(wireRate u (s+108)*(sizeBits N+p)^6) :=
  incremental K small big wide (tag_bound big wide tag)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
