import Fourier.FmmFractionTerm

/-!
# The box logarithm's binary bin is obtained from one bit

At offset magnitude 3 the center is always in the upper bin. At
magnitude 2 the threshold is the leading bit of the odd local word,
or its complement for the negative direction. At level zero the two
directions coincide exactly on the threshold.
-/

namespace Fourier.Fmm.Band
variable {d : ℕ} (b : Band d) (z : ℕ)

def centerSign : ℤ := if b.offset < 0 then -1 else 1

def pivot := (2*(z % b.scale)+1) / b.scale

def extra :=
  if b.1.val = 0 then 1 else
  if b.offset = 2 then b.pivot z else
  if b.offset = -2 then 1 - b.pivot z else 1

theorem oriented : |b.center z| = b.centerSign * b.center z := by
  have h := abs_lt.mp (b.offset_bound z)
  have hp := b.scale_pos
  unfold centerSign center
  rcases b.offset_set with e|e|e|e <;> rw [e] <;> norm_num
  all_goals
    first | omega | rw [abs_of_nonpos (by omega)]; ring

theorem pivot_le : b.pivot z ≤ 1 := by
  have h := Nat.mod_lt z b.scale_pos
  have : b.pivot z < 2 := (Nat.div_lt_iff_lt_mul b.scale_pos).mpr (by omega)
  omega

theorem pivot_eq : b.pivot z = 1 ↔ b.scale ≤ 2*(z % b.scale)+1 := by
  have h := b.pivot_le z
  have e : 1 ≤ b.pivot z ↔ b.scale ≤ 2*(z % b.scale)+1 := by
    rw [pivot,Nat.le_div_iff_mul_le b.scale_pos,one_mul]
  omega

theorem extra_le : b.extra z ≤ 1 := by
  have := b.pivot_le z
  unfold extra
  split_ifs <;> omega

theorem cutoff : b.extra z = 1 ↔ 4*b.scale ≤ (b.center z).natAbs := by
  rw [←Int.ofNat_le,Int.natCast_natAbs,oriented,center,localOffset,centerSign,extra]
  have hp := b.scale_pos
  have hl := Nat.mod_lt z hp
  have hi := b.pivot_le z
  have he := b.pivot_eq z
  by_cases t : b.1.val = 0
  · have e : b.scale = 1 := by simp [scale,t]
    rw [if_pos t]
    rcases b.offset_set with h|h|h|h <;> rw [h] <;> norm_num <;> omega
  · have e : ∃ m, b.scale = m*2 := by
      obtain ⟨r,hr⟩ := Nat.exists_eq_succ_of_ne_zero t
      exact ⟨2^r,by rw [scale,hr,pow_succ]⟩
    obtain ⟨m,hm⟩ := e
    rw [if_neg t]
    rcases b.offset_set with h|h|h|h <;> rw [h] <;> norm_num <;> omega

theorem bin_eq : b.bin z = b.1.val + 1 + b.extra z := by
  have hb : 3*b.scale ≤ (b.center z).natAbs ∧ (b.center z).natAbs ≤ 7*b.scale := by
    have h := b.center_bounds z
    rw [←Int.natCast_natAbs] at h
    exact_mod_cast h
  have hp := b.scale_pos
  have hc := b.cutoff z
  have he := b.extra_le z
  unfold bin
  rw [Nat.log2_eq_iff (by omega)]
  have t : b.extra z = 0 ∨ b.extra z = 1 := by omega
  rcases t with t|t <;> rw [t] <;> simp only [Nat.add_zero,pow_succ] <;>
    unfold scale at * <;> omega

theorem scale_bin : (2:ℤ)^b.bin z = 2*b.scale*(1+(b.extra z:ℤ)) := by
  have he := b.extra_le z
  rw [bin_eq,pow_add,pow_succ,scale]
  have t : b.extra z = 0 ∨ b.extra z = 1 := by omega
  rcases t with t|t <;> rw [t] <;> push_cast <;> ring

end Fourier.Fmm.Band
