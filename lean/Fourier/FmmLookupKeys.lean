import Fourier.FmmShared
import Fourier.LookupCircuit

/-!
# Encoding the FMM parent test in the lookup key

Add three to both potentially negative box numbers. An additional
low bit marks exactly the requests whose parents are too far apart.
For offsets ±3 that bit is a parity bit or its negation, and for
offsets ±2 it is always zero. Ordering is preserved, so this removes
the post-lookup guard while retaining the cheaper two-run merge.
-/

namespace Fourier.Fmm.Band
variable {d : ℕ} (b : Band d)

def bump := (3 - b.offset).toNat

def reject (x : ℕ) :=
  if b.offset = 3 then 1 - b.index x % 2 else
  if b.offset = -3 then b.index x % 2 else 0

def sourceKey (y : ℕ) := 2*(b.index y + 3)
def requestKey (x : ℕ) := 2*(b.index x + b.bump) + b.reject x

theorem bump_le : b.bump ≤ 6 := by
  have := b.offset_set
  unfold bump
  omega

theorem reject_le (x : ℕ) : b.reject x ≤ 1 := by
  unfold reject
  split_ifs <;> omega

theorem match_iff (x y : ℕ) :
    b.sourceKey y = b.requestKey x ↔ b.Link x y := by
  rw [sourceKey,requestKey,Link,Far,box_next,box_next]
  have t := b.offset_set
  unfold bump reject index
  rcases t with h|h|h|h <;> rw [h] <;> norm_num <;> omega

theorem sourceKey_mono : Monotone b.sourceKey := by
  intro i j hij
  have h : b.index i ≤ b.index j := Nat.div_le_div_right hij
  unfold sourceKey
  omega

theorem requestKey_mono : Monotone b.requestKey := by
  intro i j hij
  have h : b.index i ≤ b.index j := Nat.div_le_div_right hij
  have := b.reject_le i
  rcases h.eq_or_lt with he|hl
  · simp [requestKey,reject,he]
  · unfold requestKey
    omega

theorem key_bound {x : ℕ} (hx : x < 2^d) :
    b.sourceKey x < 2^(d+4) ∧ b.requestKey x < 2^(d+4) := by
  have h : b.index x ≤ x := Nat.div_le_self _ _
  have := b.reject_le x
  have := b.bump_le
  rw [pow_add]
  unfold sourceKey requestKey
  omega

end Fourier.Fmm.Band
