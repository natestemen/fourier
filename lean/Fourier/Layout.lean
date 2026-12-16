import Std

/-!
The public integer layout of the batched Young transform.
See `docs/qft/routing/finite-resources.md`, equations (2) and (3).

All counts are natural numbers. The factor 32 in the packing condition
is the square of the multiplier in 4 sqrt(2w) ≤ u. The powers at the
cutoff are evaluated by Lean's kernel.
-/

namespace Fourier.Layout

set_option exponentiation.threshold 8192
set_option maxRecDepth 8192

def M : Nat := 2 ^ 160

/-- For b > 0, this is 1 + ⌈log₂(2b)⌉. -/
def t (b : Nat) : Nat := (2 * b - 1).log2 + 2

def J (s : Nat) : Nat := 2 ^ 820 * s ^ 25

def w (b : Nat) : Nat := b / M

def u (b : Nat) : Nat := (w b + J (t b) - 1) / J (t b)

/-- The dyadic bin certifies the logarithmic rounding without real arithmetic. -/
theorem log_bin {b : Nat} (hb : 0 < b) :
    2 ^ (t b - 2) < 2 * b ∧ 2 * b ≤ 2 ^ (t b - 1) := by
  have h := Nat.log2_self_le (n := 2 * b - 1) (by omega)
  have h' := Nat.lt_log2_self (n := 2 * b - 1)
  unfold t
  rw [Nat.add_sub_cancel, show (2 * b - 1).log2 + 2 - 1 = (2 * b - 1).log2 + 1 by omega]
  omega

/-- A rational comparison at the first scale suffices at every larger scale. -/
private theorem scale_step {s : Nat} (hs : 4099 ≤ s) :
    (s + 1) ^ 50 ≤ 2 * s ^ 50 := by
  have h : 4099 * (s + 1) ≤ 4100 * s := by omega
  have h' : 4100 ^ 50 ≤ 2 * 4099 ^ 50 := by decide
  apply Nat.le_of_mul_le_mul_left (c := 4099 ^ 50) _ (by decide)
  calc
    _ = (4099 * (s + 1)) ^ 50 := (Nat.mul_pow ..).symm
    _ ≤ (4100 * s) ^ 50 := Nat.pow_le_pow_left h _
    _ = 4100 ^ 50 * s ^ 50 := Nat.mul_pow ..
    _ ≤ 2 * 4099 ^ 50 * s ^ 50 := Nat.mul_le_mul_right _ h'
    _ = _ := by ac_rfl

theorem slab_growth {s : Nat} (hs : 4099 ≤ s) :
    32 * J s ^ 2 ≤ 2 ^ (s - 163) := by
  induction s with
  | zero => omega
  | succ s ih =>
    by_cases ht : 4099 ≤ s
    · exact nextScale ht (ih ht)
    · have h : s = 4098 := by omega
      subst s
      unfold J
      decide
where
  nextScale {s : Nat} (hs : 4099 ≤ s) (ih : 32 * J s ^ 2 ≤ 2 ^ (s - 163)) :
      32 * J (s+1) ^ 2 ≤ 2 ^ (s+1 - 163) := by
    have square (a : Nat) : J a ^ 2 = (2 ^ 820) ^ 2 * a ^ 50 := by
      unfold J
      rw [Nat.mul_pow, ← Nat.pow_mul a 25 2]
    rw [square] at ih ⊢
    calc
      _ ≤ 32 * ((2 ^ 820) ^ 2 * (2 * s ^ 50)) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (scale_step hs))
      _ = 32 * ((2 ^ 820) ^ 2 * s ^ 50) * 2 := by ac_rfl
      _ ≤ 2 ^ (s - 163) * 2 := Nat.mul_le_mul_right _ ih
      _ = 2 ^ (s + 1 - 163) := by
        rw [show s + 1 - 163 = (s - 163) + 1 by omega, Nat.pow_succ]

/-- Bounds on ceil(w/j), including its use in the packed slab budget. -/
private theorem rounded {a j : Nat} (hj : 1 ≤ j) (ha : 32 * j ^ 2 ≤ a) :
    let v := (a + j - 1) / j
    a ≤ v * j ∧ v * j ≤ 2 * a ∧ v ≤ a ∧ 32 * a ≤ v ^ 2 := by
  let v := (a + j - 1) / j
  have hja := Nat.le_self_pow (n := 2) (by decide) j
  have hcover : a ≤ v * j := by
    have h := Nat.lt_mul_div_succ (a + j - 1) hj
    rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm j] at h
    unfold v
    omega
  have hround : v * j ≤ 2 * a := by
    have h := Nat.div_mul_le_self (a + j - 1) j
    unfold v
    omega
  have hsmall : v ≤ a := by
    apply Nat.le_of_lt_succ
    apply (Nat.div_lt_iff_lt_mul hj).2
    rw [Nat.succ_mul]
    have h := Nat.le_mul_of_pos_right a hj
    omega
  refine ⟨hcover, hround, hsmall, ?_⟩
  apply Nat.le_of_mul_le_mul_right (c := j ^ 2) _ (Nat.pow_pos hj)
  calc
    32 * a * j ^ 2 = a * (32 * j ^ 2) := by ac_rfl
    _ ≤ a * a := Nat.mul_le_mul_left _ ha
    _ = a ^ 2 := (Nat.pow_two _).symm
    _ ≤ (v * j) ^ 2 := Nat.pow_le_pow_left hcover _
    _ = _ := Nat.mul_pow ..

structure Schedule (b : Nat) : Prop where
  t_min : 4099 ≤ t b
  jt : t b ≤ J (t b)
  wide : 32 * J (t b) ^ 2 ≤ w b
  pack : 32 * w b ≤ u b ^ 2
  cover : w b ≤ u b * J (t b)
  small : u b ≤ w b
  chunk : w b * M ≤ b
  slab : u b * M * J (t b) ≤ 2 * b
  half : 2 * w b ≤ b

theorem schedule {b : Nat} (hb : 2 ^ 4096 < b) : Schedule b := by
  have hmin : 4099 ≤ t b := by
    have h : 4097 ≤ (2 * b - 1).log2 := by
      apply (Nat.le_log2 (by omega)).2
      rw [show 4097 = 4096 + 1 by decide, Nat.pow_succ]
      omega
    exact Nat.add_le_add_right h 2
  have hj : t b ≤ J (t b) :=
    Nat.le_trans (Nat.le_self_pow (n := 25) (by decide) _)
      (Nat.le_mul_of_pos_left _ (Nat.pow_pos (by decide)))
  have hw : 32 * J (t b) ^ 2 ≤ w b := by
    apply Nat.le_trans (slab_growth hmin)
    apply (Nat.le_div_iff_mul_le (k := M) (by decide)).2
    unfold M
    rw [← Nat.pow_add, show t b - 163 + 160 = t b - 3 by omega]
    have h := (log_bin (b := b) (by omega)).1
    rw [show t b - 2 = (t b - 3) + 1 by omega, Nat.pow_succ] at h
    omega
  obtain ⟨hc, hr, hs, hp⟩ := rounded (by omega) hw
  have hchunk : w b * M ≤ b := Nat.div_mul_le_self b M
  refine ⟨hmin, hj, hw, hp, hc, hs, hchunk, ?_, ?_⟩
  · calc
      _ = u b * J (t b) * M := Nat.mul_right_comm ..
      _ ≤ 2 * w b * M := Nat.mul_le_mul_right _ hr
      _ = 2 * (w b * M) := Nat.mul_assoc ..
      _ ≤ 2 * b := Nat.mul_le_mul_left _ hchunk
  · rw [Nat.mul_comm]
    exact Nat.le_trans (Nat.mul_le_mul_left _ (show 2 ≤ M by decide)) hchunk

/-! ## Counting rounded chunks and carrier calls

The arithmetic below uses one extraction or adjoint as the unit. The
combinatorial claim that the circuit makes no other calls is a separate
obligation. In particular the last term counts one change per band **per
grouped stage**, not one per individual crossing.
-/

theorem Schedule.w_pos {b : Nat} (h : Schedule b) : 1 ≤ w b := by
  have jt := h.jt
  have ht := h.t_min
  have hw := h.wide
  have hj := Nat.le_self_pow (n := 2) (by decide) (J (t b))
  omega

theorem Schedule.u_pos {b : Nat} (h : Schedule b) : 1 ≤ u b := by
  have hp := h.pack
  have hw := h.w_pos
  by_cases hu : u b = 0
  · rw [hu] at hp
    omega
  · omega

/-- The rounded number of chunks on one axis, including a final partial chunk. -/
def chunks (b : Nat) := (b + w b - 1) / w b

theorem Schedule.chunk_count {b : Nat} (h : Schedule b) : chunks b ≤ 2 * M := by
  have hw := h.w_pos
  have hl : b ≤ 2 * M * w b := by
    calc
      b ≤ M * (w b + 1) := Nat.le_of_lt (Nat.lt_mul_div_succ b (show 0 < M by decide))
      _ ≤ M * (2 * w b) := Nat.mul_le_mul_left _ (by omega)
      _ = _ := by ac_rfl
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul hw).2
  rw [Nat.succ_mul]
  omega

/-- Four calls to save and restore each chunk on each of two axes. -/
def chunkCalls (b : Nat) := 4 * (2 * chunks b)

theorem Schedule.chunk_calls {b : Nat} (h : Schedule b) : chunkCalls b ≤ 16 * M := by
  have hc := h.chunk_count
  unfold chunkCalls
  omega

/-- Primary seed changes, the two lists of secondary chunks, and all stages. -/
def perEncounter (s j : Nat) :=
  8 * (2 * j + 1) + 8 * j + (s ^ 2 + 4 * s + 1) * (4 * j * s)

theorem encounter_bound {s j : Nat} (hs : 1 ≤ s) (hj : 1 ≤ j) :
    perEncounter s j ≤ 56 * j * s ^ 3 := by
  have h1 : s ^ 2 + 4 * s + 1 ≤ 6 * s ^ 2 := by
    have h := Nat.le_self_pow (n := 2) (by decide) s
    omega
  have h2 : 8 * (2 * j + 1) + 8 * j ≤ 32 * j * s ^ 3 := by
    exact Nat.le_trans (show 8 * (2 * j + 1) + 8 * j ≤ 32 * j by omega)
      (Nat.le_mul_of_pos_right _ (Nat.pow_pos hs))
  have h3 : (s ^ 2 + 4 * s + 1) * (4 * j * s) ≤ 24 * j * s ^ 3 := by
    apply Nat.le_trans (Nat.mul_le_mul_right _ h1)
    rw [show 24 = (6 : Nat) * 4 by decide, Nat.pow_succ s 2]
    exact Nat.le_of_eq (by ac_rfl)
  unfold perEncounter
  calc
    _ ≤ 32 * j * s ^ 3 + 24 * j * s ^ 3 := Nat.add_le_add h2 h3
    _ = 56 * j * s ^ 3 := by rw [← Nat.add_mul, ← Nat.add_mul]

def slabCalls (b : Nat) :=
  (chunks b * t b) ^ 2 * perEncounter (t b) (J (t b))

private theorem slab_product (m s j : Nat) :
    (2 * m * s) ^ 2 * (56 * j * s ^ 3) = 224 * m ^ 2 * s ^ 5 * j := by
  rw [Nat.mul_pow, Nat.mul_pow, show 224 = (2 : Nat) ^ 2 * 56 by decide,
    show s ^ 5 = s ^ 2 * s ^ 3 from Nat.pow_add s 2 3]
  ac_rfl

theorem Schedule.slab_calls {b : Nat} (h : Schedule b) :
    slabCalls b ≤ 224 * M ^ 2 * t b ^ 5 * J (t b) := by
  have hs := h.t_min
  have hj := h.jt
  have h1 := Nat.pow_le_pow_left (Nat.mul_le_mul_right (t b) h.chunk_count) 2
  have h2 := encounter_bound (s := t b) (j := J (t b)) (by omega) (by omega)
  apply Nat.le_trans (Nat.mul_le_mul h1 h2)
  exact Nat.le_of_eq (slab_product M (t b) (J (t b)))


/-! ## Exact binary precision indices -/

/-- The least nonnegative binary exponent covering r, including r = 0. -/
def ceilLog (r : Nat) := if r ≤ 1 then 0 else (r - 1).log2 + 1

theorem ceilLog_le_iff {r k : Nat} : ceilLog r ≤ k ↔ r ≤ 2 ^ k := by
  unfold ceilLog
  split
  · have h := Nat.one_le_two_pow (n := k)
    omega
  · have h := Nat.log2_lt (n := r - 1) (k := k) (by omega)
    omega

theorem ceilLog_cover (r : Nat) : r ≤ 2 ^ ceilLog r :=
  ceilLog_le_iff.mp (Nat.le_refl _)

theorem t_eq {b : Nat} (hb : 0 < b) : t b = 1 + ceilLog (2 * b) := by
  unfold t ceilLog
  split <;> omega

/-- The integer ceiling of (6/5) log₂ n for positive n. -/
def frameLog (n : Nat) := (ceilLog (n ^ 6) + 4) / 5

theorem frameLog_le_iff {n k : Nat} : frameLog n ≤ k ↔ n ^ 6 ≤ 2 ^ (5 * k) := by
  rw [← ceilLog_le_iff]
  unfold frameLog
  omega

theorem frameLog_cover (n : Nat) : n ^ 6 ≤ 2 ^ (5 * frameLog n) :=
  frameLog_le_iff.mp (Nat.le_refl _)

end Fourier.Layout
