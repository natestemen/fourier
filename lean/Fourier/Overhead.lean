import Fourier.Precision

/-!
# Size and precision factors in the public schedule

This file checks the arithmetic of the coarse local slot count in §6 of
`docs/qft/routing/finite-resources.md`. The count applies to one frame
before lowering rotations. It excludes the local slots of all its children.
The correspondence of these slot counts to emitted operations is a separate
circuit-level obligation.
-/

namespace Fourier
open Layout

set_option exponentiation.threshold 8192

/-- A child width cannot increase, including the same-width gather calls. -/
theorem Children.width_le {f fs} (h : Children f fs) {c : Frame} (hc : c ∈ fs) :
    c.width ≤ f.width := by
  induction h with
  | perm _ order ih => exact ih (order.mem_iff.mpr hc)
  | leaf => simp at hc
  | @split k b chunks slabs hb _ h₁ h₂ =>
    have s := schedule hb
    have hw : c.width ≤ w b := by
      rcases List.mem_append.mp hc with h | h
      · exact h₁.2 c h
      · exact (h₂.2 c h).trans s.small
    change c.width ≤ b
    have := s.half
    omega
  | @permutation b x y hs _ _ =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl <;> simp only <;> omega
  | @evenOdd b x y v hs _ _ hm =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl <;> simp only <;> omega

/-- Reachability through any number of the four call rules. -/
inductive Descends (root : Frame) : Frame → Prop where
  | rootNode : Descends root root
  | step {parent child : Frame} {children : List Frame}
      (prev : Descends root parent) (rule : Children parent children)
      (member : child ∈ children) : Descends root child

theorem Descends.width_le {f c : Frame} (h : Descends f c) : c.width ≤ f.width := by
  induction h with
  | rootNode => exact le_rfl
  | step _ rule member ih => exact (rule.width_le member).trans ih

/-- Count padded opposite crossings, suffix sweeps, primary conversions,
shuffle digits and the grouped secondary schedule before collecting powers. -/
def coarseSlots (b : ℕ) : ℕ :=
  512 * b^9 + b^2 * (9 * b^6 + 12 * b^4 + 100 * b^4 +
    (2 * (2 * b^3)^2 + 6 * b^2 * (4 * b^3)))

theorem coarseSlots_le {b : ℕ} (hb : 2 ^ 4096 < b) : coarseSlots b ≤ b^10 := by
  have hlarge : 665 ≤ b := le_trans (by decide : 665 ≤ 2^4096) hb.le
  have lower {k : ℕ} (hk : k ≤ 9) : b^k ≤ b^9 :=
    Nat.pow_le_pow_of_le (by omega) hk
  calc
    coarseSlots b = 512*b^9 + 17*b^8 + 24*b^7 + 112*b^6 := by unfold coarseSlots; ring
    _ ≤ 512*b^9 + 17*b^9 + 24*b^9 + 112*b^9 := by
      have a := lower (k := 8) (by decide)
      have c := lower (k := 7) (by decide)
      have d := lower (k := 6) (by decide)
      omega
    _ = 665*b^9 := by ring
    _ ≤ b*b^9 := Nat.mul_le_mul_right _ hlarge
    _ = b^10 := by ring

/-- Use the smaller direct count at and below the fixed base threshold. -/
def publicSlots (b : ℕ) : ℕ := if b ≤ 2^4096 then b^2 else coarseSlots b

theorem publicSlots_le (b : ℕ) : publicSlots b ≤ b^10 := by
  unfold publicSlots
  split
  · rcases b with _ | b
    · decide
    · exact Nat.pow_le_pow_right (Nat.succ_pos _) (by decide)
  · exact coarseSlots_le (by omega)

theorem size_log_bound {b n : ℕ} (h : b ≤ n) :
    1 + ceilLog (2*b) ≤ sizeBits n := by
  have h₁ : 2*b ≤ 2^(ceilLog (n+1) + 1) := by
    rw [Nat.pow_succ]
    have hc := ceilLog_cover (n+1)
    omega
  have h₂ := ceilLog_le_iff.mpr h₁
  unfold sizeBits
  omega

theorem precision_overhead {n p b r : ℕ} (hb : b ≤ n) (hr : r ≤ b^10) :
    sizeBits n + slotBits n p r ≤ 32 * (sizeBits n + p) := by
  have cover : n ≤ 2 ^ ceilLog (n + 1) := le_trans (Nat.le_succ _) (ceilLog_cover _)
  have hf : frameLog n ≤ 2 * ceilLog (n + 1) := by
    apply frameLog_le_iff.mpr
    refine (Nat.pow_le_pow_left cover 6).trans ?_
    rw [← Nat.pow_mul]
    exact Nat.pow_le_pow_of_le (by decide) (by omega)
  have hs : ceilLog r ≤ ceilLog (n + 1) * 10 := by
    apply ceilLog_le_iff.mpr
    rw [Nat.pow_mul]
    exact hr.trans (Nat.pow_le_pow_left (hb.trans cover) 10)
  unfold sizeBits slotBits frameBits
  omega

theorem schedule_overhead {n b : ℕ} (hpos : 0 < b) (hb : b ≤ n) :
    t b ^ 4 * J (t b) ^ 2 ≤ 2^1640 * sizeBits n ^ 54 := by
  have ht : t b ≤ sizeBits n := by rw [t_eq hpos]; exact size_log_bound hb
  unfold J
  rw [Nat.mul_pow, ← Nat.pow_mul 2 820 2, ← Nat.pow_mul (t b) 25 2,
      Nat.mul_left_comm, ← Nat.pow_add]
  exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left ht 54)

end Fourier
