import Fourier.StaircaseTreeSpace
import Fourier.StaircaseWeightLists

/-!
# Verifying storage transitions on the padded child lists

One extraction uses the same width for both children. Its Fourier child
uses this width as its ambient bound, and its permutation child retains
the prescribed cap.
-/

namespace Fourier.Staircase

private theorem copies_mem {c : Call} {r xs} (h : c ∈ copies r xs) : c ∈ xs := by
  obtain ⟨ys, hy, hc⟩ := List.mem_flatten.mp h
  exact (List.mem_replicate.mp hy).2 ▸ hc

private theorem extraction_size {c : Call} {N w : ℕ} (h : c ∈ extraction N w) :
    c.width = w ∧ c.ambient ≤ max w N := by
  simp only [extraction, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl <;> simp

private theorem block_size {c : Call} {N w k t : ℕ} (h : c ∈ block N w k t) :
    c.width ≤ w ∧ c.ambient ≤ max w N := by
  rcases List.mem_append.mp h with h | h
  · obtain ⟨hw,ha⟩ := extraction_size (copies_mem h)
    exact ⟨hw.le,ha⟩
  · obtain ⟨j,_,hj⟩ := List.mem_flatMap.mp (copies_mem h)
    obtain ⟨hw,ha⟩ := extraction_size hj
    have hd := Nat.div_le_self w (j+1)
    exact ⟨hw.le.trans hd,ha.trans (max_le_max hd le_rfl)⟩

private theorem block_shrink {x b : ℕ} (h : x ≤ b / M) : 100*x ≤ 51*b := by
  have h₁ := Nat.mul_le_mul_right M h
  have h₂ := Nat.div_mul_le_self b M
  have h₃ := Nat.mul_le_mul_left x (by decide : 2 ≤ M)
  omega

/-- Child legality includes an inherited bound on the ambient cap. -/
theorem Call.Budget.transition {f : Call} {cs : List Call} (h : f.Budget cs)
    {c : Call} (hc : c ∈ cs) :
    f.Child c ∧ c.ambient ≤ max f.ambient (2*f.width) := by
  induction h with
  | leaf => simp at hc
  | reorder _ order ih => exact ih (order.mem_iff.mpr hc)
  | «omit» _ sub ih => exact ih (sub.subset hc)
  | @fourier b N k _ =>
    rcases List.mem_append.mp hc with hc | hc
    · obtain ⟨hw,ha⟩ := block_size (copies_mem hc)
      refine ⟨Or.inl (block_shrink hw),ha.trans ?_⟩
      have := Nat.div_le_self b M
      change max (b / M) (2*b) ≤ max N (2*b)
      omega
    · simp only [List.mem_cons, List.not_mem_nil, or_false, or_self] at hc
      subst c
      exact ⟨Or.inr ⟨rfl,Or.inl ⟨rfl,rfl⟩⟩,le_max_right _ _⟩
  | @exchange b N k _ wide =>
    obtain ⟨hw,ha⟩ := block_size (copies_mem hc)
    refine ⟨Or.inl (block_shrink hw),ha.trans ?_⟩
    have := Nat.div_le_self b M
    change max (b / M) N ≤ max N (2*b)
    omega
  | perm _ left right =>
    simp only [List.mem_cons, List.not_mem_nil, or_false, or_self] at hc
    rcases hc with rfl | rfl | rfl
    · exact ⟨Or.inl left,le_max_left _ _⟩
    · exact ⟨Or.inl right,le_max_left _ _⟩
    · exact ⟨Or.inr ⟨rfl,Or.inr ⟨rfl,rfl⟩⟩,le_max_left _ _⟩
  | gather _ left right middle =>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl
    · exact ⟨Or.inl left,le_max_left _ _⟩
    · exact ⟨Or.inl right,le_max_left _ _⟩
    · exact ⟨Or.inl middle,le_max_left _ _⟩

theorem Call.Budget.child {f : Call} {cs : List Call} (h : f.Budget cs)
    {c : Call} (hc : c ∈ cs) : f.Child c :=
  (h.transition hc).1

/-- All descendants remain within the two public bounds of the root. -/
theorem Call.Budget.caps {f : Call} {cs : List Call} (h : f.Budget cs)
    {c : Call} (hc : c ∈ cs) {n : ℕ} (hw : f.width ≤ n) (ha : f.ambient ≤ 2*n) :
    c.width ≤ n ∧ c.ambient ≤ 2*n := by
  obtain ⟨hs,hm⟩ := h.transition hc
  refine ⟨?_,hm.trans (max_le ha (Nat.mul_le_mul_left _ hw))⟩
  rcases hs with hs | ⟨hs,_⟩ <;> omega

end Fourier.Staircase
