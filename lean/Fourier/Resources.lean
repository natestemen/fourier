import Fourier.Frames

/-!
# From a legal recursive schedule to gate and live-space bounds

The input to this theorem is a *local* accounting certificate. The constructors
charge each occurrence separately, add gates, and reuse sibling workspace.
No constructor takes a bound on total time, depth, frame count or peak memory.
-/

noncomputable section
namespace Fourier

/-- A forest of computations, indexed by roots, total frame count, total gates
and peak live qubits. The parent retains its entire allocation during a call. -/
inductive Account (G S : ℝ) : List Frame → ℕ → ℕ → ℕ → Prop where
  | nil : Account G S [] 0 0 0
  | node {f : Frame} {cs fs : List Frame} {nc gc sc nf gf sf g s : ℕ}
      (pos : 0 < f.width) (rule : Children f cs)
      (gate : (g : ℝ) ≤ f.mass * G) (space : (s : ℝ) ≤ z f.width * S)
      (children : Account G S cs nc gc sc) (siblings : Account G S fs nf gf sf) :
      Account G S (f :: fs) (1 + nc + nf) (g + gc + gf) (max (s + sc) sf)

private theorem reserve_nonneg (f : Frame) : z f.width ≤ f.reserve := by
  have hr : 1 ≤ rank f.kind := by cases f.kind <;> norm_num [rank]
  exact le_mul_of_one_le_left (z_nonneg _) hr

/-- Count, work, and a peak bound parametrized by the largest sibling reservation. -/
theorem Account.bounds {G S : ℝ} {fs : List Frame} {n gates peak : ℕ}
    (a : Account G S fs n gates peak) (hg : 0 ≤ G) (hs : 0 ≤ S) :
    (n : ℝ) ≤ 2^21 * total fs ∧
    (gates : ℝ) ≤ 32 * total fs * G ∧
    ∀ R : ℝ, 0 ≤ R → (∀ f ∈ fs, f.reserve ≤ R) → (peak : ℝ) ≤ R*S := by
  induction a with
  | nil =>
    simp only [total, List.map_nil, List.sum_nil, Nat.cast_zero, mul_zero, zero_mul]
    exact ⟨le_rfl, le_rfl, fun _ h _ => mul_nonneg h hs⟩
  | @node f cs fs nc gc sc nf gf sf g s pos rule gate space _ _ ihc ihf =>
    have hc := rule.contract
    have htotal : total (f :: fs) = f.mass + total fs := by simp [total]
    rw [htotal]
    obtain ⟨cn, cg, cp⟩ := ihc
    obtain ⟨fn, fg, fp⟩ := ihf
    refine ⟨?_, ?_, ?_⟩
    · push_cast
      linarith only [cn, fn, hc, mass_lower f pos]
    · push_cast
      have wh := mul_le_mul_of_nonneg_right hc hg
      linarith only [cg, fg, gate, wh]
    · intro R hr all
      have bound := all f List.mem_cons_self
      have rem := cp (f.reserve - z f.width) (sub_nonneg.mpr (reserve_nonneg f))
        (fun c h => le_sub_iff_add_le.mpr (rule.stack c h))
      have rest := fp R hr (fun a ha => all a (List.mem_cons_of_mem _ ha))
      rw [Nat.cast_max, Nat.cast_add]
      apply max_le _ rest
      have whole := mul_le_mul_of_nonneg_right bound hs
      linarith only [space, rem, whole]

/-- The factors depending on size and on the requested error bits, respectively. -/
def sizeBits (n : ℕ) := 2 + Layout.ceilLog (n+1)
def logCost (n p k : ℕ) : ℝ :=
  (sizeBits n : ℝ)^54 * ((sizeBits n : ℝ) + p)^k

/-- The absolute constants absorb both the ambient factor 2 and the reciprocal
of the smallest frame coefficient. They must be independent of n and p. -/
def gateRate (n p : ℕ) (A : ℝ) := (n : ℝ)^(3/10 : ℝ) * (A * logCost n p 7)
def spaceRate (n p : ℕ) (B : ℝ) := (n : ℝ)^(3/5 : ℝ) * (B * logCost n p 6)

theorem resources {n p count gates peak : ℕ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (a : Account (gateRate n p A) (spaceRate n p B) [⟨.grid,n⟩] count gates peak) :
    (count : ℝ) ≤ 2^21 * (n : ℝ)^(6/5 : ℝ) ∧
    (gates : ℝ) ≤ 32 * (n : ℝ)^(3/2 : ℝ) * (A * logCost n p 7) ∧
    (peak : ℝ) ≤ 30 * n * (B * logCost n p 6) := by
  obtain ⟨hc, hg, hs⟩ := a.bounds (by unfold gateRate logCost; positivity)
    (by unfold spaceRate logCost; positivity)
  have h := hs (30 * z n) (mul_nonneg (by norm_num) (z_nonneg n)) (by
    intro f hf
    simp only [List.mem_singleton] at hf
    subst f
    exact le_rfl)
  simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, Frame.mass, coeff, one_mul, q] at hc hg
  refine ⟨hc, ?_, ?_⟩
  · unfold gateRate at hg
    rw [← mul_assoc, mul_assoc (32 : ℝ), ← Real.rpow_add_of_nonneg
      (Nat.cast_nonneg n) (by norm_num) (by norm_num),
      show (6/5:ℝ) + 3/10 = 3/2 by norm_num] at hg
    exact hg
  · unfold spaceRate z at h
    rw [← mul_assoc, mul_assoc (30 : ℝ), ← Real.rpow_add_of_nonneg
      (Nat.cast_nonneg n) (by norm_num) (by norm_num),
      show (2/5:ℝ) + 3/5 = 1 by norm_num, Real.rpow_one] at h
    exact h

end Fourier
