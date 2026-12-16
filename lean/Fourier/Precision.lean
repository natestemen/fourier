import Fourier.Hybrid
import Fourier.Resources

/-!
# Dyadic error allocation

A list of local calls is grouped by recursion frame for counting only.
The order used in the hybrid estimate is always the original chronology.
-/

noncomputable section
namespace Fourier

open Layout Hybrid

def frameBits (n p : ℕ) := p + 22 + frameLog n
def slotBits (n p r : ℕ) := frameBits n p + ceilLog r
def tol (p : ℕ) : ℝ := 1 / 2^p

theorem tol_nonneg (p : ℕ) : 0 ≤ tol p := by unfold tol; positivity

theorem frame_cover (n : ℕ) : q n ≤ (2:ℝ)^frameLog n := by
  have hc : (n:ℝ)^6 ≤ (2:ℝ)^(5 * frameLog n) := by exact_mod_cast frameLog_cover n
  by_contra! h
  have hp := pow_lt_pow_left₀ h (by positivity) (show (5 : ℕ) ≠ 0 by decide)
  unfold q at hp
  have he : ((n:ℝ)^(6 / 5 : ℝ))^(5 : ℕ) = (n:ℝ)^6 := by
    rw [← Real.rpow_mul_natCast (Nat.cast_nonneg n), ← Real.rpow_natCast (n:ℝ) 6]
    norm_num
  rw [he, ← pow_mul, Nat.mul_comm (frameLog n)] at hp
  exact (not_lt_of_ge hc) hp

theorem slot_sum (n p r : ℕ) : (r : ℝ) * tol (slotBits n p r) ≤ tol (frameBits n p) := by
  have hr : (r:ℝ) ≤ 2 ^ ceilLog r := by exact_mod_cast ceilLog_cover r
  refine (mul_le_mul_of_nonneg_right hr (tol_nonneg _)).trans ?_
  unfold tol slotBits
  rw [pow_add, mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

theorem frame_sum {n p count : ℕ} (h : (count:ℝ) ≤ 2^21 * q n) :
    (count:ℝ) * tol (frameBits n p) ≤ tol p / 2 := by
  have cap := h.trans (mul_le_mul_of_nonneg_left (frame_cover n) (by norm_num))
  refine (mul_le_mul_of_nonneg_right cap (tol_nonneg _)).trans ?_
  unfold tol frameBits
  rw [pow_add, pow_add, mul_one_div, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  exact le_of_eq (by ring)

variable {E : Type*} [NormedAddCommGroup E]

/-- Exact routing and bookkeeping have a gate cost but consume no precision.
The public allowance r may include padding and masked occurrences. -/
def Within (n p : ℕ) (ss : List (Step E)) (r : ℕ) : Prop :=
  ∃ paid exacts : List (Step E), ss.Perm (paid ++ exacts) ∧ paid.length ≤ r ∧
    (∀ u ∈ paid, u.tolerance ≤ tol (slotBits n p r)) ∧
    (∀ u ∈ exacts, u.tolerance = 0)

theorem Within.bound {n p r : ℕ} {ss : List (Step E)} (a : Within n p ss r) :
    budget ss ≤ tol (frameBits n p) := by
  obtain ⟨paid, exacts, order, size, acc, zero⟩ := a
  have paid_le := (budget_le_of_tolerances acc).trans
    ((mul_le_mul_of_nonneg_right (Nat.cast_le.mpr size) (tol_nonneg _)).trans
      (slot_sum n p r))
  have no_error : budget exacts ≤ 0 := by
    simpa using budget_le_of_tolerances (ss := exacts) (ξ := 0)
      (fun u hu => le_of_eq (zero u hu))
  have regroup : budget ss = budget paid + budget exacts := by
    unfold budget
    rw [(order.map Step.tolerance).sum_eq, List.map_append, List.sum_append]
  rw [regroup]
  exact (add_le_add paid_le no_error).trans (le_of_eq (add_zero _))

/-- One group per frame. A group can be empty. Its local maps include
only nonrecursive operations, including each reverse occurrence. -/
structure Allocation (n p count : ℕ) (ss : List (Step E)) where
  groups : List (List (Step E))
  size : groups.length = count
  cover : ss.Perm groups.flatten
  localAccuracy : ∀ group ∈ groups, ∃ r, Within n p group r

theorem Allocation.budget_bound {n p count : ℕ} {ss : List (Step E)}
    (a : Allocation n p count ss) (h : (count:ℝ) ≤ 2^21 * q n) :
    budget ss ≤ tol p / 2 := by
  rw [groupedBudget a.cover]
  have hf : ∀ x ∈ a.groups.map budget, x ≤ tol (frameBits n p) := by
    intro x hx
    obtain ⟨g, hm, rfl⟩ := List.mem_map.mp hx
    obtain ⟨_, acc⟩ := a.localAccuracy g hm
    exact acc.bound
  have sum := List.sum_le_card_nsmul (a.groups.map budget) _ hf
  rw [List.length_map, a.size, nsmul_eq_mul] at sum
  exact sum.trans (frame_sum h)

end Fourier
