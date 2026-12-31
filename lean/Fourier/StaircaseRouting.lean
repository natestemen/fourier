import Fourier.Layout
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Routing through a shared bank

The bank has `s` records and each operation requests at most `k` of them.
One group covers the largest power of two `m` with `m*k ≤ s`.
The group scan and stack counts below include the root, whose bank can
be larger than `m*k`. Each pair of children runs serially in the same
prefix. The counts depend only on the capacities.
-/

namespace Fourier.Staircase.Routing

def height (s k : ℕ) := (s / k).log2
def span (s k : ℕ) := 2 ^ height s k
def groups (s k e : ℕ) := (e + span s k - 1) / span s k

theorem span_pos (s k : ℕ) : 0 < span s k := Nat.pow_pos (by decide)

theorem height_bits {s k : ℕ} (hk : 0 < k) (hs : k ≤ s) :
    height s k + 1 ≤ Layout.ceilLog (s + 1) := by
  have hp : 0 < s / k := (Nat.le_div_iff_mul_le hk).mpr (by simpa)
  have hs' := Nat.div_le_self s k
  have hc := Layout.ceilLog_cover (s+1)
  exact (Nat.log2_lt (n := s/k) (by omega)).mpr (by omega)

theorem span_bounds {s k : ℕ} (hk : 0 < k) (hs : k ≤ s) :
    span s k * k ≤ s ∧ s < 2 * (span s k * k) := by
  have hp : 0 < s / k := (Nat.le_div_iff_mul_le hk).mpr (by simpa)
  constructor
  · exact (Nat.le_div_iff_mul_le hk).mp (Nat.log2_self_le (by omega))
  · have ht := Nat.lt_log2_self (n := s / k)
    rw [pow_succ] at ht
    have := (Nat.div_lt_iff_lt_mul hk).mp ht
    unfold span height
    rwa [mul_comm (2^_), mul_assoc] at this

theorem group_cover (s k e : ℕ) :
    e ≤ groups s k e * span s k ∧ groups s k e * span s k < e + span s k := by
  have hp := span_pos s k
  have hlo := Nat.lt_mul_div_succ (e + span s k - 1) hp
  have hhi := Nat.div_mul_le_self (e + span s k - 1) (span s k)
  rw [Nat.mul_add,Nat.mul_one,Nat.mul_comm (span s k)] at hlo
  unfold groups
  omega

theorem group_slots {s k : ℕ} (hk : 0 < k) (hs : k ≤ s) (e : ℕ) :
    groups s k e * (span s k * k) ≤ s + e * k := by
  rw [← Nat.mul_assoc]
  have h := Nat.mul_le_mul_right k (group_cover s k e).2.le
  rw [Nat.add_mul] at h
  have h' := (span_bounds hk hs).1
  omega

/-- Each first level below a node scans the complete gathered prefix,
including any unused slots. -/
def scans (k : ℕ) : ℕ → ℕ → ℕ
  | 0, t => t
  | h+1, t => t + 2 * scans k h (2^(h+1)*k)

/-- Live records along a single root-to-leaf path. -/
def stack (k : ℕ) : ℕ → ℕ → ℕ
  | 0, t => t
  | h+1, t => t + stack k h (2^(h+1)*k)

theorem scans_eq (k h t : ℕ) : scans k h t = t + 2*h*(2^h*k) := by
  induction h generalizing t with
  | zero => simp [scans]
  | succ h ih => rw [scans, ih, pow_succ]; ring

theorem stack_eq (k h t : ℕ) : stack k h t + 2*k = t + 2*(2^h*k) := by
  induction h generalizing t with
  | zero => simp [stack]
  | succ h ih => rw [stack, Nat.add_assoc, ih, pow_succ]; ring

theorem scans_bound {s k : ℕ} (hk : 0 < k) (hs : k ≤ s) (e : ℕ) :
    groups s k e * scans k (height s k) s ≤ 2 * (s + e*k) * (height s k + 1) := by
  have hw : scans k (height s k) s ≤ 2 * (span s k * k) * (height s k + 1) := by
    rw [scans_eq]
    have cap := (span_bounds hk hs).2
    unfold span at *
    linarith only [cap]
  refine (Nat.mul_le_mul_left _ hw).trans ?_
  rw [← Nat.mul_assoc,← Nat.mul_assoc, Nat.mul_comm (groups _ _ _), Nat.mul_assoc 2]
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (group_slots hk hs e))

theorem stack_bound {s k : ℕ} (hk : 0 < k) (hs : k ≤ s) :
    stack k (height s k) s ≤ 3*s := by
  have h := stack_eq k (height s k) s
  have ht := (span_bounds hk hs).1
  unfold span at ht
  omega

/-- An account for one group. Local charges include the inverse switches
and cleanup. The separate event circuits are excluded. -/
inductive Group (k u v : ℕ) : ℕ → ℕ → ℕ → ℕ → Prop where
  | leaf {t g p} (gates : g ≤ t*u) (scratch : p ≤ t*v) : Group k u v 0 t g p
  | split {h t g p gl pl gr pr} (gates : g ≤ t*u) (scratch : p ≤ t*v)
      (left : Group k u v h (2^(h+1)*k) gl pl)
      (right : Group k u v h (2^(h+1)*k) gr pr) :
      Group k u v (h+1) t (g+gl+gr) (p+max pl pr)

theorem Group.bound {k u v h t g p : ℕ} (a : Group k u v h t g p) :
    g ≤ scans k h t * u ∧ p ≤ stack k h t * v := by
  induction a with
  | leaf gates scratch => exact ⟨gates,scratch⟩
  | split gates scratch _ _ hl hr =>
    rw [scans,stack,Nat.add_mul,Nat.add_mul]
    constructor
    · linarith only [gates,hl.1,hr.1]
    · exact Nat.add_le_add scratch (max_le hl.2 hr.2)

/-- Groups are run consecutively, reusing all routing scratch. -/
inductive Sequence (s k u v : ℕ) : ℕ → ℕ → ℕ → Prop where
  | empty : Sequence s k u v 0 0 0
  | cons {r g p g' p'} (first : Group k u v (height s k) s g p)
      (rest : Sequence s k u v r g' p') :
      Sequence s k u v (r+1) (g+g') (max p p')

theorem Sequence.bound {s k u v r g p : ℕ} (a : Sequence s k u v r g p) :
    g ≤ r * scans k (height s k) s * u ∧ p ≤ stack k (height s k) s * v := by
  induction a with
  | empty => simp
  | cons first _ ih =>
    obtain ⟨hg,hp⟩ := first.bound
    rw [Nat.succ_mul,Nat.add_mul,Nat.add_comm (_ * _ * _)]
    exact ⟨Nat.add_le_add hg ih.1,max_le hp ih.2⟩

/-- The per-record allowance includes the work of expanding the request
descriptions. `D` bounds the number of binary subdivision levels. -/
theorem Sequence.resources {s k e D A B g p : ℕ} (hk : 0 < k) (hs : k ≤ s)
    (hd : height s k + 1 ≤ D)
    (a : Sequence s k (A*D^4) (B*D^4) (groups s k e) g p) :
    g ≤ 2 * (s + e*k) * (A*D^5) ∧ p ≤ 3*s * (B*D^4) := by
  obtain ⟨hg,hp⟩ := a.bound
  refine ⟨hg.trans ?_,hp.trans (Nat.mul_le_mul_right _ (stack_bound hk hs))⟩
  have h := (scans_bound hk hs e).trans (Nat.mul_le_mul_left _ hd)
  refine (Nat.mul_le_mul_right _ h).trans ?_
  exact le_of_eq (by ring)

end Fourier.Staircase.Routing
