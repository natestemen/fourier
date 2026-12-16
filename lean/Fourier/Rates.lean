import Fourier.Execution
import Fourier.FrameOrder
import Fourier.Overhead

/-!
# Reducing the scale of a single frame to a common rate

The uniform root factor n^(3/10) dominates every ambient factor up to a
constant. This lets one counting potential pay for all four gate recurrences.
-/

noncomputable section
namespace Fourier
open Layout Hybrid

set_option exponentiation.threshold 8192

def localLog (n p b r k : ℕ) : ℝ :=
  ((t b ^ 4 * J (t b) ^ 2 : ℕ) : ℝ) * ((sizeBits n + slotBits n p r : ℕ) : ℝ)^k

def inflation (k : ℕ) : ℝ := 2^1640 * 32^k

theorem logs {n p b r : ℕ} (hpos : 0 < b) (hb : b ≤ n) (hr : r ≤ b^10) (k : ℕ) :
    localLog n p b r k ≤ inflation k * logCost n p k := by
  have h1 : ((t b ^ 4 * J (t b) ^ 2 : ℕ) : ℝ) ≤
      2^1640 * (sizeBits n : ℝ)^54 := by
    exact_mod_cast schedule_overhead hpos hb
  have h2 : ((sizeBits n + slotBits n p r : ℕ) : ℝ) ≤
      32 * ((sizeBits n : ℝ) + p) := by exact_mod_cast precision_overhead hb hr
  apply (mul_le_mul h1 (pow_le_pow_left₀ (Nat.cast_nonneg _) h2 k)
    (pow_nonneg (Nat.cast_nonneg _) _) ((Nat.cast_nonneg _).trans h1)).trans
  rw [mul_pow]
  unfold inflation logCost
  exact le_of_eq (by ac_rfl)

private theorem ambient {N n : ℕ} (hN : N ≤ 2*n) {x : ℝ} (hx : 0 ≤ x) (hx' : x ≤ 1) :
    (N:ℝ)^x ≤ 2 * (n:ℝ)^x := by
  have hn : (N:ℝ) ≤ 2 * (n:ℝ) := by exact_mod_cast hN
  refine (Real.rpow_le_rpow (Nat.cast_nonneg N) hn hx).trans ?_
  rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) (Nat.cast_nonneg n)]
  have h := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1:ℝ) ≤ 2) hx'
  rw [Real.rpow_one] at h
  exact mul_le_mul_of_nonneg_right h (Real.rpow_nonneg (Nat.cast_nonneg _) _)

def gateConstant (A : ℝ) := 65536 * 2 * A * inflation 7
def spaceConstant (B : ℝ) := 2 * B * inflation 6

/-- Raw local bills in a frame of public width b and ambient cap N.
For grid nodes take N=b. Constants include the fixed direct bases. -/
structure Local (n p : ℕ) (A B : ℝ) (f : Frame) (N r g s : ℕ) : Prop where
  positive : 0 < f.width
  area : N ≤ 2*n
  slots : r ≤ f.width^10
  gates : (g:ℝ) ≤ q f.width * (N:ℝ)^(3/10 : ℝ) * A * localLog n p f.width r 7
  live : (s:ℝ) ≤ z f.width * (N:ℝ)^(3/5 : ℝ) * B * localLog n p f.width r 6

variable {n p N r g s : ℕ} {A B : ℝ} {f : Frame}

theorem Local.convert (a : Local n p A B f N r g s) (width : f.width ≤ n)
    (hA : 0 ≤ A) (hB : 0 ≤ B) :
    (g:ℝ) ≤ f.mass * gateRate n p (gateConstant A) ∧
    (s:ℝ) ≤ z f.width * spaceRate n p (spaceConstant B) := by
  have h := @logs n p f.width r a.positive width a.slots
  have hm : 0 ≤ f.mass := le_trans (by norm_num) (mass_lower f a.positive)
  have qlim : q f.width ≤ f.mass * 65536 := by
    have floor : 1 / 65536 ≤ coeff f.kind := by cases f.kind <;> norm_num [coeff]
    have := mul_le_mul_of_nonneg_right floor (q_nonneg f.width)
    unfold Frame.mass
    linarith
  have z0 := z_nonneg f.width
  have hlog (k) : 0 ≤ localLog n p f.width r k := by
    exact mul_nonneg (Nat.cast_nonneg _) (pow_nonneg (Nat.cast_nonneg _) _)
  constructor
  · have area := ambient a.area (x := 3/10) (by norm_num) (by norm_num)
    refine a.gates.trans ?_
    have hx := mul_le_mul qlim area (by positivity) (by positivity)
    have hy := mul_le_mul_of_nonneg_right hx hA
    refine (mul_le_mul hy (h 7) (hlog 7) (by positivity)).trans ?_
    unfold gateRate gateConstant
    exact le_of_eq (by ac_rfl)
  · have area := ambient a.area (x := 3/5) (by norm_num) (by norm_num)
    refine a.live.trans ?_
    have hx := mul_le_mul_of_nonneg_left area z0
    have hy := mul_le_mul_of_nonneg_right hx hB
    refine (mul_le_mul hy (h 6) (hlog 6) (by positivity)).trans ?_
    unfold spaceRate spaceConstant
    exact le_of_eq (by ac_rfl)

variable {E : Type*} [NormedAddCommGroup E]

/-- One raw bill per frame. Each occurrence, including exact maps and
adjoints, has a gate price. Siblings share storage. The upper bound r
counts only maps that require an error allowance and any padding.

After the list of frames and their groups of local steps, the next two
indices are the caller's steps and the entire chronological execution.
At each node the caller can run a prefix, then the node runs to completion
before the caller resumes. In the nil case only caller steps remain.
`FrameOrder` proves the child rules for the forward and reverse schedules.
`Children.perm` concerns only the frame count certificate. The child list
below is always in execution order, as is the sequence of physical steps. -/
inductive Billed (n p : ℕ) (A B : ℝ) (price : Step E → ℕ) :
    List Frame → List (List (Step E)) → List (Step E) → List (Step E) → ℕ → Prop where
  | nil {caller} : Billed n p A B price [] [] caller caller 0
  | node {f : Frame} {cs fs : List Frame} {subs rest : List (List (Step E))}
      {own pre body post later : List (Step E)} {N r s sc sf : ℕ}
      (rule : Children f cs)
      (bill : Local n p A B f N r (cost price own) s)
      (accuracy : Within n p own r)
      (children : Billed n p A B price cs subs own body sc)
      (siblings : Billed n p A B price fs rest post later sf) :
      Billed n p A B price (f :: fs) (own :: (subs ++ rest))
        (pre ++ post) (pre ++ body ++ later) (max (s + sc) sf)

variable {price : Step E → ℕ} {fs : List Frame} {groups : List (List (Step E))}
    {caller ss : List (Step E)} {peak : ℕ}

/-- Regrouping preserves occurrences and is used only for additive costs. -/
theorem Billed.order (h : Billed n p A B price fs groups caller ss peak) :
    ss.Perm (caller ++ groups.flatten) := by
  induction h with
  | nil => simp
  | @node f cs fs subs rest own pre body post later N r s sc sf _ _ _ _ _ ihc ihf =>
    rw [List.append_assoc]
    refine ((ihc.append ihf).append_left pre).trans ?_
    simp only [List.flatten_cons, List.flatten_append, List.append_assoc]
    apply List.Perm.append_left
    simpa only [List.append_assoc] using
      List.perm_append_comm_assoc (own ++ subs.flatten) post rest.flatten

theorem Billed.ledger (h : Billed n p A B price fs groups caller ss peak) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (width : ∀ f ∈ fs, f.width ≤ n) :
    Ledger n p (gateRate n p (gateConstant A)) (spaceRate n p (spaceConstant B))
      price fs groups peak := by
  induction h with
  | nil => exact .nil
  | node rule bill acc _ _ ihc ihf =>
    have cap := width _ List.mem_cons_self
    obtain ⟨gate, space⟩ := bill.convert cap hA hB
    exact .node bill.positive rule gate space ⟨_, acc⟩
      (ihc fun _ hc => (rule.width_le hc).trans cap)
      (ihf fun _ hf => width _ (List.mem_cons_of_mem _ hf))

/-- Global result for any implementation meeting the raw local obligations.
The prefix promises refer to the chronological order. Each child has
returned before its sibling can reuse the suspended workspace. -/
theorem batched_bound {ε : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hp : tol p ≤ ε)
    (bills : Billed n p A B price [⟨.grid, n⟩] groups [] ss peak) :
    Guarantee n p groups.length (gateConstant A) (spaceConstant B) price ss peak ε := by
  have widths : ∀ f ∈ [Frame.mk .grid n], f.width ≤ n := by simp
  have hinfl (k : ℕ) : 0 ≤ inflation k :=
    mul_nonneg (pow_nonneg (by norm_num) _) (pow_nonneg (by norm_num) _)
  exact verified_schedule (mul_nonneg (mul_nonneg (by norm_num) hA) (hinfl 7))
    (mul_nonneg (mul_nonneg (by norm_num) hB) (hinfl 6)) hp
    (bills.ledger hA hB widths) (by simpa using bills.order)

/-! ## Reversing a complete execution

The price and tolerance of each supplied adjoint are the same as for
its forward call. A reversed forest finishes all former later siblings
before entering the first frame. Its children execute in reverse order
inside that frame, with the same peak allocation.
-/

private theorem Billed.prepend (h : Billed n p A B price fs groups caller ss peak)
    (xs : List (Step E)) :
    Billed n p A B price fs groups (xs ++ caller) (xs ++ ss) peak := by
  cases h with
  | nil => exact .nil
  | @node f cs fs subs rest own pre body post later N r s sc sf rule bill acc children siblings =>
    simpa only [List.append_assoc] using
      Billed.node (pre := xs ++ pre) rule bill acc children siblings

/-- Consecutive forests reuse the same child workspace. -/
theorem Billed.append {fs' groups' caller' ss' peak'}
    (h : Billed n p A B price fs groups caller ss peak)
    (next : Billed n p A B price fs' groups' caller' ss' peak') :
    Billed n p A B price (fs ++ fs') (groups ++ groups') (caller ++ caller')
      (ss ++ ss') (max peak peak') := by
  induction h with
  | nil => simpa using next.prepend _
  | @node f cs fs subs rest own pre body post later N r s sc sf rule bill acc children _ _ ih =>
    simpa only [List.append_assoc, List.cons_append, max_assoc] using
      Billed.node (pre := pre) rule bill acc children ih

def reverseSteps (adj : Step E → Step E) (xs : List (Step E)) := (xs.map adj).reverse

private theorem reverse_append (adj : Step E → Step E) (xs ys : List (Step E)) :
    reverseSteps adj (xs ++ ys) = reverseSteps adj ys ++ reverseSteps adj xs := by
  simp only [reverseSteps, List.map_append, List.reverse_append]

theorem Within.reverseSteps {adj : Step E → Step E} {r : ℕ} (h : Within n p ss r)
    (tol_eq : ∀ a, (adj a).tolerance = a.tolerance) :
    Within n p (Fourier.reverseSteps adj ss) r := by
  obtain ⟨paid, exacts, order, count, hp, he⟩ := h
  refine ⟨paid.map adj, exacts.map adj, ?_, by simpa using count, ?_, ?_⟩
  · rw [← List.map_append]
    exact (List.reverse_perm _).trans (order.map adj)
  · intro z hz
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hz
    rw [tol_eq]
    exact hp a ha
  · intro z hz
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hz
    rw [tol_eq]
    exact he a ha

theorem cost_reverse {adj : Step E → Step E} (price_eq : ∀ a, price (adj a) = price a)
    (xs : List (Step E)) : cost price (reverseSteps adj xs) = cost price xs := by
  simp [cost, reverseSteps, List.map_map, Function.comp_def, price_eq]

private theorem run_append_apply (xs ys : List (Step E)) (x : E) :
    run (xs ++ ys) x = run ys (run xs x) := by
  induction xs generalizing x with
  | nil => rfl
  | cons s xs ih => exact ih (s.physical x)

/-- Reversal uses literal inverse operations on the entire ambient space. -/
theorem run_reverse {adj : Step E → Step E}
    (inverse : ∀ a, (adj a).physical = a.physical.symm) (xs : List (Step E)) :
    run (reverseSteps adj xs) = (run xs).symm := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    ext x
    rw [reverseSteps, List.map_cons, List.reverse_cons, run_append_apply]
    change (adj a).physical (run (reverseSteps adj xs) x) = a.physical.symm ((run xs).symm x)
    rw [inverse, ih]

/-- Reverse every occurrence, including nested calls. The frame count,
the price of the complete execution and the peak allocation are unchanged.
The reverse step promises are a separate correctness obligation. -/
theorem Billed.reverse {adj : Step E → Step E}
    (h : Billed n p A B price fs groups caller ss peak)
    (price_eq : ∀ a, price (adj a) = price a)
    (tol_eq : ∀ a, (adj a).tolerance = a.tolerance) :
    ∃ groups', groups'.length = groups.length ∧
      Billed n p A B price fs.reverse groups' (reverseSteps adj caller)
        (reverseSteps adj ss) peak := by
  induction h with
  | nil => exact ⟨[], rfl, .nil⟩
  | @node f cs fs subs rest own pre body post later N r s sc sf rule bill acc _ _ ihc ihf =>
    obtain ⟨subs',hc,children⟩ := ihc
    obtain ⟨rest',hf,siblings⟩ := ihf
    have charge : Local n p A B f N r (cost price (reverseSteps adj own)) s := by
      rwa [cost_reverse price_eq]
    have one : Billed n p A B price [f] (reverseSteps adj own :: subs')
        (reverseSteps adj pre) (reverseSteps adj body ++ reverseSteps adj pre) (s+sc) := by
      simpa using Billed.node (pre := []) (post := reverseSteps adj pre) rule.reverse
        charge (acc.reverseSteps tol_eq) children (Billed.nil (caller := reverseSteps adj pre))
    refine ⟨rest' ++ reverseSteps adj own :: subs', ?_, ?_⟩
    · simp only [List.length_append, List.length_cons, hf, hc]
      omega
    · simpa only [List.reverse_cons, reverse_append, List.append_assoc, max_comm sf]
        using siblings.append one

end Fourier
