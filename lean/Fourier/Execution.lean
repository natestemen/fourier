import Fourier.Precision

/-!
# Connecting a chronological execution to the cost tree

The order of the local operations may interleave a frame's calls with those of
its descendants. Only additive quantities are regrouped by owner. The stack
schedule must still describe the actual lifetimes of the live wires.
-/

noncomputable section
namespace Fourier

open Hybrid

variable {E : Type*} [NormedAddCommGroup E]

def cost (price : Step E → ℕ) (ss : List (Step E)) : ℕ := (ss.map price).sum

/-- A ledger has one list of local slots per invocation. The local gate bill is
the sum of their prices. The supplied allocation is live across each child. -/
inductive Ledger (n p : ℕ) (G S : ℝ) (price : Step E → ℕ) :
    List Frame → List (List (Step E)) → ℕ → Prop where
  | nil : Ledger n p G S price [] [] 0
  | node {f : Frame} {cs fs : List Frame} {subs rest : List (List (Step E))}
      {own : List (Step E)} {s sc sf : ℕ}
      (pos : 0 < f.width) (rule : Children f cs)
      (gates : (cost price own : ℝ) ≤ f.mass * G)
      (live : (s : ℝ) ≤ z f.width * S)
      (accuracy : ∃ r, Within n p own r)
      (children : Ledger n p G S price cs subs sc)
      (siblings : Ledger n p G S price fs rest sf) :
      Ledger n p G S price (f :: fs) (own :: (subs ++ rest)) (max (s + sc) sf)

variable {n p peak : ℕ} {price : Step E → ℕ} {G S : ℝ}
    {fs : List Frame} {groups : List (List (Step E))} {ss : List (Step E)}

theorem Ledger.account (l : Ledger n p G S price fs groups peak) :
    Account G S fs groups.length (cost price groups.flatten) peak := by
  induction l with
  | nil => exact .nil
  | @node f cs fs subs rest own s sc sf pos rule gates live _ _ _ ihc ihf =>
    have assembled := Account.node pos rule gates live ihc ihf
    simpa only [List.length_cons, List.length_append, List.flatten_cons, List.flatten_append,
      cost, List.map_append, List.sum_append, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      using assembled

theorem Ledger.tolerances (l : Ledger n p G S price fs groups peak) :
    ∀ group ∈ groups, ∃ r, Within n p group r := by
  induction l with
  | nil => simp
  | node _ _ _ _ acc _ _ ihc ihf =>
    intro group hm
    rcases List.mem_cons.mp hm with rfl | hm
    · exact acc
    · exact (List.mem_append.mp hm).elim (ihc group) (ihf group)

/-- The guarantee is on promised inputs, for an arbitrary ambient normed space
that can already include reference and workspace. -/
structure Guarantee (n p calls : ℕ) (A B : ℝ) (price : Step E → ℕ)
    (ss : List (Step E)) (peak : ℕ) (ε : ℝ) : Prop where
  frame_count : (calls : ℝ) ≤ 2^21 * (n : ℝ)^(6/5 : ℝ)
  gate_count : (cost price ss : ℝ) ≤ 32 * (n : ℝ)^(3/2 : ℝ) * (A * logCost n p 7)
  workspace : (peak : ℝ) ≤ 30 * n * (B * logCost n p 6)
  error : budget ss ≤ ε/2
  forward : ∀ x, Valid ss x → dist (run ss x) (spec ss x) ≤ ε/2 * ‖x‖
  inverse : ∀ x, Valid ss x → dist ((run ss).symm (spec ss x)) x ≤ ε/2 * ‖x‖

theorem verified_schedule {A B ε : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hp : tol p ≤ ε)
    (l : Ledger n p (gateRate n p A) (spaceRate n p B) price [⟨.grid,n⟩] groups peak)
    (order : ss.Perm groups.flatten) :
    Guarantee n p groups.length A B price ss peak ε := by
  obtain ⟨count, gates, space⟩ := resources hA hB l.account
  have alloc : Allocation n p groups.length ss :=
    ⟨groups, rfl, order, l.tolerances⟩
  have err : budget ss ≤ ε / 2 :=
    (alloc.budget_bound count).trans (div_le_div_of_nonneg_right hp (by norm_num))
  have price_eq : cost price ss = cost price groups.flatten := (order.map price).sum_eq
  refine ⟨count, ?_, space, err, ?_, ?_⟩
  · rwa [price_eq]
  · intro x hx
    exact (Hybrid.forward hx).trans (mul_le_mul_of_nonneg_right err (norm_nonneg _))
  · intro x hx
    exact (Hybrid.adjoint hx).trans (mul_le_mul_of_nonneg_right err (norm_nonneg _))

/-- Both directions for any normalized dyad decomposition and contractive
readout as defined in Hybrid. A concrete trace-class model is a separate task. -/
theorem Guarantee.readout {F : Type*} [NormedAddCommGroup F]
    {calls : ℕ} {A B ε : ℝ} (h : Guarantee n p calls A B price ss peak ε)
    (R : Readout E F) {pairs : List (E × E)} (valid : Supported ss pairs)
    (hm : Hybrid.mass pairs ≤ 1) :
    dist (output R (run ss) pairs) (output R (spec ss) pairs) ≤ ε ∧
    dist (output R ((run ss).symm ∘ spec ss) pairs) (output R id pairs) ≤ ε := by
  have e : 2 * budget ss ≤ ε := by linarith only [h.error]
  exact ⟨(channel R valid hm).trans e, (channel_adjoint R valid hm).trans e⟩

end Fourier
