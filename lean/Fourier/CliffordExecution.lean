import Fourier.CliffordT
import Fourier.TraceChannel

/-!
# Pricing and executing Clifford+T words

There are two interfaces. An elementary gate is an exact unrestricted
hybrid step with unit price. A higher-level hybrid step may instead
carry a promise and a nonzero error. A realization of that step supplies
a word implementing its physical action on the whole space and checks
the word length against the step's price. Concatenation then yields a
single circuit for both directions of the hybrid guarantee.
-/

noncomputable section
namespace Fourier.CliffordT
open Hybrid

variable {n : ℕ}

/-- One exact elementary instruction, with no restriction on its input. -/
def Gate.step (g : Gate n) : Step (State n) where
  promise _ := True
  ideal := g.unitary
  physical := g.unitary.toIsometryEquiv
  physical_zero := map_zero g.unitary
  ideal_norm x _ := g.unitary.norm_map x
  tolerance := 0
  nonneg := le_rfl
  accuracy x _ := by
    change dist (g.unitary x) (g.unitary x) ≤ 0 * ‖x‖
    simp

def steps (gs : Circuit n) : List (Step (State n)) := gs.map Gate.step

theorem Gate.step_linear (g : Gate n) : LinearOnPromise g.step :=
  ⟨⊤,g.unitary.toLinearEquiv.toLinearMap,fun _ => iff_of_true trivial (Submodule.mem_top),
    fun _ _ => rfl⟩

theorem Gate.step_physical (g : Gate n) : TraceChannel.PhysicalLinear g.step :=
  ⟨g.unitary,fun _ => rfl⟩

theorem run_steps (gs : Circuit n) (x : State n) :
    run (steps gs) x = eval gs x := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih => exact ih (g.unitary x)

theorem spec_steps (gs : Circuit n) (x : State n) :
    spec (steps gs) x = eval gs x := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih => exact ih (g.unitary x)

theorem valid_steps (gs : Circuit n) (x : State n) : Valid (steps gs) x := by
  induction gs generalizing x with
  | nil => trivial
  | cons g gs ih => exact ⟨trivial,ih (g.unitary x)⟩

@[simp] theorem budget_steps (gs : Circuit n) : budget (steps gs) = 0 := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    change 0 + budget (steps gs) = 0
    exact (zero_add _).trans ih

@[simp] theorem cost_steps (gs : Circuit n) : cost (fun _ => 1) (steps gs) = gs.length := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    change 1 + cost (fun _ => 1) (steps gs) = gs.length + 1
    rw [ih, Nat.add_comm]

/-- The gate bill is checked against the emitted word, including any
uncomputation. The specification and promise remain those of the slot. -/
structure Implements (price : Step (State n) → ℕ) (s : Step (State n))
    (gs : Circuit n) : Prop where
  length_le : gs.length ≤ price s
  exact_action : ∀ x, eval gs x = s.physical x

variable {price : Step (State n) → ℕ} {ss : List (Step (State n))}

theorem Gate.implements (g : Gate n) : Implements (fun _ => 1) g.step [g] :=
  ⟨le_rfl,fun _ => rfl⟩

theorem Implements.physicalLinear {s : Step (State n)} {gs : Circuit n}
    (h : Implements price s gs) : TraceChannel.PhysicalLinear s :=
  ⟨eval gs,h.exact_action⟩

/-- A list of words is aligned with the slots in chronological order. -/
def Realizes (price : Step (State n) → ℕ) (ss : List (Step (State n)))
    (words : List (Circuit n)) : Prop :=
  List.Forall₂ (Implements price) ss words

variable {words : List (Circuit n)}

theorem Realizes.price_le (h : Realizes price ss words) : words.flatten.length ≤ cost price ss := by
  induction h with
  | nil => exact le_rfl
  | @cons s w ss ws hs _ ih =>
    rw [List.flatten_cons,List.length_append]
    exact Nat.add_le_add hs.length_le ih

theorem Realizes.eval_eq (h : Realizes price ss words) (x : State n) :
    eval words.flatten x = run ss x := by
  induction h generalizing x with
  | nil => rfl
  | @cons s w ss ws hs _ ih =>
    rw [List.flatten_cons,eval_append,hs.exact_action,ih]
    rfl

theorem Realizes.reverse_eq (h : Realizes price ss words) (x : State n) :
    eval (reverse words.flatten) x = (run ss).symm x := by
  apply (run ss).injective
  rw [← h.eval_eq,eval_reverse,LinearIsometryEquiv.apply_symm_apply,
    IsometryEquiv.apply_symm_apply]

theorem Realizes.physical (h : Realizes price ss words) :
    ∀ s ∈ ss, TraceChannel.PhysicalLinear s := by
  induction h with
  | nil => simp
  | cons hw _ ih =>
    intro t ht
    rcases List.mem_cons.mp ht with rfl | ht
    · exact hw.physicalLinear
    · exact ih t ht

theorem realizes_steps (gs : Circuit n) :
    Realizes (fun _ => 1) (steps gs) (gs.map fun g => [g]) := by
  induction gs with
  | nil => exact .nil
  | cons g gs ih => exact .cons g.implements ih

/-- Instantiate the existing resource and error theorem with one physical
word and its literal inverse. Only the hybrid slots require approximations. -/
theorem Realizes.guarantee {N p calls peak : ℕ} {A B ε : ℝ}
    (h : Realizes price ss words)
    (hg : Guarantee N p calls A B price ss peak ε) :
    (words.flatten.length : ℝ) ≤ 32 * (N : ℝ)^(3/2 : ℝ) * (A * logCost N p 7) ∧
    (reverse words.flatten).length = words.flatten.length ∧
    (peak : ℝ) ≤ 30 * N * (B * logCost N p 6) ∧
    ∀ x, Valid ss x →
      dist (eval words.flatten x) (spec ss x) ≤ ε/2 * ‖x‖ ∧
      dist (eval (reverse words.flatten) (spec ss x)) x ≤ ε/2 * ‖x‖ := by
  refine ⟨(Nat.cast_le.mpr h.price_le).trans hg.gate_count, reverse_length _,
    hg.workspace, fun x valid => ?_⟩
  rw [h.eval_eq,h.reverse_eq]
  exact ⟨hg.forward x valid,hg.inverse x valid⟩

end Fourier.CliffordT
