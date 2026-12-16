import Fourier.BenesYoung

/-!
# Exact routing schedules at every depth

A schedule records direct child calls in chronological order and the
number of local ideal primitives. Each panel is one primitive here.
The nested specification checks every frame, including all adjoints.
-/

namespace Fourier.Benes
open Young
noncomputable section

def planned (f : Frame) : List Frame :=
  match f.kind with
  | .action => if f.width < 2 then [] else FrameOrder.actionCalls f.width
  | .gather => if f.width < 4 then [] else FrameOrder.gatherCalls f.width
  | .panel | .grid => []

def localSlots (f : Frame) : ℕ :=
  match f.kind with
  | .action => 2*(f.width/2)
  | .gather => if f.width = 3 then 1 else 0
  | .panel => 1
  | .grid => 0

variable {N a n : ℕ}

def Program.Scheduled : Program N → Prop
  | .empty | .gate _ => True
  | .seq p q => p.Scheduled ∧ q.Scheduled
  | .call f p =>
      (p.calls = planned f ∨ p.calls = (planned f).reverse) ∧
      p.localCount = localSlots f ∧ p.Scheduled

theorem Program.Scheduled.adj {p : Program N} (s : p.Scheduled) : p.adj.Scheduled := by
  induction p with
  | empty | gate => trivial
  | seq p q a b => exact ⟨b s.2,a s.1⟩
  | call f p ih =>
    rw [Program.adj,Scheduled,adj_count,adj_calls]
    refine ⟨?_,s.2.1,ih s.2.2⟩
    rcases s.1 with e|e
    · exact Or.inr (congrArg List.reverse e)
    · exact Or.inl (by rw [e,List.reverse_reverse])

theorem bank_scheduled (fit : a+n ≤ N) (c : Fin n → Bool) (j : ℕ) :
    (bankAt a fit c j).Scheduled := by
  induction j with
  | zero => trivial
  | succ j ih =>
    rw [bankAt]
    split
    · exact ⟨ih,by trivial⟩
    · exact ih

theorem gather_scheduled (fit : a+n ≤ N) : (gatherAt a n fit).Scheduled := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [gatherAt]
    split
    · rename_i small
      rw [Program.Scheduled,planned,if_pos small,localSlots,leafAt]
      split <;> exact ⟨Or.inl rfl,rfl,by trivial⟩
    · rename_i big
      rw [Program.Scheduled,planned,if_neg big]
      refine ⟨Or.inl ?_,?_,ih _ (by unfold split;omega) _,
        ih _ (by unfold backWidth split;omega) _,Or.inl rfl,rfl,by trivial⟩
      · rw [Program.calls,Program.calls,gather_call,gather_call];rfl
      · have empty {d w : ℕ} (fit : d+w ≤ N) : (gatherAt d w fit).localCount = 0 := by
          rw [gatherAt];rfl
        simp only [localSlots,if_neg (show n ≠ 3 by omega),Program.localCount,empty]
        rfl

theorem action_scheduled (g : GroupN n) (fit : a+n ≤ N) : (actionAt a fit g).Scheduled := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [actionAt]
    split
    · trivial
    split
    · rename_i small
      refine ⟨Or.inl ?_,?_,by trivial⟩
      · simp [Program.calls,planned,small]
      · simp [Program.localCount,localSlots];omega
    · rename_i big
      have h := gather_scheduled fit
      rw [Program.Scheduled,planned,if_neg big]
      refine ⟨Or.inl (assembly_order _ _ (action_call _ _ (by omega)) (action_call _ _ (by omega))),
        ?_,⟨⟨⟨⟨bank_scheduled _ _ _,h⟩,ih _ (by omega) _ _⟩,
          ih _ (by omega) _ _⟩,h.adj⟩,(bank_scheduled _ _ _).adj⟩
      have noBill {d w : ℕ} (g : GroupN w) (fit : d+w ≤ N) :
          (actionAt d fit g).localCount = 0 := by
        rw [actionAt];split <;> rfl
      have empty : (gatherAt a n fit).localCount = 0 := by rw [gatherAt];rfl
      simp only [assembly,Program.localCount,Program.adj_count,empty,noBill,bank_cost _ _ _ le_rfl,
        localSlots]
      omega

end
end Fourier.Benes
