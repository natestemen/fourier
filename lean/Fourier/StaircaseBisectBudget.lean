import Fourier.StaircaseBisectIntervals

/-!
# Child multiplicities and primitive counts in the emitted tree

The old ideal program continues bisecting below the manuscript cutoff.
Its small subtrees become local work with no remaining child charge.
A reverse call uses the reverse list of child occurrences.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank

variable {r N a b : ℕ}

structure Check (c : Call) (t : Tree r N) : Prop where
  kind : c.kind = .perm ∨ c.kind = .gather
  fits : FitsCalls c t.kids
  slots : t.localCount ≤ c.width^2
  count : t.localCount ≤ c.width*M

def Tree.Legal : Tree r N → Prop
  | .bank _ | .panel .. => True
  | .seq l t => l.Legal ∧ t.Legal
  | .frame c t => Check c t ∧ t.Legal

def Shadow (p : Benes.Program N) (t : Tree r N) : Prop :=
  t.Legal ∧ t.kids = p.calls.map (translate N) ∧ t.localCount = p.localCount

private theorem schedule {f : Fourier.Frame} {p : Benes.Program N}
    (kind : f.kind = .action ∨ f.kind = .gather) (big : M ≤ f.width)
    (s : (Benes.Program.call f p).Scheduled) :
    FitsCalls (translate N f) (p.calls.map (translate N)) ∧ p.localCount ≤ f.width := by
  have high : 4 ≤ f.width := (by decide : 4 ≤ M).trans big
  have agree : (Benes.planned f).map (translate N) = children (translate N f) := by
    rcases f with ⟨k,b⟩
    change k = _ ∨ k = _ at kind
    change M ≤ b at big
    change 4 ≤ b at high
    rcases kind with rfl|rfl
    · simp only [Benes.planned,translate,children,if_neg (by omega : ¬b < 2),
        if_neg (by omega : ¬ b < M)]; rfl
    · simp only [Benes.planned,translate,children,if_neg (by omega : ¬ b < 4),
        if_neg (by omega : ¬ b < M)]; rfl
  constructor
  · refine ⟨_,List.Sublist.refl _,?_⟩
    rw [← agree]
    rcases s.1 with e | e
    · rw [e]
    · rw [e,List.map_reverse]; exact (List.reverse_perm _).symm
  rw [s.2.1]
  rcases kind with h|h <;> simp only [Benes.localSlots,h,if_neg (by omega : f.width ≠ 3)] <;> omega

private theorem compress (ref : ℕ → Fin r) (f : Fourier.Frame) (p : Benes.Program N)
    (kind : f.kind = .action ∨ f.kind = .gather) (h : Smallable f p)
    (s : (Benes.Program.call f p).Scheduled)
    (child : Shadow p (plan ref p)) :
    Shadow (.call f p) (plan ref (.call f p)) := by
  have type : (translate N f).kind = .perm ∨ (translate N f).kind = .gather := by
    rcases kind with e|e <;> simp [translate,e]
  have off : isPanel f.kind = false := by rcases kind with e|e <;> rw [e] <;> rfl
  rw [plan,off,if_neg (by decide : ¬false = true)]
  refine ⟨⟨?_,?_⟩,rfl,rfl⟩
  · split
    · rename_i small
      have bound : (flatten ref p).length ≤ f.width^2 := by rw [flat_cost]; exact h.2
      refine ⟨type,⟨[],List.nil_sublist _,List.Perm.refl _⟩,bound,bound.trans ?_⟩
      rw [sq]
      exact Nat.mul_le_mul_left _ small.le
    · rename_i big
      obtain ⟨ok,localBound⟩ := schedule kind (Nat.le_of_not_lt big) s
      rw [← child.2.1] at ok
      rw [← child.2.2] at localBound
      have positive := h.1
      have large : f.width ≤ f.width^2 := le_self_pow₀ positive (by decide)
      refine ⟨type,ok,localBound.trans large,?_⟩
      exact localBound.trans (Nat.le_mul_of_pos_right _ (by decide : 0 < M))
  · split
    · trivial
    exact child.1

theorem shadow (ref : ℕ → Fin r) {p : Benes.Program N}
    (intervals : Intervals p) (s : p.Scheduled) : Shadow p (plan ref p) := by
  induction p generalizing ref with
  | empty => exact ⟨by trivial,rfl,rfl⟩
  | gate g =>
    cases g with
    | panel => exact False.elim intervals
    | adjacent => exact ⟨by trivial,rfl,rfl⟩
  | seq p q hp hq =>
    have l := hp ref intervals.1 s.1
    have t := hq (fun i => ref (p.primitives+i)) intervals.2 s.2
    rw [plan]
    refine ⟨⟨l.1,t.1⟩,?_,?_⟩
    · rw [Tree.kids,Benes.Program.calls,List.map_append,l.2.1,t.2.1]
    rw [Tree.localCount,Benes.Program.localCount,l.2.2,t.2.2]
  | call f p ih =>
    rcases f with ⟨k,w⟩
    cases k with
    | grid => exact False.elim intervals
    | panel =>
      obtain ⟨d,x,y,h,back,rfl,rfl⟩ := intervals
      exact ⟨by trivial,rfl,rfl⟩
    | action => exact compress ref _ _ (Or.inl rfl) intervals.1 s (ih ref intervals.2 s.2.2)
    | gather => exact compress ref _ _ (Or.inr rfl) intervals.1 s (ih ref intervals.2 s.2.2)

def actionTree (ref : ℕ → Fin r) (fit : a+b ≤ N) :=
  plan ref (Benes.actionAt a fit 1)

theorem action_legal (ref : ℕ → Fin r) (fit : a+b ≤ N) (hb : 0 < b) :
    (actionTree ref fit).Legal ∧ (actionTree ref fit).kids = [⟨.perm,b,N⟩] ∧
      (actionTree ref fit).localCount = 0 := by
  obtain ⟨ok,cs,k⟩ := shadow ref (action_intervals fit 1 hb) (Benes.action_scheduled _ _)
  rw [Benes.action_call _ _ hb] at cs
  rw [Benes.actionAt,dif_neg hb.ne'] at k
  unfold actionTree
  rw [Benes.actionAt,dif_neg hb.ne'] at ok cs ⊢
  exact ⟨ok,cs,k⟩

end Fourier.Staircase.Bisection
