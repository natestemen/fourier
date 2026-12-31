import Fourier.StaircaseBisectLength

/-!
# Geometry at every recursive boundary

Apply the switch count at the actual width of every subcall,
including reversed frames in the inverse gather.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open Young Benes

variable {N a b : ℕ}

def Smallable (f : Fourier.Frame) (p : Benes.Program N) : Prop :=
  0 < f.width ∧ cost p ≤ f.width^2

/-- A panel frame contains exactly one matching exchange. A naked
primitive outside a panel frame is an adjacent switch. -/
def Intervals : Benes.Program N → Prop
  | .empty => True
  | .gate (.adjacent _) => True
  | .gate (.panel ..) => False
  | .seq p q => Intervals p ∧ Intervals q
  | .call f p =>
    match f.kind with
    | .grid => False
    | .panel => ∃ d x y fit back, p = .gate (.panel d x y fit back) ∧ x+y = f.width
    | .action | .gather => Smallable f p ∧ Intervals p

theorem Smallable.adj {f : Fourier.Frame} {p : Benes.Program N}
    (h : Smallable f p) : Smallable f p.adj := by
  exact ⟨h.1,by rw [cost_adj]; exact h.2⟩

theorem Intervals.adj {p : Benes.Program N} (h : Intervals p) : Intervals p.adj := by
  induction p with
  | empty => trivial
  | gate g => cases g <;> exact h
  | seq p q hp hq => exact ⟨hq h.2,hp h.1⟩
  | call f p ih =>
    rcases f with ⟨k,w⟩
    cases k with
    | grid => exact h
    | panel =>
      obtain ⟨d,x,y,fit,back,rfl,rfl⟩ := h
      exact ⟨d,x,y,fit,!back,rfl,rfl⟩
    | action | gather => exact ⟨h.1.adj,ih h.2⟩

theorem gather_intervals (fit : a+b ≤ N) (hb : 0 < b) : Intervals (gatherAt a b fit) := by
  induction b using Nat.strong_induction_on generalizing a with
  | h b ih =>
    have cap : cost (gatherAt a b fit) ≤ b^2 := by have := gather_cost fit; omega
    rw [gatherAt] at cap ⊢
    refine ⟨⟨hb,cap⟩,?_⟩
    split
    · rw [leafAt]; split <;> trivial
    · exact ⟨ih _ (by unfold Benes.split; omega) _ (by unfold Benes.split; omega),
        ih _ (by unfold backWidth Benes.split; omega) _ (by unfold backWidth Benes.split; omega),
        ⟨_,_,_,_,false,rfl,rfl⟩⟩

theorem bank_intervals (fit : a+b ≤ N) (c : Fin b → Bool) (j : ℕ) :
    Intervals (bankAt a fit c j) := by
  induction j with
  | zero => trivial
  | succ j ih =>
    rw [bankAt]
    split
    · exact ⟨ih,by trivial⟩
    exact ih

theorem action_intervals (fit : a+b ≤ N) (g : GroupN b) (hb : 0 < b) :
    Intervals (actionAt a fit g) := by
  induction b using Nat.strong_induction_on generalizing a with
  | h b ih =>
    have cap := action_cost fit g
    rw [actionAt,dif_neg hb.ne'] at cap ⊢
    refine ⟨⟨hb,cap⟩,?_⟩
    split
    · trivial
    · have step := gather_intervals fit hb
      exact ⟨⟨⟨⟨⟨bank_intervals _ _ _,step⟩,ih _ (by omega) _ _ (by omega)⟩,
        ih _ (by omega) _ _ (by omega)⟩,step.adj⟩,(bank_intervals _ _ _).adj⟩

end Fourier.Staircase.Bisection
