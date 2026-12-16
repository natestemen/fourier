import Fourier.BenesLocal

/-!
# Complete recursive gather and ungather

The front and back subgathers execute in consecutive physical
intervals, followed by the middle panel. The inverse runs exactly
that tree backward. Both direct child lists match the cost grammar.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut

namespace Program
variable {N : ℕ}

def children : Program N → List Frame
  | call _ p => p.calls
  | _ => []

def own : Program N → ℕ
  | call _ p => p.localCount
  | p => p.localCount

theorem adj_children (p : Program N) : p.adj.children = p.children.reverse := by
  cases p <;> simp [children,adj,adj_calls]

end Program

variable {N a n : ℕ}

def gatherAt (a n : ℕ) (fit : a+n ≤ N) : Program N :=
  .call ⟨.gather,n⟩ (if h : n < 4 then leafAt a n fit else
    .seq (gatherAt a (split n) (by unfold split;omega))
      (.seq (gatherAt (a+split n) (backWidth n) (by unfold backWidth split;omega))
        (exchangeAt (a+split n/2) (split n/2) ((backWidth n+1)/2)
          (by unfold backWidth split;omega))))
termination_by n
decreasing_by
  · unfold split;omega
  · unfold backWidth split;omega

theorem gather_call (fit : a+n ≤ N) : (gatherAt a n fit).calls = [⟨.gather,n⟩] := by
  rw [gatherAt];rfl

theorem gather_order (fit : a+n ≤ N) (big : 4 ≤ n) :
    (gatherAt a n fit).children = FrameOrder.gatherCalls n := by
  rw [gatherAt,dif_neg (not_lt.mpr big),Program.children,Program.calls,Program.calls,
    gather_call,gather_call]
  rfl

theorem ungather_order (fit : a+n ≤ N) (big : 4 ≤ n) :
    (gatherAt a n fit).adj.children = (FrameOrder.gatherCalls n).reverse := by
  rw [Program.adj_children,gather_order fit big]

theorem gather_realizes (fit : a+n ≤ N) (pos : 0 < n) :
    Realizes (gatherAt a n fit) a fit (gather n) .gather := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [gatherAt]
    split
    · rename_i small
      obtain ⟨v,l,c⟩ := leaf_valid fit
      refine ⟨leaf_perm fit small,l,⟨pos,?_,v⟩,rfl⟩
      rw [c]; exact Children.leaf _
    · rename_i big
      have one := ih (split n) (by unfold split;omega)
        (a := a) (by unfold split;omega) (by unfold split;omega)
      have two := ih (backWidth n) (by unfold backWidth split;omega)
        (a := a+split n) (by unfold backWidth split;omega) (by unfold backWidth split;omega)
      have panelFit : a+split n/2+(split n/2+(backWidth n+1)/2) ≤ N := by
        unfold backWidth split;omega
      refine ⟨?_,⟨one.inside.mono le_rfl (by unfold split;omega),
        two.inside.mono (by omega) (by unfold backWidth split;omega),?_⟩,
        ⟨pos,?_,one.valid,two.valid,exchange_valid panelFit (by unfold backWidth split;omega)⟩,rfl⟩
      · rw [Program.perm,Program.perm,Program.perm,one.perm,two.perm,exchange_perm,
          ← gather_step n,map_mul,map_mul,put_put,put_put,put_put]
        rfl
      · change a ≤ a+split n/2 ∧ a+split n/2+(split n/2+(backWidth n+1)/2) ≤ a+n
        unfold backWidth split;omega
      · rw [Program.calls,Program.calls,one.called,two.called]
        exact FrameOrder.gather_order (not_lt.mp big)

theorem ungather_realizes (fit : a+n ≤ N) (pos : 0 < n) :
    Realizes (gatherAt a n fit).adj a fit (gather n)⁻¹ .gather := by
  have e := gather_realizes fit pos
  refine ⟨?_,(Program.adj_within _).mpr e.inside,e.valid.adj,?_⟩
  · rw [Program.adj_perm,e.perm,map_inv]
  · rw [Program.adj_calls,e.called];rfl

end Fourier.Benes
