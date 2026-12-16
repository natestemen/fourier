import Fourier.BenesGatherProgram

/-!
# A recursive ideal Beneš network on an arbitrary ambient interval

The input and output switch banks are local work. Both subactions
always run, and every permutation on the same number of slots has
the same complete program after erasing switch bits. The trace
includes the inverse gather as its own child invocation.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut Program

variable {N a n : ℕ} (g : GroupN n)

def assembly (a : ℕ) (fit : a+n ≤ N) (u l : Program N) : Program N :=
  let p := gatherAt a n fit
  .seq (.seq (.seq (.seq (.seq (bankAt a fit (input g) (n/2)) p) u) l) p.adj)
    (bankAt a fit (output g) (n/2)).adj

variable {u l : Program N}

theorem assembly_order (fit : a+n ≤ N)
    (uc : u.calls = [⟨.action,(n+1)/2⟩]) (lc : l.calls = [⟨.action,n/2⟩]) :
    (assembly g a fit u l).calls = FrameOrder.actionCalls n := by
  simp only [assembly,calls,adj_calls,uc,lc,gather_call,(bank_valid _ _ _).2.2]
  rfl

theorem assembly_perm (fit : a+n ≤ N) (big : 2 ≤ n)
    (up : u.perm = put a (by omega : a+(n+1)/2 ≤ N) (upperChild g))
    (lp : l.perm = put (a+(n+1)/2) (by omega : a+(n+1)/2+n/2 ≤ N) (lowerChild g)) :
    (assembly g a fit u l).perm = put a fit g := by
  simp only [assembly,Program.perm,adj_perm,up,lp,bank_perm,(gather_realizes fit (by omega)).perm]
  conv_rhs => rw [← route g]
  simp only [map_mul,map_inv,top,bottom,put_put]
  rfl

theorem assembly_realizes (fit : a+n ≤ N) (big : 2 ≤ n)
    (hu : Realizes u a (by omega : a+(n+1)/2 ≤ N) (upperChild g) .action)
    (hl : Realizes l (a+(n+1)/2) (by omega : a+(n+1)/2+n/2 ≤ N) (lowerChild g) .action) :
    Realizes (.call ⟨.action,n⟩ (assembly g a fit u l)) a fit g .action := by
  have go := gather_realizes fit (by omega)
  have back := ungather_realizes fit (by omega)
  have first := bank_valid fit (input g) (n/2)
  have last := bank_valid fit (output g) (n/2)
  refine ⟨assembly_perm g fit big hu.perm hl.perm,?_,⟨Nat.lt_of_lt_of_le (by decide : 0 < 2) big,?_,?_⟩,rfl⟩
  · exact ⟨⟨⟨⟨⟨first.2.1,go.inside⟩,hu.inside.mono le_rfl (by omega)⟩,
      hl.inside.mono (by omega) (by omega)⟩,back.inside⟩,(adj_within _).mpr last.2.1⟩
  · rw [assembly_order g fit hu.called hl.called]
    exact FrameOrder.action_order big
  · exact ⟨⟨⟨⟨⟨first.1,go.valid⟩,hu.valid⟩,hl.valid⟩,back.valid⟩,last.1.adj⟩

def actionAt {n : ℕ} (a : ℕ) (fit : a+n ≤ N) (g : GroupN n) : Program N :=
  if zero : n = 0 then .empty else
    .call ⟨.action,n⟩ (if small : n < 2 then .empty else
      assembly g a fit
        (actionAt a (by omega : a+(n+1)/2 ≤ N) (upperChild g))
        (actionAt (a+(n+1)/2) (by omega : a+(n+1)/2+n/2 ≤ N) (lowerChild g)))
termination_by n
decreasing_by all_goals omega

theorem action_call (fit : a+n ≤ N) (pos : 0 < n) :
    (actionAt a fit g).calls = [⟨.action,n⟩] := by
  rw [actionAt,dif_neg pos.ne'];rfl

theorem action_order (fit : a+n ≤ N) (big : 2 ≤ n) :
    (actionAt a fit g).children = FrameOrder.actionCalls n := by
  rw [actionAt,dif_neg (by omega),dif_neg (not_lt.mpr big),children]
  exact assembly_order _ _ (action_call _ _ (by omega)) (action_call _ _ (by omega))

theorem action_adjoint_order (fit : a+n ≤ N) (big : 2 ≤ n) :
    (actionAt a fit g).adj.children = (FrameOrder.actionCalls n).reverse := by
  rw [adj_children,action_order g fit big]

theorem action_realizes (fit : a+n ≤ N) (pos : 0 < n) :
    Realizes (actionAt a fit g) a fit g .action := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [actionAt,dif_neg pos.ne']
    split
    · rename_i small
      refine ⟨?_,by trivial,⟨pos,Children.leaf _,by trivial⟩,rfl⟩
      rw [Program.perm,Program.perm,← trivial g small,map_one]
    · rename_i big
      exact assembly_realizes g fit (not_lt.mp big)
        (ih _ (by omega) _ _ (by omega)) (ih _ (by omega) _ _ (by omega))

theorem action_exact (fit : a+n ≤ N) :
    (actionAt a fit g).perm = put a fit g ∧ (actionAt a fit g).Within a n ∧
      (actionAt a fit g).Valid := by
  by_cases pos : 0 < n
  · have h := action_realizes g fit pos
    exact ⟨h.perm,h.inside,h.valid⟩
  · rw [actionAt,dif_pos (by omega),← trivial g (by omega),map_one]
    exact ⟨rfl,by trivial,by trivial⟩

theorem action_public (fit : a+n ≤ N) (h : GroupN n) :
    (actionAt a fit g).clear = (actionAt a fit h).clear := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    conv_lhs => rw [actionAt]
    conv_rhs => rw [actionAt]
    split
    · rfl
    split
    · rfl
    simp only [assembly,clear,adj_clear]
    rw [bank_public fit (input g) (input h),bank_public fit (output g) (output h)]
    rw [ih _ (by omega) (upperChild g) _ (upperChild h),
      ih _ (by omega) (lowerChild g) _ (lowerChild h)]

end Fourier.Benes
