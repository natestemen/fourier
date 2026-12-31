import Fourier.StaircaseExchangeSocketHeader

/-!
# The backup vertex is an input of the reverse writer

At an internal boundary this follows from the inequality of
rows. At the right end, the stored endpoint of the header takes
the place of a vertex outside the file.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
open CliffordT

variable {m n c q d w : ℕ} {s : Array.Slot} (hs : s ∈ Array.order c q)
    {j : ℕ} (ne : j ≠ pin c s)

private theorem outside (z : Fin (file m c q)) :
    ∀ k, Fin.natAdd n (Fin.natAdd (size m c d w) z) ≠ aux m n c q d w k := by
  intro k h
  have t := congrArg Fin.val h
  simp only [Fin.val_natAdd] at t
  have := (aux_in m n c q d w k).2
  omega

include ne in
private theorem other (lt : j < 2*c+q) (i : Fin (vertexSize m)) (l : Fin (vertexSize m+1)) :
    Fin.natAdd (2*c*q) (finProdFinEquiv (⟨j,lt⟩,i)) ≠ (index s hs).chosen m l := by
  cases l using Fin.cases with
  | zero =>
    rw [Touch.bit_at]
    intro h
    have t := congrArg Fin.val h
    simp only [Touch.bit,Fin.val_natAdd,Fin.val_castAdd] at t
    omega
  | succ l =>
    rw [Touch.cell_at,Touch.cell]
    intro h
    have e := finProdFinEquiv.injective (Fin.natAdd_injective _ _ h)
    exact ne (congrArg (fun x => x.1.val) e)

include ne in
theorem neighbor_in (i : Fin (vertexSize m)) :
    Mux.Free (lastTarget m n c q d w s hs) (neighbor m n c q d w j i) := by
  unfold neighbor
  split
  · rename_i lt
    refine ⟨?_,outside _⟩
    intro l h
    apply other hs ne lt i l
    exact Fin.natAdd_injective _ _ (Fin.natAdd_injective _ _ h)
  · apply Literal.back
    constructor
    · simp only [Inside,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
      omega
    · intro l h
      have t := congrArg Fin.val h
      simp only [aux,toHeader,Fin.val_natAdd,Fin.val_castAdd] at t
      omega

include ne in
theorem backLayout :
    Mux.Layout (lastTarget m n c q d w s hs) (enable m n c q d w s hs)
      (restore m n c q d w j) := by
  refine ⟨Literal.back hs (enable_in _ _ _ _ _ _ _ hs),?_,fun i => Inside.back hs (aux_in _ _ _ _ _ _ i)⟩
  intro l
  cases l using Fin.cases with
  | zero =>
    rw [restore,Fin.cons_zero]
    exact Literal.back hs (constant_in _ _ _ _ _ _ _)
  | succ l =>
    rw [restore,Fin.cons_succ]
    exact neighbor_in hs ne l

end Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
