import Fourier.StaircaseCauchyMoveStrip

/-!
# Fitting a horizontal strip into the interval tape

An extended row is a strict drop of the upper partition. Thus the same
capacity used by the upper partition suffices even before coalescing.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move

open Finset
variable {a : Plan} {D E : YoungDiagram}

theorem horizontal (h : Horizontal D E) (small : E.card < 2^a.d)
    (cap : Nat.sqrt (2*E.card) ≤ a.K) : ∃ F : Edges a, Grows a D E F := by
  let s := (range E.card).filter fun i => D.rowLen i < E.rowLen i
  have t := horizontal_iff.mp h
  have count : Fintype.card ↥s ≤ Fintype.card (Fin a.K) := by
    rw [Fintype.card_coe,Fintype.card_fin]
    exact (Ribbon.staircase E s (fun i hi => (t i).2.trans_lt (mem_filter.mp hi).2)).trans cap
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le count
  let f (i : Fin a.K) : Interval := if p : ∃ j, e j = i then
      let k := p.choose.val
      ⟨k,k+1,E.rowLen k - D.rowLen k⟩
    else ⟨0,0,0⟩
  refine ⟨f,?_,card_le_card (YoungDiagram.cells_subset_iff.mpr h.1),?_⟩
  · intro i
    unfold f
    split
    · next p =>
        exact ⟨Nat.le_succ _,
          (show p.choose.val + 1 ≤ E.card from mem_range.mp (mem_filter.mp p.choose.property).1).trans_lt small⟩
    · exact ⟨le_rfl,Nat.two_pow_pos _⟩
  · intro j
    have eq : E.rowLen j - D.rowLen j =
        ∑ i ∈ s, if i = j then E.rowLen i - D.rowLen i else 0 := by
      rw [sum_ite_eq' s j]
      split
      · rfl
      · next ne =>
        have le := (t j).1
        by_contra! hn
        have lt : D.rowLen j < E.rowLen j := by omega
        have b := (Contents.Shape.cell_bounds (⟨E,rfl⟩ : Contents.Shape E.card)
          (i := j) (j := D.rowLen j) (YoungDiagram.mem_iff_lt_rowLen.mpr lt)).1
        exact ne (mem_filter.mpr ⟨mem_range.mpr b,lt⟩)
    suffices q : E.rowLen j - D.rowLen j = ∑ i, changed (f i) j by
      rw [← q,Nat.add_sub_of_le (t j).1]
    rw [eq,← sum_attach]
    refine Fintype.sum_of_injective e e.injective _ _ ?_ ?_
    · intro i ne
      have p : ¬ ∃ k, e k = i := ne
      simp only [f,dif_neg p,changed,ite_self]
    · intro i
      have p : ∃ k, e k = e i := ⟨i,rfl⟩
      simp only [f,dif_pos p,e.injective p.choose_spec,changed]
      split <;> split <;> omega

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
