import Fourier.StaircaseCauchyMoveHorizontal
import Fourier.TransposeBranch

/-!
# Fitting a vertical strip into the interval tape

Each changed column contributes one interval, from its old height
to its new height. Distinct intervals cannot meet on a row.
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

theorem vertical (h : Vertical D E) (small : E.card < 2^a.d)
    (cap : Nat.sqrt (2*E.card) ≤ a.K) : ∃ F : Edges a, Grows a D E F := by
  let s := (range E.card).filter fun i => D.transpose.rowLen i < E.transpose.rowLen i
  have t := horizontal_iff.mp (Young.TransposeBranch.horizontal h)
  have count : Fintype.card ↥s ≤ Fintype.card (Fin a.K) := by
    rw [Fintype.card_coe,Fintype.card_fin]
    have b := Ribbon.staircase E.transpose s (fun i hi => (t i).2.trans_lt (mem_filter.mp hi).2)
    rw [Young.TransposeBranch.card_transpose] at b
    exact b.trans cap
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le count
  let f (i : Fin a.K) : Interval := if p : ∃ j, e j = i then
      let k := p.choose.val
      ⟨D.transpose.rowLen k,E.transpose.rowLen k,1⟩
    else ⟨0,0,0⟩
  refine ⟨f,?_,card_le_card (YoungDiagram.cells_subset_iff.mpr h.1),?_⟩
  · intro i
    unfold f
    split
    · next p =>
        exact ⟨(t p.choose.val).1,(row_bound E.transpose p.choose.val).trans_lt
          (by rwa [Young.TransposeBranch.card_transpose])⟩
    · exact ⟨le_rfl,Nat.two_pow_pos _⟩
  · intro j
    have l := vertical_iff.mp h j
    have u (A : YoungDiagram) (k : ℕ) : j < A.transpose.rowLen k ↔ k < A.rowLen j := by
      rw [← YoungDiagram.mem_iff_lt_rowLen,YoungDiagram.mem_transpose,Prod.swap_prod_mk,
        YoungDiagram.mem_iff_lt_rowLen]
    have eq : E.rowLen j - D.rowLen j =
        ∑ i ∈ s, if i = D.rowLen j then E.rowLen j - D.rowLen j else 0 := by
      rw [sum_ite_eq' s (D.rowLen j)]
      split
      · rfl
      · next ne =>
        by_contra! hn
        have lt : D.rowLen j < E.rowLen j := by omega
        have b := (Contents.Shape.cell_bounds (⟨E,rfl⟩ : Contents.Shape E.card)
          (i := j) (j := D.rowLen j) (YoungDiagram.mem_iff_lt_rowLen.mpr lt)).2
        have v := (u E _).mpr lt
        have z := u D (D.rowLen j)
        exact ne (mem_filter.mpr ⟨mem_range.mpr b,by omega⟩)
    suffices q : E.rowLen j - D.rowLen j = ∑ i, changed (f i) j by
      rw [← q,Nat.add_sub_of_le l.1]
    rw [eq,← sum_attach]
    refine Fintype.sum_of_injective e e.injective _ _ ?_ ?_
    · intro i ne
      have p : ¬ ∃ k, e k = i := ne
      simp only [f,dif_neg p,changed,ite_self]
    · intro i
      have p : ∃ k, e k = e i := ⟨i,rfl⟩
      simp only [f,dif_pos p,e.injective p.choose_spec,changed]
      have z := u D i.val
      have v := u E i.val
      split <;> split <;> omega

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
