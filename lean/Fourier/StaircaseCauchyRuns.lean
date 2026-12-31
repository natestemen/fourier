import Fourier.StaircaseCauchyGeometry

/-!
# Independent short profiles for the two diagrams

A profile stores the diagram area, then the multiplicity of each
positive column height, in arbitrary order. Empty slots contribute
zero. The two profiles can be generated independently.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Finset DiagramWindow

structure Run where
  height : ℕ
  width : ℕ

abbrev ListAt (a : Plan) := Fin (a.K-1) → Run

structure Describes (a : Plan) (D : YoungDiagram) (A : ListAt a) : Prop where
  small : ∀ i, (A i).height ≤ D.card ∧ (A i).width ≤ D.card
  rows : ∀ j, D.rowLen j =
    ∑ i, if j < (A i).height then (A i).width else 0

namespace Disclosure

variable (D : YoungDiagram)

def drops := (range D.card).filter fun i => D.rowLen (i+1) < D.rowLen i

theorem telescoping (j : ℕ) : D.rowLen j =
    ∑ i ∈ drops D, if j < i+1 then D.rowLen i - D.rowLen (i+1) else 0 := by
  have general (n : ℕ) :
      D.rowLen j = D.rowLen (max j n) +
        ∑ i ∈ range n, if j < i+1 then D.rowLen i - D.rowLen (i+1) else 0 := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have := D.rowLen_anti n (n+1) (Nat.le_succ _)
      rcases le_or_gt j n with e|e
      · rw [max_eq_right e] at ih
        rw [max_eq_right (by omega),if_pos (by omega)]
        omega
      · rw [max_eq_left e.le] at ih
        rw [max_eq_left e,if_neg (by omega)]
        omega
  have e := general D.card
  have empty : D.rowLen (max j D.card) = 0 := by
    by_contra! ne
    have h := (Contents.Shape.cell_bounds (⟨D,rfl⟩ : Contents.Shape D.card)
      (i := max j D.card) (j := 0) (YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero ne))).1
    omega
  rw [empty,zero_add] at e
  rw [e,drops,sum_filter]
  refine sum_congr rfl fun i _ => ?_
  split <;> split <;> omega

variable {a : Plan} (e : ↥(drops D) ↪ Fin (a.K-1))

def array (i : Fin (a.K-1)) : Run :=
  if h : ∃ j, e j = i then
    let k := h.choose.val
    ⟨k+1,D.rowLen k - D.rowLen (k+1)⟩
  else ⟨0,0⟩

theorem ok : Describes a D (array D e) where
  small i := by
    rw [array]
    split
    · next h =>
      exact ⟨mem_range.mp (mem_filter.mp h.choose.property).1,
        (Nat.sub_le _ _).trans (row_bound _ _)⟩
    · exact ⟨Nat.zero_le _,Nat.zero_le _⟩
  rows j := by
    rw [telescoping,← sum_attach]
    refine Fintype.sum_of_injective e e.injective _ _ ?_ ?_
    · intro i ne
      have p : ¬ ∃ k, e k = i := ne
      simp [array,p]
    · intro i
      have p : ∃ j, e j = e i := ⟨i,rfl⟩
      rw [array,dif_pos p,e.injective p.choose_spec]

end Disclosure

theorem exists_list (a : Plan) (D : YoungDiagram) (cap : Nat.sqrt (2*D.card) ≤ a.K-1) :
    ∃ A : ListAt a, Describes a D A := by
  have count : Fintype.card ↥(Disclosure.drops D) ≤ Fintype.card (Fin (a.K-1)) := by
    rw [Fintype.card_coe,Fintype.card_fin]
    exact (Ribbon.staircase D _ (fun _ h => (mem_filter.mp h).2)).trans cap
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le count
  exact ⟨_,Disclosure.ok D e⟩

theorem grid_list {b : ℕ} (n p r : ℕ) (D : YoungDiagram) (le : D.card ≤ b) :
    ∃ A : ListAt (gridPlan n p r b), Describes (gridPlan n p r b) D A :=
  exists_list _ _ (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 le))

end Runs
end Cuts
end Fourier.Staircase.Cauchy
