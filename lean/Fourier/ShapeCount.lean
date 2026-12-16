import Fourier.Contents

/-!
# Finiteness of the shapes of size n

Each row and column has at most n cells. Restriction to the n by n
square therefore retains the whole diagram, including for n = 0.
This argument does not use a dimension identity for tableaux.
-/

namespace Fourier.Contents.Shape

variable {n : ℕ}

theorem cell_bounds (μ : Shape n) {i j : ℕ} (h : (i,j) ∈ μ.val) :
    i < n ∧ j < n := by
  constructor
  · refine (YoungDiagram.mem_iff_lt_colLen.mp h).trans_le ?_
    rw [YoungDiagram.colLen_eq_card]
    exact (Finset.card_filter_le _ _).trans_eq μ.property
  · refine (YoungDiagram.mem_iff_lt_rowLen.mp h).trans_le ?_
    rw [YoungDiagram.rowLen_eq_card]
    exact (Finset.card_filter_le _ _).trans_eq μ.property

/-- The membership table on the finite square determines the diagram. -/
def cellsInSquare (μ : Shape n) (i j : Fin n) : Bool :=
  decide ((i.val, j.val) ∈ μ.val)

theorem cellsInSquare_injective (n : ℕ) :
    Function.Injective (cellsInSquare (n := n)) := by
  intro μ ν h
  apply Subtype.ext
  apply SetLike.ext
  rintro ⟨i,j⟩
  by_cases hb : i < n ∧ j < n
  · have he := congrFun (congrFun h ⟨i,hb.1⟩) ⟨j,hb.2⟩
    simpa [cellsInSquare] using he
  · exact iff_of_false (fun hm => hb (cell_bounds μ hm)) (fun hm => hb (cell_bounds ν hm))

noncomputable instance (n : ℕ) : Fintype (Shape n) :=
  Fintype.ofInjective _ (cellsInSquare_injective n)

end Fourier.Contents.Shape
