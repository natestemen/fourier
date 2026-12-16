import Fourier.PieriDetour
import Fourier.DiagramWindow

/-!
# Transposing the local branching data

Swapping the row and column coordinates preserves the product order,
so it transports tableau chains without changing their labels. The
branching weights are unchanged and all physical contents change sign.
The product transport below works with a square root at each cell as
well as with the rational factors themselves.
-/

noncomputable section
namespace Fourier.Young.TransposeBranch
open Contents YoungDiagram PieriDetour
open scoped Classical

variable {n : ℕ} {A B : YoungDiagram} {d : Cell}

@[simp] theorem card_transpose (A : YoungDiagram) : A.transpose.card = A.card := by
  simp [YoungDiagram.card, YoungDiagram.transpose, Equiv.finsetCongr_apply]

def shape (μ : Shape n) : Shape n := ⟨μ.val.transpose, (card_transpose _).trans μ.property⟩

def cells (A : YoungDiagram) : ↥A.cells ≃ ↥A.transpose.cells where
  toFun c := ⟨c.val.swap, by simpa only [mem_cells, mem_transpose, Prod.swap_swap] using c.property⟩
  invFun c := ⟨c.val.swap, by simpa only [mem_cells, mem_transpose] using c.property⟩
  left_inv c := Subtype.ext (Prod.swap_swap c.val)
  right_inv c := Subtype.ext (Prod.swap_swap c.val)

/-- Transpose all cells while keeping the tableau's insertion order. -/
def tableaux (μ : Shape n) : Tableau μ ≃ Tableau (shape μ) where
  toFun T := ⟨T.val.trans (cells μ.val), fun i j h => T.property i j (Prod.swap_lt_swap.mp h)⟩
  invFun T := ⟨T.val.trans (cells μ.val).symm, fun i j h => T.property i j (Prod.swap_lt_swap.mp h)⟩
  left_inv T := Tableau.ext fun i => Prod.swap_swap (T.box i)
  right_inv T := Tableau.ext fun i => Prod.swap_swap (T.box i)

@[simp] theorem box_transpose (μ : Shape n) (T : Tableau μ) (i : Fin n) :
    ((tableaux μ) T).box i = (T.box i).swap := rfl

private theorem dim_eq (μ : Shape n) : dimension μ.val = Fintype.card (Tableau μ) := by
  rcases μ with ⟨μ,h⟩
  subst n
  rfl

@[simp] theorem dimension_transpose (A : YoungDiagram) : dimension A.transpose = dimension A := by
  let μ : Shape A.card := ⟨A,rfl⟩
  exact (dim_eq (shape μ)).trans ((Fintype.card_congr (tableaux μ)).symm.trans (dim_eq μ).symm)

@[simp] theorem alpha_transpose (A B : YoungDiagram) :
    alpha A.transpose B.transpose = alpha A B := by simp [alpha]

@[simp] theorem content_swap (d : Cell) : content d.swap = -content d := by
  simp [content, neg_sub]

@[simp] theorem eigen_transpose (μ : Shape n) (T : Tableau μ) (i : Fin n) :
    eigen (shape μ) (tableaux μ T) i = -eigen μ T i := content_swap (T.box i)

theorem adds (e : Adds A B d) : Adds A.transpose B.transpose d.swap where
  fresh := by simpa only [mem_cells, mem_transpose, Prod.swap_swap] using e.fresh
  cells := by
    ext c
    rw [mem_cells, mem_transpose, ← mem_cells, e.cells, Finset.mem_insert,
      Finset.mem_insert]
    simp only [mem_cells, mem_transpose]
    exact or_congr (by constructor <;> intro h <;> simpa using congrArg Prod.swap h) Iff.rfl

theorem horizontal (h : DiagramWindow.Vertical A B) :
    DiagramWindow.Horizontal A.transpose B.transpose := by
  refine ⟨YoungDiagram.transpose_mono h.1, ?_⟩
  intro i j k hi hni hj hnj
  simp only [mem_transpose, Prod.swap_prod_mk] at hi hni hj hnj
  exact h.2 k i j hi hni hj hnj

theorem vertical (h : DiagramWindow.Horizontal A B) :
    DiagramWindow.Vertical A.transpose B.transpose := by
  refine ⟨YoungDiagram.transpose_mono h.1, ?_⟩
  intro i j k hj hnj hk hnk
  simp only [mem_transpose, Prod.swap_prod_mk] at hj hnj hk hnk
  exact h.2 j k i hj hnj hk hnk

@[simp] theorem skew_mem_swap :
    d.swap ∈ B.transpose.cells \ A.transpose.cells ↔ d ∈ B.cells \ A.cells := by
  simp [Finset.mem_sdiff]

theorem skew_mem :
    d ∈ B.transpose.cells \ A.transpose.cells ↔ d.swap ∈ B.cells \ A.cells := by
  simp [Finset.mem_sdiff]

def skew (A B : YoungDiagram) :
    ↥(B.cells \ A.cells) ≃ ↥(B.transpose.cells \ A.transpose.cells) where
  toFun c := ⟨c.val.swap, skew_mem_swap.mpr c.property⟩
  invFun c := ⟨c.val.swap, skew_mem.mp c.property⟩
  left_inv c := Subtype.ext (Prod.swap_swap c.val)
  right_inv c := Subtype.ext (Prod.swap_swap c.val)

variable {M : Type*} [CommMonoid M]

theorem prod_skew (A B : YoungDiagram) (f : Cell → M) :
    (∏ d ∈ B.transpose.cells \ A.transpose.cells, f d) =
      ∏ d ∈ B.cells \ A.cells, f d.swap := by
  symm
  refine Finset.prod_bij (fun d _ => d.swap) (fun _ hd => skew_mem_swap.mpr hd)
    (fun _ _ _ _ he => ?_) (fun d hd => ⟨d.swap,skew_mem.mp hd,Prod.swap_swap d⟩) (fun _ _ => rfl)
  simpa using congrArg Prod.swap he

theorem prod_content (A B : YoungDiagram) (f : ℝ → M) :
    (∏ d ∈ B.transpose.cells \ A.transpose.cells, f (content d)) =
      ∏ d ∈ B.cells \ A.cells, f (-content d) := by
  rw [prod_skew]
  simp only [content_swap]

theorem row_product (A B : YoungDiagram) (q : ℝ) (f : ℝ → M) :
    (∏ d ∈ B.transpose.cells \ A.transpose.cells, f (1 + 1 / (-q - content d))) =
      ∏ d ∈ B.cells \ A.cells, f (1 - 1 / (q - content d)) := by
  rw [prod_skew]
  refine Finset.prod_congr rfl fun d _ => congrArg f ?_
  rw [content_swap, show -q - -content d = -(q - content d) by ring, div_neg]
  simp only [sub_eq_add_neg]

theorem col_product (A B : YoungDiagram) (p : ℝ) (f : ℝ → M) :
    (∏ d ∈ B.transpose.cells \ A.transpose.cells, f (1 - 1 / (-p - content d))) =
      ∏ d ∈ B.cells \ A.cells, f (1 + 1 / (p - content d)) := by
  rw [prod_skew]
  refine Finset.prod_congr rfl fun d _ => congrArg f ?_
  rw [content_swap, show -p - -content d = -(p - content d) by ring, div_neg, sub_neg_eq_add]

end Fourier.Young.TransposeBranch
