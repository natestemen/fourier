import Fourier.FmmStrict
import Fourier.WindowUnitary

/-!
# From a signed window to the finite multipole geometry

Only unmatched coordinates enter the approximation. Translate all
their contents together onto a nonnegative integer grid, preserving
both residue products and the exact signs of the Cauchy entries.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open FiniteExterior Fmm

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {d : Data α β} {p : Plan}

/-- Coordinates of the free minor, including the capacity for the star. -/
structure Placement (d : Data α β) (p : Plan) where
  offset : ℝ
  x : d.X → ℕ
  y : d.Y → ℕ
  x_at : ∀ i, (x i : ℝ) = d.nodeX i + offset
  y_at : ∀ j, (y j : ℝ) = d.nodeY j + offset
  x_fit : ∀ i, x i < 2^p.d
  y_fit : ∀ j, y j < 2^p.d
  size : Fintype.card d.X ≤ p.K

namespace Placement

variable (w : Placement d p) (g : d.DistinctNodes) (f : d.FreeWeights)

def strict : Fmm.Strict p d.X d.Y where
  x := w.x
  y := w.y
  a i := d.row i.val
  b j := d.col j.val
  x_grid := w.x_fit
  y_grid := w.y_fit
  x_inj i j e := d.x_inj g (add_right_cancel (by rw [← w.x_at, ← w.x_at, e] :
    d.nodeX i + w.offset = d.nodeX j + w.offset))
  y_inj i j e := d.y_inj g (add_right_cancel (by rw [← w.y_at, ← w.y_at, e] :
    d.nodeY i + w.offset = d.nodeY j + w.offset))
  disjoint i j e := d.xy i j (add_right_cancel (by rw [← w.x_at, ← w.y_at, e] :
    d.nodeX i + w.offset = d.nodeY j + w.offset))
  card := d.free_card g f
  cap := w.size
  a_pos i := by rw [f.row _ i.property]; exact Real.sqrt_pos.2 (f.rowPos _ i.property)
  b_pos j := by rw [f.col _ j.property.1]; exact Real.sqrt_pos.2 (f.colPos _ j.property.1)
  a_sq i := by
    simp only [w.x_at,w.y_at,add_sub_add_right_eq_sub]
    exact d.row_residue g f i
  b_sq j := by
    simp only [w.x_at,w.y_at,add_sub_add_right_eq_sub]
    exact d.col_residue g f j

theorem matrix : (w.strict g f).geom.matrix = d.strictPart := by
  rw [Fmm.Strict.as_cauchy]
  ext i j
  cases j <;> simp only [strictPart,Cauchy.matrix,Matrix.of_apply,strict,w.x_at,w.y_at,
    add_sub_add_right_eq_sub]

theorem blocks :
    d.particle.submatrix (d.splitRows g) (d.splitCols g f) =
      Matrix.fromBlocks (1 : Matrix d.Forced d.Forced ℂ) 0 0 (w.strict g f).geom.matrix := by
  rw [w.matrix]; exact d.particle_blocks g f

end Placement
end Fourier.SignedWindow.Data
