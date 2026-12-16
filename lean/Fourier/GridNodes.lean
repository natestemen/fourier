import Fourier.GridBlock

/-!
# The nodes of a singleton Young cell

Two equal abscissae would make two nonzero rows proportional. Two
equal ordinates would make two columns proportional. Either contradicts
the established orthogonality. Opposite nodes are distinct by the axial
distance theorem in a two-step extension.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents

variable {n : ℕ} (μ : Shape (n+1))

def upX (u : Up μ) := edge u.property
def downY (d : Down μ) := edge d.property

private theorem distinguish {I J : Type} [Fintype I] [Fintype J] [DecidableEq J]
    (A : Matrix I J ℝ) (h : Aᵀ * A = 1)
    (r s : ℝ) (hr : r ≠ 0) (a b : J) (e : ∀ i, A i a * r = A i b * s) : a = b := by
  by_contra hn
  have eq : (Aᵀ * A) a a * r = (Aᵀ * A) a b * s := by
    simp only [Matrix.mul_apply, Finset.sum_mul, mul_assoc, e]
  simp [h, hn, hr] at eq

theorem upX_injective : Function.Injective (upX μ) := by
  intro u v he
  have h : ((cell μ)ᵀ)ᵀ * (cell μ)ᵀ = 1 := by rw [Matrix.transpose_transpose, cell_rows]
  apply distinguish _ h (weight μ v.val) (weight μ u.val) (weight_pos _ _).ne' u v
  intro a
  unfold upX at he
  cases a <;> simp only [Matrix.transpose_apply, cell, Matrix.of_apply, he, div_eq_mul_inv] <;> ring

theorem downY_injective : Function.Injective (downY μ) := by
  intro a b he
  apply Option.some.inj
  apply distinguish _ (cell_columns μ) (weight a.val μ) (weight b.val μ)
    (weight_pos _ _).ne' (some a) (some b)
  intro u
  unfold downY at he
  simp only [cell, Matrix.of_apply, he]
  have ha := (weight_pos a.val μ).ne'
  have hb := (weight_pos b.val μ).ne'
  field_simp

theorem xy_ne (u : Up μ) (d : Down μ) : upX μ u ≠ downY μ d := by
  obtain ⟨T⟩ := tableau_nonempty d.val
  let P := addLast d.property T
  let Q := addLast u.property P
  have e := Young.generator_axial (i := (Fin.last n).castSucc) (j := Fin.last (n+1)) rfl Q
  have eq : eigen u.val Q (Fin.last n).castSucc = downY μ d := by
    rw [downY, ← edge_eq d.property T]
    simp only [Q, P, eigen, Tableau.content, addLast_box]
  rw [eq, show eigen u.val Q (Fin.last (n+1)) = upX μ u from edge_eq u.property P] at e
  intro h
  rw [h, sub_self, mul_zero] at e
  exact zero_ne_one e

end Fourier.Young.Grid
