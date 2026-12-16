import Fourier.SliceThin

/-!
# Concrete output label for a fixed pair of tableau extensions
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Young Young.Cut.Panel Young.StripSeed Contents Geometry Edge Geometry.EndSpace

variable {r q i : ℕ} {g : Geometry} (last : g.rank q = rowRank g r)
  (thin : ∀ e, g.capacity e ≤ 1) {T : Fill g.right} {U : Fill g.left}
  {A : Shape (g.rank q)} {X Z : Tableau A} (hx : Extends T X) (hz : Extends U Z)

theorem vertical_thin (thin : ∀ e, g.capacity e ≤ 1) :
    ∀ e, (vertical g).capacity e ≤ 1 := by
  intro e
  cases e <;> exact thin _

def word (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    (hx : Extends T X) (hz : Extends U Z) : g.OpenOutput r q :=
  g.lastSeam r q (EndSpace.join (reading last thin hx)
    (reading (g := vertical g) (vertical_rank g q).symm (vertical_thin thin) hz))

theorem last_shape (x : g.Seam r q q) : (g.lastSeam r q x).shape = x.shape :=
  transport_shapes (g := g)
    (show seam r q q = finalPath r q by simp [seam,finalPath])
    (show remainingColumns r q q = [] by simp [remainingColumns]) x

theorem word_rows (hi : i ≤ r) :
    (word last thin hx hz).shape (r-i+q) = path X (rowRank g i) := by
  rw [word,last_shape]
  exact on_row r q _ _ i hi

theorem word_cols (hi : i ≤ q) :
    (word last thin hx hz).shape i = path Z (g.rank i) := by
  rw [word,last_shape]
  exact (on_col (reading last thin hx)
    (reading (g := vertical g) (vertical_rank g q).symm (vertical_thin thin) hz)
    i hi).trans (congrArg (path Z) (vertical_rank g i))

/-- Amplitudes of the exterior-controlled cut, in the actual two-index
Young coordinates. `T` and `U` are the two fixed old paths. -/
def output (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    (T : Fill g.right) (U : Fill g.left) (v : g.OpenOutput r q → ℂ) (l : Label (g.rank q)) : ℂ :=
  if hx : Extends T l.2.1 then
    if hz : Extends U l.2.2 then v (word last thin hx hz) else 0
  else 0

theorem output_at (v : g.OpenOutput r q → ℂ) :
    output last thin T U v ⟨A,X,Z⟩ = v (word last thin hx hz) := by
  simp [output,hx,hz]

theorem based (T : Fill g.right) (U : Fill g.left) (v : g.OpenOutput r q → ℂ)
    (l : Label (g.rank q)) (h : output last thin T U v l ≠ 0) :
    Extends T l.2.1 ∧ Extends U l.2.2 := by
  unfold output at h
  split at h
  · split at h
    · exact ⟨by assumption,by assumption⟩
    · contradiction
  · contradiction

end Fourier.RectangleSchedule.UnitGrid.Slice
