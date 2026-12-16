import Fourier.ReindexCell
import Fourier.Boundary

/-!
# The singleton window from the two boundaries of a Young diagram

For equal input and output shapes, cancellation removes exactly the
flat row steps. The surviving row and column labels are the corners
and the distinguished star of the content sweep.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents Contents.Corners Boundary

variable {n : ℕ} (μ : Shape (n+1))

def nodes : Nodes (n+1) :=
  ofRows (fun i => μ.val.rowLen i.val) (fun i => μ.val.rowLen i.val)
    (fun _ _ h => μ.val.rowLen_anti _ _ h) (fun _ _ h => μ.val.rowLen_anti _ _ h)
    (fun i => ⟨Nat.le_succ _, μ.val.rowLen_anti _ _ (Nat.le_succ i.val)⟩)

theorem drop_iff (i : Fin (n+1)) :
    i.succ ∈ (nodes μ).keep ↔ μ.val.rowLen (i.val+1) < μ.val.rowLen i.val := by
  rw [Boundary.Nodes.keep_succ]
  simp only [nodes, ofRows, Fin.val_succ]
  omega

private def pos (i : Drop μ.val) : Fin (n+1) :=
  ⟨i.val, (Shape.cell_bounds μ (i := i.val) (j := μ.val.rowLen i.val - 1) (end_mem μ i)).1⟩

private def indices : Option (Drop μ.val) → (nodes μ).Label
  | none => OrderDual.toDual ⟨0, (nodes μ).keep_zero⟩
  | some i => OrderDual.toDual ⟨(pos μ i).succ, (drop_iff μ _).mpr i.property⟩

private def indexEquiv : Option (Drop μ.val) ≃ (nodes μ).Label := by
  refine Equiv.ofBijective (indices μ) ⟨?_, ?_⟩
  · rintro (_|i) (_|j) he <;>
      have e := congrArg (fun a : (nodes μ).Label => (OrderDual.ofDual a).val) he
    · rfl
    · exact ((pos μ j).succ_ne_zero e.symm).elim
    · exact ((pos μ i).succ_ne_zero e).elim
    · change (pos μ i).succ = (pos μ j).succ at e
      exact congrArg some (Subtype.ext (congrArg Fin.val (Fin.succ_injective _ e)))
  · intro a
    let t := OrderDual.ofDual a
    have go (j : Fin (n+2)) (hj : j ∈ (nodes μ).keep) :
        ∃ x, indices μ x = OrderDual.toDual (⟨j,hj⟩ : ↥(nodes μ).keep) := by
      cases j using Fin.cases with
      | zero => exact ⟨none,rfl⟩
      | succ i => exact ⟨some ⟨i.val,(drop_iff μ i).mp hj⟩, rfl⟩
    exact go t.val t.property

def rowLabels : Up μ ≃ (nodes μ).Label :=
  (riseEquiv μ).symm.trans (indexEquiv μ)

def colLabels : Option (Down μ) ≃ (nodes μ).Label :=
  (Equiv.optionCongr (dropEquiv μ).symm).trans (indexEquiv μ)

private theorem row_contents (u : Up μ) : (nodes μ).table.q (rowLabels μ u) = upX μ u := by
  obtain ⟨i,rfl⟩ := (riseEquiv μ).surjective u
  have h : (riseEquiv μ i).val.val.cells \ μ.val.cells = {newCell μ i} := by
    rw [rise_cells]
    ext x
    by_cases he : x = newCell μ i <;> simp [he]
    exact newCell_out μ i
  rw [upX, ← delta_eq, delta, h, Finset.sum_singleton]
  simp only [rowLabels, Equiv.trans_apply, Equiv.symm_apply_apply]
  have he : (OrderDual.ofDual (indexEquiv μ i)).val.val = newRow μ i := by cases i <;> rfl
  have eq := congrArg (fun r : ℕ => (μ.val.rowLen r : ℝ) - r) he
  simp only [Boundary.Nodes.table, nodes, ofRows, newCell, Int.cast_sub, Int.cast_natCast]
  exact eq

private theorem col_contents (j : Option (Down μ)) :
    (nodes μ).table.p (colLabels μ j) = j.map (downY μ) := by
  cases j with
  | none => rfl
  | some d =>
    obtain ⟨i,rfl⟩ := (dropEquiv μ).surjective d
    have h : μ.val.cells \ (dropEquiv μ i).val.val.cells = {endCell μ i} := by
      rw [drop_cells]
      ext x
      by_cases he : x = endCell μ i <;> simp [he]
      exact end_mem μ i
    rw [Option.map_some, downY, ← delta_eq, delta, h, Finset.sum_singleton]
    have hp : 1 ≤ μ.val.rowLen i.val := by have := i.property; omega
    change (nodes μ).table.p (indexEquiv μ (some ((dropEquiv μ).symm (dropEquiv μ i)))) = _
    rw [Equiv.symm_apply_apply]
    change some (((μ.val.rowLen i.val : ℤ) - (i.val : ℤ) - 1 : ℤ) : ℝ) = _
    simp [endCell, Nat.cast_sub hp]
    ring

/-- No premises about coordinates, normalization or multiplicities. -/
theorem window_cell :
    (nodes μ).table.normalized.particle.submatrix (rowLabels μ) (colLabels μ) = byContent μ :=
  reindex_cell μ _ _ _ (row_contents μ) (col_contents μ)

end Fourier.Young.Grid
