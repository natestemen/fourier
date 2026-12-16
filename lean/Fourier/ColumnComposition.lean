import Fourier.ColumnUnitary

/-!
# The public rectangle as a sequence of entire columns

Adjacent columns use different presentations of one seam. The relabeling
here transports only equal public schedules. It leaves physical vertices
and individual bits unchanged. The recurrence follows by splitting the
unique typed route of the actual rectangle.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule
variable {a b : Frontier} {cs ds : List Cell} {r q j : ℕ}

theorem remaining_step (r : ℕ) (hj : j < q) :
    remainingColumns r q j = column r j ++ remainingColumns r q (j+1) := by
  unfold remainingColumns
  rw [show q-j = q-(j+1)+1 by omega, List.range'_succ]
  rfl

theorem seam_ready (r : ℕ) (hj : j ≤ q) :
    Ready r q (seam r q j) (remainingColumns r q j) :=
  ⟨cells r j,cells_split r hj,completed r hj⟩

def seamPath (r : ℕ) (hj : j ≤ q) :
    Path r q (seam r q j) (remainingColumns r q j) (finalPath r q) :=
  Classical.choice ((seam_ready r hj).remaining.path (seam_ready r hj))

namespace Geometry
variable {g : Geometry}

abbrev Seam (g : Geometry) (r q j : ℕ) := g.Cut (seam r q j) (remainingColumns r q j)

def transport (g : Geometry) (ea : a = b) (ec : cs = ds) : g.Cut a cs ≃ g.Cut b ds := by
  subst b ds
  exact Equiv.refl _

theorem transport_shapes (ea : a = b) (ec : cs = ds) (x : g.Cut a cs) :
    (g.transport ea ec x).shape = x.shape := by
  subst b ds
  rfl

theorem transport_bits (ea : a = b) (ec : cs = ds) (x : g.Cut a cs)
    (t : Cell) (ht : t ∈ ds) :
    (g.transport ea ec x).bits ⟨t,ht⟩ = x.bits ⟨t,ec.symm ▸ ht⟩ := by
  subst b ds
  rfl

def firstSeam (g : Geometry) (r q : ℕ) :
    g.Cut (initial r q) (cells r q) ≃ g.Seam r q 0 :=
  g.transport (by simp [seam, initial, cols,List.range_eq_range'])
    (by simp [cells,remainingColumns,List.range_eq_range'])

def lastSeam (g : Geometry) (r q : ℕ) :
    g.Seam r q q ≃ g.Cut (finalPath r q) [] :=
  g.transport (by simp [seam,finalPath]) (by simp [remainingColumns])

def openSeam (g : Geometry) (r : ℕ) (hj : j < q) :
    g.Seam r q j ≃ g.ColumnStart r q j :=
  g.transport rfl (remaining_step r hj)

theorem openSeam_shape (x : g.Seam r q j) (hj : j < q) :
    (g.openSeam r hj x).shape = x.shape := transport_shapes _ _ _

theorem openSeam_bits (x : g.Seam r q j) (hj : j < q) (t : Cell)
    (ht : t ∈ column r j ++ remainingColumns r q (j+1)) :
    (g.openSeam r hj x).bits ⟨t,ht⟩ = x.bits ⟨t,(remaining_step r hj).symm ▸ ht⟩ :=
  transport_bits _ _ _ _ _

def renameSpace {X Y : Type} (e : X ≃ Y) : (X → ℂ) ≃ₗ[ℂ] (Y → ℂ) :=
  LinearEquiv.funCongrLeft ℂ ℂ e.symm

theorem renameSpace_apply {X Y : Type} (e : X ≃ Y) (v : X → ℂ) (y : Y) :
    renameSpace e v y = v (e.symm y) := rfl

variable (signs : g.Opposite r q)

theorem transport_path (ea : a = b) (ec : cs = ds) (p : Path r q a cs (finalPath r q))
    (t : Path r q b ds (finalPath r q)) (x : g.Cut a cs → ℂ) :
    p.product (compressed (splits signs)) x =
      t.product (compressed (splits signs)) (renameSpace (g.transport ea ec) x) := by
  subst b ds
  rw [Subsingleton.elim p t]
  rfl

def remainder (hj : j ≤ q) :
    (g.Seam r q j → ℂ) →ₗ[ℂ] (g.Cut (finalPath r q) [] → ℂ) :=
  (seamPath r hj).product (compressed (splits signs))

def advance (hj : j < q) : (g.Seam r q j → ℂ) →ₗ[ℂ] (g.Seam r q (j+1) → ℂ) :=
  (columnMap signs hj).comp (renameSpace (g.openSeam r hj)).toLinearMap

theorem remainder_step (hj : j < q) (x : g.Seam r q j → ℂ) :
    remainder signs hj.le x = remainder signs hj (advance signs hj x) := by
  have h := transport_path signs rfl (remaining_step r hj) (seamPath r hj.le)
    ((crossing r hj).appendPath (seamPath r hj)) x
  rw [Segment.product_append] at h
  exact h

theorem remainder_last (x : g.Seam r q q → ℂ) :
    remainder signs le_rfl x = renameSpace (g.lastSeam r q) x :=
  transport_path signs (by simp [seam,finalPath]) (by simp [remainingColumns])
    (seamPath r (le_refl q)) (.nil (finalPath r q)) x

def through : (j : ℕ) → j ≤ q →
    (g.Cut (initial r q) (cells r q) → ℂ) →ₗ[ℂ] (g.Seam r q j → ℂ)
  | 0, _ => (renameSpace (g.firstSeam r q)).toLinearMap
  | j+1, hj => (advance signs hj).comp (through j (by omega))

theorem split_rectangle (hj : j ≤ q) (x : g.Cut (initial r q) (cells r q) → ℂ) :
    rectangle signs x = remainder signs hj (through signs j hj x) := by
  induction j with
  | zero =>
    exact transport_path signs (by simp [seam, initial, cols,List.range_eq_range'])
      (by simp [cells,remainingColumns,List.range_eq_range'])
      (schedule r q) (seamPath r hj) x
  | succ j ih =>
    exact (ih (by omega)).trans (remainder_step signs hj _)

theorem rectangle_columns (x : g.Cut (initial r q) (cells r q) → ℂ) :
    rectangle signs x = renameSpace (g.lastSeam r q) (through signs q le_rfl x) := by
  rw [split_rectangle signs (le_refl q),remainder_last]


theorem advance_single (hj : j < q) (x : g.Seam r q j) :
    advance signs hj (Pi.single x 1) =
      columnMap signs hj (Pi.single (g.openSeam r hj x) 1) := by
  suffices e : renameSpace (g.openSeam r hj) (Pi.single x 1) =
      Pi.single (g.openSeam r hj x) 1 by
    exact congrArg (columnMap signs hj) e
  funext y
  simp [renameSpace_apply,Pi.single_apply,Equiv.symm_apply_eq]

theorem advance_entry (hj : j < q) (x : g.Seam r q j → ℂ) (y : g.ColumnEnd r q j) :
    advance signs hj x y =
      ∑ z : g.Seam r q j, columnMap signs hj (Pi.single (g.openSeam r hj z) 1) y * x z := by
  have he : x = ∑ z, x z • (Pi.single z 1 : g.Seam r q j → ℂ) := by
    funext z
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [he,map_sum,Finset.sum_apply]
  apply Finset.sum_congr rfl
  intro z _
  rw [map_smul,Pi.smul_apply,smul_eq_mul,advance_single,mul_comm]

theorem through_next (hj : j < q) (x : g.Cut (initial r q) (cells r q) → ℂ)
    (y : g.ColumnEnd r q j) :
    through signs (j+1) hj x y = ∑ z : g.Seam r q j,
      columnMap signs hj (Pi.single (g.openSeam r hj z) 1) y * through signs j hj.le x z :=
  advance_entry signs hj _ y

end Geometry
end Fourier.RectangleSchedule
