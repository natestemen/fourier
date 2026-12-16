import Fourier.MovingBoundary
import Fourier.MovingStream
import Fourier.WireDeletion

/-!
# The local Pieri table read from the two current diagrams

The row register uses padded row numbers. Column zero is the star
and column i+1 refers to old row i. On a legal path each crossing
is computed from the old shape immediately after the letter and the
emitted shape immediately before it. The original blocked positions
can be restored or dropped without changing any tested coefficient.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Boundary.Nodes.Window
open SignedWindow SignedWindow.Data Equiv Exterior Triangular

variable {n h : ℕ} {b : Nodes n}

def paddedTable (n : ℕ) (K L : YoungDiagram) : Data (Fin (n+1)) (Fin (n+1)) where
  q r := (L.rowLen r.val : ℝ) - r.val
  p := Fin.cases none fun i => some ((K.rowLen i.val : ℝ) - i.val - 1)
  row _ := 1
  col _ := 1

theorem strict_rows (D : YoungDiagram) (m : ℕ) :
    StrictAnti fun r : Fin m => (D.rowLen r.val : ℝ) - r.val := by
  intro r s h
  have he : (D.rowLen s.val : ℝ) ≤ D.rowLen r.val :=
    Nat.cast_le.mpr (D.rowLen_anti _ _ h.le)
  have hlt : (r.val : ℝ) < s.val := Nat.cast_lt.mpr h
  dsimp
  linarith

theorem padded_cols (K L : YoungDiagram) : Function.Injective (paddedTable n K L).p := by
  intro a c he
  cases a using Fin.cases <;> cases c using Fin.cases <;>
    simp [paddedTable] at he ⊢
  exact (strict_rows K n).injective he

def label (b : Nodes n) (r : b.Label) : Fin (n+1) := (OrderDual.ofDual r).val

variable (w : b.Window h) (ok : w.Chronology)

/-- The independently rebuilt, fully padded local table. -/
def localTable (j : Fin h) :=
  paddedTable n (w.oldShape ok (j.val+1)) (w.emittedShape ok j.val)

theorem stationary (pad : Padded b) (j : Fin h) (r : Fin (n+1)) (hr : r ∉ Set.range (label b)) :
    (w.localTable ok j).p r = some ((w.localTable ok j).q r) := by
  have removed : r ∉ b.keep := fun he => hr ⟨OrderDual.toDual ⟨r,he⟩,rfl⟩
  cases r using Fin.cases with
  | zero => exact (removed b.keep_zero).elim
  | succ i =>
    have he : b.x i.succ = b.y i :=
      le_antisymm (b.lower i) (le_of_not_gt fun lt => removed ((b.keep_succ i).mpr lt))
    have ha := w.old_len ok pad (j.val+1) i
    have hb := w.emitted_len ok pad j.val i.succ
    rw [old, (w.blocked_fixed i he _).2] at ha
    rw [emitted, (w.blocked_fixed i he _).1, he, Fin.val_succ] at hb
    have eq : (w.oldShape ok (j.val+1)).rowLen i.val =
        (w.emittedShape ok j.val).rowLen (i.val+1) := by omega
    simp [localTable, paddedTable, eq]
    ring

variable (Q : b.table.normalized.Out h) (τ : Perm (Fin h))
  (P : b.table.normalized.In h) (σ : Perm (Fin h))

theorem deletion (good : (selected Q τ P σ).Chronology) (pad : Padded b) (j : Fin h) :
    Deletion ((selected Q τ P σ).localTable good j) (stepTable Q τ P σ j) (label b) where
  inj := fun _ _ he => OrderDual.ofDual.injective (Subtype.ext he)
  rows := (strict_rows _ _).injective
  cols := padded_cols _ _
  q a := (geometric_stepOutput Q τ P σ good pad j a).symm
  p a := by
    generalize hx : label b a = x
    cases x using Fin.cases with
    | zero =>
      have he : a = b.interlaced.star := OrderDual.ofDual.injective (Subtype.ext hx)
      subst a
      exact (stepInput_star P σ j).symm
    | succ i => exact (geometric_stepInput Q τ P σ good pad j a i hx).symm
  dropped := (selected Q τ P σ).stationary good pad j

/-- Recover every entry on the retained coordinates from the actual
shapes, without an updated list of spectator weights. -/
theorem rebuild (good : (selected Q τ P σ).Chronology) (pad : Padded b) (j : Fin h) :
    (((selected Q τ P σ).localTable good j).normalized.particle).submatrix (label b) (label b) =
      (stepTable Q τ P σ j).normalized.particle :=
  (deletion Q τ P σ good pad j).particle

def crossing (good : (selected Q τ P σ).Chronology) (j : Fin h) : ℂ :=
  ((selected Q τ P σ).localTable good j).normalized.particle
    (label b (reorder Q.val τ j)) (label b (reorder P.val σ j))

/-- Literal product of diagram crossings. Reject a word if its two
boundary chains violate the horizontal-strip condition at any cut. -/
def diagramProduct : ℂ :=
  if g : ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t then
    ∏ j, crossing Q τ P σ ((selected Q τ P σ).chronology_iff.mpr g) j
  else 0

theorem stream_product (pad : Padded b)
    (l : Legal (b.table.normalized.rows Q ∘ τ)) (m : OldLegal (b.table.normalized.cols P) σ) :
    b.table.stream h (reorder Q.val τ) (reorder P.val σ) = diagramProduct Q τ P σ := by
  rw [diagramProduct]
  split
  next g =>
    have good := (selected Q τ P σ).chronology_iff.mpr g
    have ok := (selected_admissible Q τ P σ).mp good
    rw [stream, CausalSweep.network, Matrix.of_apply]
    refine Finset.prod_congr rfl fun i _ => ?_
    have hw := stepWeak Q τ P σ i b.interlaced.normalizedBoundary l m
      (noInversion_of_admissible Q τ P σ ok i)
    rw [gate_at Q τ P σ i hw, ← rebuild Q τ P σ good pad i]
    rfl
  next g =>
    have bad := mt (admissible_iff_horizontal Q τ P σ).mp g
    rw [stream_entry b.interlaced Q τ P σ l m, physicalEntry, if_neg bad]

end Fourier.Boundary.Nodes.Window
