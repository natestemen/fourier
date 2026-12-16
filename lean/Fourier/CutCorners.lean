import Fourier.PieriGaps
import Fourier.FilteredStep

/-!
# The cells added at a moving cut

Identify the one-box edges of both reconstructed chains. The old
chain grows only for a finite input. In either chain the actual cell
has exactly the content used by the corresponding wire.
-/

noncomputable section
namespace Fourier.Boundary.Nodes.Window
open Contents Young.PieriDetour

variable {n h : ℕ} {b : Nodes n} (w : b.Window h) (ok : w.Chronology)

def emittedBox (j : Fin h) (r : Fin (n+1)) : Cell :=
  (r.val, (w.emittedShape ok j.val).rowLen r.val)

def oldBox (j : Fin h) (i : Fin n) : Cell :=
  (i.val, (w.oldShape ok j.val).rowLen i.val)

theorem emitted_adds (pad : Padded b) (j : Fin h) (r : Fin (n+1)) (hr : w.q j = b.x r) :
    Adds (w.emittedShape ok j.val) (w.emittedShape ok (j.val+1)) (w.emittedBox ok j r) := by
  constructor
  · simp [emittedBox, YoungDiagram.mem_iff_lt_rowLen]
  · rw [w.emitted_insert ok pad j r hr, ← w.emitted_len ok pad j.val r, Int.toNat_natCast]
    rfl

theorem old_adds (pad : Padded b) (j : Fin h) (i : Fin n) (hi : w.p j = some (b.y i)) :
    Adds (w.oldShape ok j.val) (w.oldShape ok (j.val+1)) (w.oldBox ok j i) := by
  constructor
  · simp [oldBox, YoungDiagram.mem_iff_lt_rowLen]
  · rw [w.old_insert ok pad j i hi, ← w.old_len ok pad j.val i, Int.toNat_natCast]
    rfl

theorem emitted_content (pad : Padded b) (j : Fin h) (r : Fin (n+1)) (hr : w.q j = b.x r) :
    content (w.emittedBox ok j r) = (w.q j : ℝ) := by
  unfold content emittedBox
  simp only [w.emitted_len ok pad, emitted, w.selected_x j r hr j,
    lt_self_iff_false, if_false, add_zero, add_sub_cancel_right]

theorem old_content (pad : Padded b) (j : Fin h) (i : Fin n) (hi : w.p j = some (b.y i)) :
    content (w.oldBox ok j i) = (b.y i : ℝ) := by
  unfold content oldBox
  simp only [w.old_len ok pad, old, Y, if_pos ((w.remaining_selected hi _).mpr le_rfl)]
  congr 1
  ring


theorem emitted_coord (pad : Padded b) (j : Fin h) (r : Fin (n+1)) (hr : w.q j = b.x r) :
    (w.localTable ok j).q r = content (w.emittedBox ok j r) :=
  Young.PieriGaps.row_coord (w.emitted_adds ok pad j r hr) r rfl

theorem old_coord (pad : Padded b) (j : Fin h) (i : Fin n) (hi : w.p j = some (b.y i)) :
    (w.localTable ok j).p i.succ = some (content (w.oldBox ok j i)) :=
  Young.PieriGaps.col_coord (w.old_adds ok pad j i hi) i rfl

/-- On a detour the two identified corners are the same physical cell. -/
theorem detour_box (pad : Padded b) (j : Fin h) (r : Fin (n+1)) (i : Fin n)
    (hr : w.q j = b.x r) (hi : w.p j = some (b.y i))
    (bad : ¬ w.oldShape ok (j.val+1) ≤ w.emittedShape ok j.val) :
    w.oldBox ok j i = w.emittedBox ok j r := by
  obtain ⟨d,_,_,hold,hout⟩ := w.detour_cell ok pad j bad
  have a := w.old_adds ok pad j i hi
  have e := w.emitted_adds ok pad j r hr
  have ha := a.mem
  have he := e.mem
  rw [hold,Finset.mem_insert] at ha
  rw [hout,Finset.mem_insert] at he
  exact (ha.resolve_right a.fresh).trans (he.resolve_right e.fresh).symm

end Fourier.Boundary.Nodes.Window
