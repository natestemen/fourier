import Fourier.SliceWindow

/-!
# A local formula for every output of a window

Both relabelings are casts by the computed frontier and pending-table
equalities. On each exterior assignment the *entire* restriction of the
output is the local rectangle on the corresponding input restriction.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Strip Slice Arbitrary

variable {n r q b : ℕ} {a a' d d' : Frontier} {cs ds es : List Cell} (s : Orientation)

def reindexCut (ea : a = a') (ec : cs = ds) :
    (grid s).Cut a cs ≃ (grid s).Cut a' ds :=
  Equiv.cast (congrArg₂ (grid s).Cut ea ec)

theorem reindex_shape (ea : a = a') (ec : cs = ds) (x : (grid s).Cut a cs) :
    (reindexCut s ea ec x).shape = x.shape := by subst a' ds; rfl

theorem reindex_bits (ea : a = a') (x : (grid s).Cut a cs) :
    (reindexCut s ea rfl x).bits = x.bits := by subst a'; rfl

theorem reindex_circuit (ea : a = a') (ed : d = d') (ec : cs = ds)
    (av : Reachable n a' (ds ++ es)) (p : Route n a cs d) (p' : Route n a' ds d')
    (nd : a.Nodup) (fr : (cs ++ es).Nodup) (w : Space s a' (ds ++ es)) :
    transfer s av p' (List.Perm.refl (ds ++ es)) w ∘ reindexCut s ed (rfl : es = es) =
      circuit s p nd fr (w ∘ reindexCut s ea (congrArg (· ++ es) ec)) := by
  subst a' d' ds
  rfl

namespace Chunks.Window
variable (W : Window n b)

def placedInput (w : W.Source s) :=
  w ∘ reindexCut s W.start_frame (congrArg (· ++ W.rest) W.shift_cells)

def placedOutput (w : W.Target s) :=
  w ∘ reindexCut s W.end_frame (rfl : W.rest = W.rest)

variable (Y : W.place.Exit s)

def incoming (w : W.Source s) :=
  W.placedInput s w ∘ W.place.put Y W.placed (ready_initial W.rowsN W.colsN)

def outgoing (w : W.Target s) :=
  W.placedOutput s w ∘ W.place.put Y W.placed (Place.end_ready W.rowsN W.colsN)

theorem restricted (w : W.Source s) :
    W.outgoing s Y (W.ordinary s w) =
      Geometry.rectangle (W.place.signs Y) (W.incoming s Y w) := by
  have h := reindex_circuit s W.start_frame W.end_frame W.shift_cells W.reach
    (W.place.lift_path (schedule W.rowsN W.colsN)) W.legal.route W.placed.1 W.placed.2 w
  unfold outgoing placedOutput ordinary
  rw [h]
  exact W.place.path_restrict Y W.placed (schedule _ _) (ready_initial _ _) (Place.end_ready _ _) _

theorem all_outputs (w : W.Source s) :
    W.placedOutput s (W.ordinary s w) Y =
      Geometry.rectangle (W.place.signs Y) (W.incoming s Y w) (W.place.innerEnd Y) := by
  rw [← W.restricted s]
  unfold outgoing
  rw [Function.comp_apply,Place.fill_end]

end Chunks.Window
end Fourier.RectangleSchedule.UnitGrid
