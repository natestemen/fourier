import Fourier.GridGrouped
import Fourier.SingletonSigns

/-!
# The full QFT with contracted signed crossings

At each scheduled encounter the actual saved labels determine the
capacities after exterior hits have been removed. The input and output
placements use the same active order. The ideal forward map only crosses
the grouped rectangle. All missing-file branches are zero, and the
restored bank is clean on every input.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Geometry Strip Contents Layout Contents.Reading.Bank

variable {n b : ℕ} {s : Orientation}
namespace Window
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
  (zR : W.MemoryAt false) (zC : W.MemoryAt true)
  (hr : W.file (W.key false) = some zR) (hc : W.file (W.key true) = some zC)
  {f : W.Source s} (ok : W.Signed s f)

include hr ok in
theorem process_eq (T : Fill (W.place.active Y).right) (U : Fill (W.place.active Y).left) :
    W.process Y sch (T,U) zR zC hc f = W.outgoing s Y (W.ordinary s f) := by
  have h := W.output_supported Y zR zC sch hr hc T U ok
  rw [process, LinearMap.comp_apply]
  exact Slice.run_target (W.place.signs Y) (W.contracted_signs Y zR zC) rfl
    (W.contracted_top Y zR zC sch hc) T U (W.balance Y) (W.thin Y)
    (W.contracted_balance Y zR zC sch hr hc) (W.incoming s Y f)
    (W.outgoing s Y (W.ordinary s f)) (W.restricted s Y f) h

include ok in
theorem selected_eq :
    W.selected Y sch f = W.outgoing s Y (W.ordinary s f) := by
  unfold selected
  split
  next rows =>
    split
    next cols =>
      exact W.process_eq Y sch rows.choose cols.choose rows.choose_spec cols.choose_spec ok
        (W.roots Y).1 (W.roots Y).2
    next no =>
      rw [W.missing true no ok,map_zero,map_zero]
      rfl
  next no =>
    rw [W.missing false no ok,map_zero,map_zero]
    rfl

include ok in
theorem onWindow_eq : W.onWindow sch s f = W.ordinary s f := by
  funext y
  let D := W.assignment y
  change W.selected D sch f (W.place.innerEnd D) = _
  rw [W.selected_eq D sch ok,outgoing,Function.comp_apply,Slice.Place.fill_end]
  exact congrArg (W.ordinary s f) ((reindexCut s W.end_frame rfl).apply_symm_apply y)

end Window

theorem grouped_correct (sch : Schedule b) (n : ℕ) (s : Orientation) :
    Correct (groupedGrid sch n s) :=
  fun W _ ok => W.onWindow_eq sch ok

theorem grouped_fourier (sch : Schedule b) (small : n ≤ b) (s : Orientation)
    (v : GroupN n → ℂ) (m : Record n b) (l : Label n) :
    runBank sch small (groupedGrid sch n s) v m (lastLabel s l) =
      if m = blank _ then fourier n v l else 0 :=
  grid_fourier sch small (grouped_correct sch n s) v m l

end Fourier.RectangleSchedule.UnitGrid.Chunks
