import Fourier.SliceBridge
import Fourier.SingletonRunRanks

/-!
# A grid kernel using only contracted rectangles

Each exterior assignment specifies the two old shapes. The arbitrary
old fills are auxiliary coordinates for the open embedding. The same
fills are used at both ends and the correctness proof works for every
choice. Slots without a saved record have zero input on the promise.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Geometry Strip Contents Layout Contents.Reading.Bank

variable {n b : ℕ} {s : Orientation}
namespace Window
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)

def readInput : W.Source s →ₗ[ℂ] (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ where
  toFun := W.incoming s Y
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def roots : (W.place.active Y).Ends :=
  ⟨Classical.choice (tableau_nonempty _),Classical.choice (tableau_nonempty _)⟩

def process (d : (W.place.active Y).Ends) (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC) :=
  (Slice.run (W.place.signs Y) (W.contracted_signs Y zR zC) rfl
    (W.contracted_top Y zR zC sch hc) d).comp (W.readInput Y)

def selected : W.Source s →ₗ[ℂ] (W.place.active Y).OpenOutput W.rowsN W.colsN → ℂ :=
  if hr : ∃ z, W.file (W.key false) = some z then
    if hc : ∃ z, W.file (W.key true) = some z then
      W.process Y sch (W.roots Y) hr.choose hc.choose hc.choose_spec
    else 0
  else 0

def assignment (y : W.LabelAt s) : W.place.Exit s :=
  (reindexCut s W.end_frame (rfl : W.rest = W.rest)).symm y

def onWindow (s : Orientation) : W.Source s →ₗ[ℂ] W.Target s where
  toFun f y :=
    let D := W.assignment y
    W.selected D sch f (W.place.innerEnd D)
  map_add' f g := by
    funext y
    exact congrFun (map_add (W.selected (W.assignment y) sch) f g) _
  map_smul' c f := by
    funext y
    exact congrFun (map_smul (W.selected (W.assignment y) sch) c f) _

theorem missing (c : Bool) (h : ¬ ∃ z, W.file (W.key c) = some z)
    {f : W.Source s} (ok : W.Signed s f) : f = 0 := by
  have eq : W.file (W.key c) = none := by
    cases z : W.file (W.key c) with
    | none => rfl
    | some a => exact (h ⟨a,z⟩).elim
  cases c
  · change W.file (meeting W.task).left.id = none at eq
    have ready := ok.1
    rw [Request.Ready,eq] at ready
    exact ready
  · change W.file (meeting W.task).right.id = none at eq
    have ready := ok.2
    rw [Request.Ready,eq] at ready
    exact ready

end Window

def groupedGrid (sch : Schedule b) (n : ℕ) (s : Orientation) : Kernel n b s :=
  fun W => W.onWindow sch s

end Fourier.RectangleSchedule.UnitGrid.Chunks
