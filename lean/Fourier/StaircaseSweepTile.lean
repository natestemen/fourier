import Fourier.StaircaseWeightRuns
import Fourier.GridFourier

/-!
# One meeting of two runs at an arbitrary frontier

A run is a bounded interval of physical names. The incident runs are
adjacent on the current boundary. The two exterior pieces can be
arbitrary shuffles, as required in the middle of the staircase.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open RectangleSchedule.UnitGrid.Chunks Strip Young

structure Run (n : ℕ) where
  lo : ℕ
  size : ℕ
  fit : lo + size ≤ n
  deriving DecidableEq

variable {n k : ℕ}

namespace Run

def ofSlots (T : Slots n k) : Run n := ⟨T.offset,k,T.fit⟩
def slots (A : Run n) : Slots n A.size := ⟨A.lo,A.fit⟩
def hi (A : Run n) := A.lo + A.size
def Inside (A : Run n) (x : ℕ) : Prop := A.lo ≤ x ∧ x < A.hi

theorem order (A : Run n) : A.lo ≤ A.hi := Nat.le_add_right _ _
theorem bound (A : Run n) : A.hi ≤ n := A.fit
theorem size_eq (A : Run n) : A.hi - A.lo = A.size := Nat.add_sub_cancel_left _ _

end Run

structure Frame (n : ℕ) where
  rows : Run n
  cols : Run n
  pre : Frontier
  post : Frontier
  low : Weave rows.hi n 0 cols.lo pre
  high : Weave 0 rows.lo cols.hi n post

namespace Frame

variable (W : Frame n)

def entry := W.pre ++ rowList W.rows.lo W.rows.hi ++ colList W.cols.lo W.cols.hi ++ W.post
def exit := W.pre ++ colList W.cols.lo W.cols.hi ++ rowList W.rows.lo W.rows.hi ++ W.post
def cells := square W.rows.lo W.rows.hi W.cols.lo W.cols.hi

theorem start : W.pre.length = n - W.rows.hi + W.cols.lo := by
  simpa only [Nat.sub_zero] using W.low.size

theorem route : Route n W.entry W.cells W.exit :=
  square_route W.pre W.post W.rows.bound W.rows.order W.cols.order W.start

def side (c : Bool) := if c then W.cols else W.rows
def height (c : Bool) := (W.side (!c)).hi
theorem height_le (c : Bool) : W.height c ≤ n := (W.side _).bound

end Frame

structure Tile (n : ℕ) extends Frame n where
  rest : List Cell
  reach : Reachable n toFrame.entry (toFrame.cells ++ rest)

def axis (c : Bool) : Axis := if c then .columns else .rows

/-- The orientation at the right of a crossing fixes both signs. -/
def sign (d : Orientation) (c : Bool) : Orientation := if c then d else DiagramWindow.dualSign d

def Character {a : Frontier} {cs : List Cell} (s d : Orientation) (c : Bool)
    (U : Run n) (h : Reachable n a cs) (v : Space s a cs) : Prop :=
  ∀ g : GroupN U.size, U.slots.anyCarrier (axis c) s h g v =
    ((sign d c).character g : ℂ) • v

namespace Tile
variable (W : Tile n) (s : Orientation)

def finish : Reachable n W.exit W.rest := W.reach.traverse W.route
abbrev Source := Space s W.entry (W.cells ++ W.rest)
abbrev Target := Space s W.exit W.rest
abbrev LabelAt := (grid s).Cut W.exit W.rest
def ordinary : W.Source s ≃ₗ[ℂ] W.Target s :=
  transfer s W.reach W.route (List.Perm.refl _)
def Signed (d : Orientation) (v : W.Source s) :=
  ∀ c : Bool, Character s d c (W.side c) W.reach v

theorem output_signed {d : Orientation} {v : W.Source s} (ok : W.Signed s d v) (c : Bool) :
    Character s d c (W.side c) W.finish (W.ordinary s v) := by
  intro g
  apply ((W.side c).slots.any_natural_transfer (axis c) s W.reach W.route
    (List.Perm.refl _) g v).trans
  exact (congrArg (W.ordinary s) (ok c g)).trans (map_smul _ _ _)

end Tile
end Fourier.Staircase.Sweep
