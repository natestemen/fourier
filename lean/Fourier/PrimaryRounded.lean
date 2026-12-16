import Fourier.PrimaryLabels
import Fourier.PanelChain

/-!
# The rounded virtual suffix

Round each row down to a multiple of a public spacing. The next
steps restore one cell per row until its full length is reached.
Empty steps have capacity zero and retain their public index.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open YoungDiagram DiagramWindow

variable {N l : ℕ} (D : YoungDiagram)

def rounded (l j : ℕ) : YoungDiagram where
  cells := D.cells.filter (fun a => a.2 < D.rowLen a.1 / l * l + j)
  isLowerSet := by
    intro a b h hb
    obtain ⟨m,t⟩ := Finset.mem_filter.mp hb
    refine Finset.mem_filter.mpr ⟨D.isLowerSet h m,lt_of_le_of_lt h.2 (t.trans_le ?_)⟩
    exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.div_le_div_right
      (D.rowLen_anti _ _ h.1))) _

theorem rounded_length (l j i : ℕ) :
    (rounded D l j).rowLen i = min (D.rowLen i) (D.rowLen i / l * l + j) := by
  have ext (x y : ℕ) (e : ∀ k, k < x ↔ k < y) : x = y :=
    le_antisymm (le_of_not_gt fun a => lt_irrefl _ ((e y).mp a))
      (le_of_not_gt fun a => lt_irrefl _ ((e x).mpr a))
  apply ext
  intro k
  rw [← mem_iff_lt_rowLen,lt_min_iff,← mem_iff_lt_rowLen]
  exact Finset.mem_filter

theorem rounded_le (l j : ℕ) : rounded D l j ≤ D := by
  apply contained.mpr
  intro i
  rw [rounded_length]
  exact min_le_left _ _

theorem rounded_initial (l i : ℕ) : (rounded D l 0).rowLen i = D.rowLen i / l * l := by
  rw [rounded_length,add_zero,min_eq_right (Nat.div_mul_le_self _ _)]

theorem rounded_finish (pos : 0 < l) : rounded D l l = D := by
  apply le_antisymm (rounded_le D _ _) (contained.mpr _)
  intro i
  have := Nat.mod_add_div (D.rowLen i) l
  rw [Nat.mul_comm] at this
  have := Nat.mod_lt (D.rowLen i) pos
  rw [rounded_length]
  omega

theorem rounded_step (l j : ℕ) : Vertical (rounded D l j) (rounded D l (j+1)) := by
  apply vertical_iff.mpr
  intro i
  rw [rounded_length,rounded_length]
  omega

def virtualSeries (B : Shape N) (l : ℕ) (pos : 0 < l) : Series N l where
  g := {
    left := rounded B.val l 0
    right := rounded B.val l 0
    capacity := fun
      | .row i => (rounded B.val l (i+1)).card - (rounded B.val l i).card
      | .col _ => 0
    sign := fun
      | .row _ => .vertical
      | .col _ => .horizontal }
  D := rounded B.val l
  valid i _ := rounded_step _ _ i
  finish := by rw [rounded_finish _ pos,B.property]

theorem virtual_tip (B : Shape N) (pos : 0 < l) :
    B.val = (virtualSeries B l pos).D l := (rounded_finish _ pos).symm

theorem virtual_neg (B : Shape N) (pos : 0 < l) :
    ∀ i < l, (virtualSeries B l pos).sign i = .vertical := fun _ _ => rfl

def anchor (D : YoungDiagram) : Root :=
  singleRoot (D := D) (Reading.seed .horizontal ⟨D,rfl⟩)

theorem anchor_unit (D : YoungDiagram) : rootDot D (anchor D) (anchor D) = 1 := by
  rw [anchor,rootDot_single,if_pos rfl]

end Fourier.Primary
