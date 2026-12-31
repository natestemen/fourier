import Fourier.StaircaseStripWord
import Fourier.RibbonSize
import Fourier.GridCoordinates

/-!
# From a skew strip to a fixed number of mutable lines

Enumerate every removable corner of the upper diagram even if the
strip is empty in that line. The exhausted data then depends only on
the upper diagram, independently of the chosen prefix tableau. Fill
the remaining entries with consecutive empty rows below the diagram.
This convention puts the padding in order and preserves strict gaps.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Rows
open DiagramWindow DiagramWindow.Ribbon YoungDiagram Contents Finset

variable (B : YoungDiagram) {r : ℕ}

def corners := (range B.card).filter fun j => B.rowLen (j+1) < B.rowLen j

theorem size : (corners B).card ≤ Nat.sqrt (2*B.card) :=
  staircase B _ fun _ h => (mem_filter.mp h).2

def order := (corners B).orderIsoOfFin rfl

def row (i : Fin r) : ℕ :=
  if h : i.val < (corners B).card then (order B ⟨i.val,h⟩).val
  else B.card+(i.val-(corners B).card)

theorem below (i : Fin (corners B).card) : (order B i).val < B.card :=
  mem_range.mp (mem_filter.mp (order B i).property).1

theorem bound (i : Fin r) : row B i < B.card+r := by
  rw [row]
  split
  · exact (below _ _).trans_le (Nat.le_add_right _ _)
  · omega

theorem mono : StrictMono (row B (r := r)) := by
  intro i j h
  rw [row,row]
  split_ifs with l u
  · exact (order B).strictMono (show (⟨i.val,l⟩ : Fin _) < ⟨j.val,u⟩ from h)
  · have := below B ⟨i.val,l⟩
    omega
  · omega
  · omega

theorem cover {A : YoungDiagram} (sub : Horizontal A B) (room : (corners B).card ≤ r) (j : ℕ) (h : A.rowLen j < B.rowLen j) :
    ∃ i : Fin r, row B i = j := by
  have row_lt : j < B.card := mem_range.mp
    (mem_filter.mp ((active_iff _ _ _).mpr h)).1
  have drop : B.rowLen (j+1) < B.rowLen j := ((horizontal_iff.mp sub j).2).trans_lt h
  obtain ⟨i,hi⟩ := (order B).surjective ⟨j,mem_filter.mpr ⟨mem_range.mpr row_lt,drop⟩⟩
  refine ⟨i.castLE room,?_⟩
  rw [row,dif_pos (show (i.castLE room).val < _ from i.isLt)]
  exact congrArg Subtype.val hi

variable {B} {A : YoungDiagram}

def lines (sub : Horizontal A B) (o : ℕ) (offset : B.card ≤ o) (r : ℕ) : Lines r where
  lo i := o+row B i-B.rowLen (row B i)
  hi i := o+row B i-A.rowLen (row B i)
  le i := Nat.sub_le_sub_left (horizontal_iff.mp sub _).1 _
  gap := by
    intro i j h
    have ij := mono B h
    have bound := (row_bound B (row B j)).trans offset
    have le := (B.rowLen_anti _ _ (Nat.succ_le_of_lt ij)).trans (horizontal_iff.mp sub _).2
    omega

variable (sub : Horizontal A B) (o : ℕ) (offset : B.card ≤ o)

theorem endpoint (i : Fin r) :
    (lines sub o offset r).hi i < o+B.card+r := by
  have := bound B i
  simp only [lines]
  omega

theorem cells (t : ℕ) (room : (corners B).card ≤ r) :
    (lines sub o offset r).present t ↔
      ∃ x : Cell, x ∈ B.cells \ A.cells ∧ t + x.2 = o+x.1 := by
  constructor
  · rintro ⟨i,lo,hi⟩
    let j := row B i
    have f : o+j-B.rowLen j < t := lo
    have g : t ≤ o+j-A.rowLen j := hi
    have h := (row_bound B j).trans offset
    have u := (horizontal_iff.mp sub j).1
    refine ⟨(j,o+j-t),mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr ?_,fun ha =>
      (not_lt.mpr ?_) (mem_iff_lt_rowLen.mp ha)⟩,?_⟩ <;> dsimp only <;> omega
  · rintro ⟨⟨j,k⟩,hx,eq⟩
    have a := mem_iff_lt_rowLen.mp (mem_sdiff.mp hx).1
    have b : A.rowLen j ≤ k := le_of_not_gt fun lt =>
      (mem_sdiff.mp hx).2 (mem_iff_lt_rowLen.mpr lt)
    obtain ⟨i,hi⟩ := cover B sub room j (b.trans_lt a)
    have h := (row_bound B j).trans offset
    refine ⟨i,?_,?_⟩ <;> simp only [lines,hi] <;> dsimp only at eq <;> omega

end Fourier.Staircase.Peel.Rows
