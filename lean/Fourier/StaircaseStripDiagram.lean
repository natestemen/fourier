import Fourier.StaircaseStripRows

/-!
# Padded compact records for actual horizontal and vertical strips

The geometric order and the sign convention are those of StripSeed.
The common coordinate shift o is public. Bounds on the number of
active rows are needed only to certify that the record list is complete.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Diagram
open Young Young.StripSeed DiagramWindow DiagramWindow.Ribbon Contents Strip FiniteExterior
open Finset YoungDiagram

def turn : Orientation → YoungDiagram → YoungDiagram
  | .vertical, A => A.transpose
  | .horizontal, A => A

variable {s : Orientation} {A B : YoungDiagram} {k r : ℕ}

theorem card (s : Orientation) (A : YoungDiagram) : (turn s A).card = A.card := by
  cases s <;> simp [turn]

def count (s : Orientation) (B : YoungDiagram) := (Rows.corners (turn s B)).card

theorem horizontal (v : Valid s A B) : Horizontal (turn s A) (turn s B) := by
  cases s
  · exact TransposeBranch.horizontal v
  · exact v

theorem capacity (s : Orientation) (B : YoungDiagram) :
    count s B ≤ Nat.sqrt (2*B.card) := by
  simpa only [count,card] using Rows.size (turn s B)

variable (v : Valid s A B) (len : B.card = A.card+k) (o : ℕ) (offset : B.card ≤ o)

def lines (r : ℕ) := Rows.lines (horizontal v) o ((card _ _).trans_le offset) r

theorem grid (i : Fin r) : (lines v o offset r).hi i < o+B.card+r := by
  simpa only [lines,card] using Rows.endpoint (horizontal v) o ((card _ _).trans_le offset) i

theorem cell (x : Cell) (hx : x ∈ B.cells \ A.cells) (offset : B.card ≤ o) :
    0 ≤ code s x + (o:ℤ) := by
  have e := Shape.cell_bounds (⟨B,rfl⟩ : Shape B.card) (mem_sdiff.mp hx).1
  cases s <;> simp only [code] <;> omega

def shifted (j : Fin k) := (code s (v.order len j).val + (o:ℤ)).toNat

include offset in
theorem natural (j : Fin k) :
    (shifted v len o j : ℤ) = code s (v.order len j).val + o :=
  Int.toNat_of_nonneg (cell _ _ (v.order len j).property offset)

include offset in
theorem labels : Lines.labels o (shifted v len o) = v.labels len := by
  funext j
  have h : (shifted v len o j : ℝ) = (code s (v.order len j).val : ℝ) + o := by
    exact_mod_cast natural v len o offset j
  rw [Lines.labels,h,add_sub_cancel_right]
  rfl

theorem present (room : count s B ≤ r) (t : ℕ) :
    (lines v o offset r).present t ↔
      ∃ x : Cell, x ∈ B.cells \ A.cells ∧ (t:ℤ) = code s x + o := by
  rw [lines,Rows.cells _ _ _ t room]
  cases s
  · simp only [turn,code,mem_sdiff,mem_cells,mem_transpose]
    constructor
    · rintro ⟨⟨j,l⟩,hx,eq⟩
      exact ⟨(l,j),hx,by dsimp only at eq ⊢; omega⟩
    · rintro ⟨⟨j,l⟩,hx,eq⟩
      exact ⟨(l,j),hx,by dsimp only at eq ⊢; omega⟩
  · simp only [turn,code]
    exact exists_congr fun x => and_congr_right fun _ => by omega

theorem lists (room : count s B ≤ r) : (lines v o offset r).Lists (shifted v len o) := by
  constructor
  · intro i j lt
    rw [← Int.ofNat_lt,natural v len o offset,natural v len o offset]
    exact add_lt_add_left (v.sortedZ len lt) _
  · intro t
    rw [present _ _ _ room]
    constructor
    · rintro ⟨j,rfl⟩
      exact ⟨_,(v.order len j).property,natural v len o offset j⟩
    · rintro ⟨x,hx,eq⟩
      obtain ⟨j,e⟩ := (v.order len).surjective ⟨x,hx⟩
      exact ⟨j,Int.ofNat_inj.mp (by rw [natural v len o offset,e,eq])⟩

variable (a : Plan)

def stock (spare : r < a.K) (fits : o+B.card+r ≤ 2^a.d) : Stock a r where
  lines := lines v o offset r
  fits := ⟨fun i => (grid _ _ _ i).trans_le fits,spare.le⟩
  spare := spare

theorem shared {C : YoungDiagram} (u : Valid s C B) (spare : r < a.K)
    (fits : o+B.card+r ≤ 2^a.d) :
    (stock v o offset a spare fits).exhausted =
      (stock u o offset a spare fits).exhausted := rfl

end Fourier.Staircase.Peel.Diagram
