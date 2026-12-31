import Fourier.StaircaseStripDiagram
import Fourier.CutBinary

/-!
# Recovering one-based box coordinates from the emitted signed content

For a fixed upper shape, record the maximal removable interval of
each corner row. The intervals are disjoint. Only their upper and
lower endpoints, the one-based row, and a common bias plus the row
are used in the reversible lookup. The prefix shape is not needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Box
open Contents Strip Young Young.StripSeed DiagramWindow YoungDiagram

structure Row where
  low : ℕ
  high : ℕ
  number : ℕ
  base : ℕ

def Row.Hit (u : Row) (t : ℕ) := u.low < t ∧ t ≤ u.high

def Row.Fits (u : Row) (w : ℕ) :=
  u.low < 2^w ∧ u.high < 2^w ∧ u.number < 2^w ∧ u.base < 2^w

def swap (s : Orientation) (x : Cell) := if Sign.vertical s then x.swap else x

def letter (s : Orientation) (d o : ℕ) (x : Cell) := (code s x + (o:ℤ)).toNat + 2^d

def plus (x : Cell) : Cell := (x.1+1,x.2+1)

variable {s : Orientation} {r d o : ℕ} {A B : YoungDiagram}
def line (B : YoungDiagram) (d o : ℕ) (i : Fin r) : Row :=
  let j := Rows.row B i
  ⟨o+j-B.rowLen j+2^d, o+j-B.rowLen (j+1)+2^d, j+1, o+j+1+2^d⟩

theorem numbered (B : YoungDiagram) (d o : ℕ) :
    Function.Injective (fun i : Fin r => (line B d o i).number) :=
  fun _ _ e => (Rows.mono B).injective (Nat.succ.inj e)

theorem disjoint {i j : Fin r} (h : i < j) (offset : B.card ≤ o) :
    (line B d o i).high < (line B d o j).low := by
  have ij := Rows.mono B h
  have le := B.rowLen_anti (Rows.row B i + 1) (Rows.row B j) (Nat.succ_le_of_lt ij)
  have bd := (row_bound B (Rows.row B j)).trans offset
  simp only [line, Nat.add_lt_add_iff_right]
  omega

theorem fits (room : o+B.card+r < 2^d) (i : Fin r) : (line B d o i).Fits (d+1) := by
  have := Rows.bound B i
  simp only [Row.Fits,line,pow_succ]
  omega

structure Found (F : Fin r → Row) (t : ℕ) (x : Cell) (i : Fin r) : Prop where
  hit : ∀ j, (F j).Hit t ↔ j = i
  row : ∀ j, (F j).number = x.1 ↔ j = i
  difference : (F i).base = t + x.2

theorem find (v : Horizontal A B) (room : (Rows.corners B).card ≤ r)
    (offset : B.card ≤ o) (d : ℕ) {x : Cell} (hx : x ∈ B.cells \ A.cells) :
    ∃ i : Fin r, Found (line B d o) ((Int.toNat ((x.1:ℤ)-x.2+o))+2^d) (plus x) i := by
  obtain ⟨j,l⟩ := x
  have hb : l < B.rowLen j := mem_iff_lt_rowLen.mp (Finset.mem_sdiff.mp hx).1
  have ha : A.rowLen j ≤ l := le_of_not_gt fun h =>
    (Finset.mem_sdiff.mp hx).2 (mem_iff_lt_rowLen.mpr h)
  obtain ⟨i,hi⟩ := Rows.cover B v room j (ha.trans_lt hb)
  have hor := (horizontal_iff.mp v j).2
  have bd := (row_bound B j).trans offset
  have le := B.rowLen_anti j (j+1) (by omega)
  let t := ((j:ℤ)-l+o).toNat+2^d
  have mem : (line B d o i).Hit t := by simp only [Row.Hit,line,hi,t]; omega
  refine ⟨i,fun k => ⟨fun hk => ?_,fun eq => eq.symm ▸ mem⟩,?_,?_⟩
  · change (line B d o k).Hit t at hk
    rcases lt_trichotomy k i with lt|e|gt
    · exact ((disjoint (B := B) (d := d) (o := o) lt offset).not_ge (mem.1.le.trans hk.2)).elim
    · exact e
    · exact ((disjoint (B := B) (d := d) (o := o) gt offset).not_ge (hk.1.le.trans mem.2)).elim
  · intro k
    simp only [plus,line,Nat.add_left_inj,← hi,(Rows.mono B).injective.eq_iff]
  · simp only [line,hi,plus]
    omega

theorem oriented (v : Valid s A B) (room : Diagram.count s B ≤ r)
    (offset : B.card ≤ o) (d : ℕ) {x : Cell} (hx : x ∈ B.cells \ A.cells) :
    ∃ i : Fin r, Found (line (Diagram.turn s B) d o) (letter s d o x)
      (swap s (plus x)) i := by
  cases s
  · have e : x.swap ∈ B.transpose.cells \ A.transpose.cells := by
      simpa [Finset.mem_sdiff] using hx
    exact find (Diagram.horizontal v) room ((Diagram.card _ _).trans_le offset) d e
  · exact find v room offset d hx

end Fourier.Staircase.Peel.Box
