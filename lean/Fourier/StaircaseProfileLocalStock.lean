import Fourier.StaircaseProfileLocalLines
import Fourier.StaircaseProfileMenus

/-!
# The physical endpoint record depends on a single edge

All active intervals and all padded coordinates are computed from
the changed cells, their orientation, and public parameters. A record
reader need not reconstruct any other part of the tableau path.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.LocalRows
open CliffordT CliffordT.Boolean DiagramWindow DiagramWindow.Ribbon
open Young Young.StripSeed YoungDiagram Finset Contents Peel Strip Sweep

variable {s : Orientation} {A B : YoungDiagram} {N p t b k q n : ℕ}

def rotate (s : Orientation) (x : Cell) : Cell :=
  if s = .vertical then x.swap else x

def changed (s : Orientation) (E : Finset Cell) := E.image (rotate s)

theorem changes (s : Orientation) (A B : YoungDiagram) :
    changed s (B.cells \ A.cells) =
      (Diagram.turn s B).cells \ (Diagram.turn s A).cells := by
  cases s
  · ext ⟨i,j⟩
    simp only [changed,rotate,if_true,mem_image,mem_sdiff,Diagram.turn,mem_cells,mem_transpose]
    constructor
    · rintro ⟨⟨l,r⟩,h,e⟩
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
      exact h
    · exact fun h => ⟨(j,i),h,rfl⟩
  · have h : rotate .horizontal = id := by funext i; simp [rotate]
    rw [changed,h,Finset.image_id]
    rfl

variable (v : Valid s A B) (cap : B.card ≤ b) (large : b ≤ 2*N)

def chart (v : Valid s A B) (cap : B.card ≤ b) : Lines (Track.cap b) :=
  lines _ (Diagram.horizontal v) ((Diagram.card _ _).trans_le cap)

theorem height (i : Fin (Track.cap b)) : (chart v cap).hi i < b+b+Track.cap b :=
  endpoint _ _ _

def compact (v : Valid s A B) (cap : B.card ≤ b) (large : b ≤ 2*N) (p t : ℕ) :
    Stock (allocation N p t b) (Track.cap b) where
  lines := chart v cap
  fits := ⟨fun i => (height v cap i).trans (Word.room large),Nat.le_succ _⟩
  spare := Nat.lt_succ_self _

theorem safe (p t : ℕ) : (compact v cap large p t).Safe := by
  intro i
  have h := ((chart v cap).le i).trans_lt (height v cap i)
  exact (Nat.succ_le_of_lt h).trans_lt (Word.room large)

theorem capacity (s : Orientation) (cap : B.card ≤ b) :
    Nat.sqrt (2*(Diagram.turn s B).card) ≤ Track.cap b := by
  rw [Diagram.card]
  exact Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ cap)

theorem complete (t : ℕ) :
    (chart v cap).present t ↔ (Diagram.lines v b cap (Track.cap b)).present t := by
  have r := capacity s cap
  exact (present (Diagram.horizontal v) ((Diagram.card _ _).trans_le cap) t r).trans
    (Rows.cells _ _ _ _ ((Rows.size _).trans r)).symm

theorem lists (len : B.card = A.card+k) :
    (chart v cap).Lists (Diagram.shifted v len b) := by
  have e := Diagram.lists v len b cap ((Diagram.capacity _ _).trans
    (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 cap)))
  exact ⟨e.sorted,fun t => (e.range t).trans (complete v cap t).symm⟩

include v cap in
theorem size : (names (changed s (B.cells \ A.cells))).card ≤
    min (B.card-A.card) (Track.cap b) := by
  rw [changes,rows]
  have h := horizontal_records (Diagram.horizontal v)
  rw [Diagram.card,Diagram.card] at h
  exact h.trans (min_le_min le_rfl (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ cap)))

variable (L : Slot N p t b q) (tag : Bits q)

def reads (s : Orientation) (E : Finset Cell) :=
  let S := changed s E
  L.Correct tag (Record.mode s)
    (Bank.flatten (fun i : Fin (Track.cap b) => Stock.raise (allocation N p t b).d (lo S b i)))
    (Bank.flatten (fun i : Fin (Track.cap b) => Stock.raise (allocation N p t b).d (hi S b i)))

theorem supplies (ok : reads L tag s (B.cells \ A.cells)) :
    Supplies L tag s (compact v cap large p t) := by
  rw [reads,changes] at ok
  exact ok

variable {r : ℕ → ℕ} {g : RectangleSchedule.Geometry} {F : ℕ → YoungDiagram}
    (M : ListOf N p t b q n) (C : Track b g F n r)

theorem records
    (ok : ∀ i (hi : i < n), reads (M i hi) tag (g.sign (.row i))
      ((F (i+1)).cells \ (F i).cells)) : Records M tag large C := by
  intro i hi
  let sub := C.valid i hi
  let bound := C.size (i+1) hi
  exact ⟨compact sub bound large p t,safe _ _ _ _ _,lists sub bound (C.len hi),
    supplies sub bound large _ _ (ok i hi)⟩

end Fourier.Staircase.Profile.LocalRows
