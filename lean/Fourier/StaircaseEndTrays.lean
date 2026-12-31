import Fourier.StaircaseEndRecord

/-!
# Streaming readers for physical strip tapes

Each line has a fixed orientation and a list of public wire locations.
No upper bound on the line length besides the reservation is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip CliffordT Young Peel Young.StripSeed Finset

variable {N p t b q k u n : ℕ} {s : Orientation} {A B : YoungDiagram}

structure Edge (b q : ℕ) where
  length : ℕ
  sign : Orientation
  loc : Pairs b q length

namespace Edge

variable (e : Edge b q) (tag : Bits q)

def Reads (s : Orientation) (F : Finset Cell) :=
  e.sign = s ∧ F.card ≤ e.length ∧
    ∀ i, LocalRows.coordinates b (tag ∘ e.loc i) = Store.position F i.val

theorem writes (P : Words N p t b q u)
    (v : Valid s A B) (fit : B.card ≤ b) (large : b ≤ 2*N)
    (len : e.length ≤ b) (read : e.Reads tag s (B.cells \ A.cells))
    (done : Bool) (w : page N p t b) :
    let D := LocalRows.compact v fit large p t
    eval (P.record e.sign e.loc done) (neutral tag w) =
      Tape.frame (if done then D.exhausted else D) tag s w := by
  rw [read.1]
  exact P.record_at e.loc tag w v fit read.2.1 len (stream_eq _ _ _ read.2.2) large done

end Edge

abbrev ListOf (b q n : ℕ) := (i : ℕ) → i < n → Edge b q

variable (P : Words N p t b q u) (L : ListOf b q n)

def trays : Trays N p t b q (2*b) n where
  openWord i h := P.record (L i h).sign (L i h).loc false
  depleted i h := P.record (L i h).sign (L i h).loc true

variable {g : Geometry} {F : ℕ → YoungDiagram} {r : ℕ → ℕ}

theorem price (pos : ∀ i < n, 0 < r i) (len : ∀ i h, (L i h).length ≤ r i) :
    (trays P L).Priced r (16*u*unit N p b) := by
  intro i h
  have paid := fun done => P.record_cost (L i h).sign (L i h).loc done _ (pos i h) (len i h)
  exact (Nat.add_le_add (paid false) (paid true)).trans_eq (by ring)

theorem records (tag : Bits q) (C : Track b g F n r) (large : b ≤ 2*N)
    (len : ∀ i h, (L i h).length ≤ r i)
    (ok : ∀ i h, (L i h).Reads tag (g.sign (.row i)) ((F (i+1)).cells \ (F i).cells)) :
    (trays P L).Writes large tag C := by
  intro i h
  have v := C.valid i h
  have fit := C.size (i+1) h
  have limit := (len i h).trans (C.publicWidth i h)
  exact ⟨LocalRows.compact v fit large p t,LocalRows.safe _ _ _ _ _,
    LocalRows.lists v fit (C.len h),
    (L i h).writes tag P v fit large limit (ok i h) false,
    (L i h).writes tag P v fit large limit (ok i h) true⟩

variable (W : Tile n) (D : W.Shapes) (d : Orientation)

abbrev Rows (b q : ℕ) := (c : Bool) → ListOf b q (W.runs D d c)

variable {W D d} (R : Rows W D d b q)

def layers : Layers W D d N p t b q := ⟨trays P (R true),trays P (R false)⟩

def Fits := ∀ c i h, (R c i h).length ≤ W.reserved D d c i

theorem costs (len : Fits R) : (layers P R).Priced (16*u*unit N p b) := by
  have pos (c : Bool) (i : ℕ) (h : i < W.runs D d c) : 0 < W.reserved D d c i :=
    (line_positive _ _ i).mp h
  exact ⟨price P _ (pos true) (len true),price P _ (pos false) (len false)⟩

end Fourier.Staircase.Profile.EdgeScan
