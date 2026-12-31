import Fourier.StaircaseProfileWriter

/-!
# Boolean specifications of all strip records

The hypotheses here are ordinary bit-string computations. A single
program at a public line must return its orientation and the two
arrays of signed intervals on the edge when applied to the compact cut tag.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Boolean Sweep Peel Strip RectangleSchedule

abbrev side (N p t b : ℕ) := Record.side (Track.cap b) (allocation N p t b).d
abbrev Slot (N p t b q : ℕ) :=
  Writer q (side N p t b) (Sample.work (allocation N p t b))

variable {N p t b q n : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {fit : n ≤ b} {large : b ≤ 2*N}

def record (B : Slot N p t b q) (done : Bool) : Circuit (space N p t b q (2*b)) :=
  let a := allocation N p t b
  B.write done (2*b*(a.d+1)) (Device.extent a) (plan a).d

def Supplies (B : Slot N p t b q) (tag : Bits q) (σ : Orientation)
    (D : Stock (allocation N p t b) (Track.cap b)) :=
  B.Correct tag (Record.mode σ) (Bank.flatten D.lower) (Bank.flatten D.upper)

theorem record_at (B : Slot N p t b q) (tag : Bits q) (σ : Orientation)
    (D : Stock (allocation N p t b) (Track.cap b)) (ok : Supplies B tag σ D)
    (done : Bool) (w : page N p t b) :
    eval (record B done) (neutral tag w) =
      Tape.frame (if done then D.exhausted else D) tag σ w := by
  cases done <;>
    exact B.emit _ (Bank.flatten w) tag _ _ _ ok
      (v := Device.extent (allocation N p t b)) (d := (plan (allocation N p t b)).d)

abbrev ListOf (N p t b q n : ℕ) := (i : ℕ) → i < n → Slot N p t b q

def make (L : ListOf N p t b q n) : Trays N p t b q (2*b) n where
  openWord i hi := record (L i hi) false
  depleted i hi := record (L i hi) true

variable {r : ℕ → ℕ} {g : Geometry} {F : ℕ → YoungDiagram}

def Records (L : ListOf N p t b q n) (tag : Bits q) (_large : b ≤ 2*N)
    (C : Track b g F n r) :=
  ∀ i (hi : i < n), ∃ D : Stock (allocation N p t b) (Track.cap b),
    D.Safe ∧ D.lines.Lists (Diagram.shifted (C.valid i hi) (C.len hi) b) ∧
      Supplies (L i hi) tag (g.sign (.row i)) D

theorem made {L : ListOf N p t b q n} {tag : Bits q} {C : Track b g F n r}
    (ok : Records L tag large C) : (make L).Writes large tag C := by
  intro i hi
  obtain ⟨D,safe,lists,read⟩ := ok i hi
  exact ⟨D,safe,lists,record_at _ _ _ _ read false,record_at _ _ _ _ read true⟩

def perLine (B : Slot N p t b q) := 2*(30*B.count+(2+side N p t b+side N p t b))

theorem billed {L : ListOf N p t b q n} {k : ℕ}
    (ok : ∀ i (hi : i < n), perLine (L i hi) ≤ r i*k) :
    (make L).Priced r k := by
  intro i hi
  apply le_trans _ (ok i hi)
  conv_rhs => rw [perLine,two_mul]
  exact Nat.add_le_add (Writer.cost _ _ _ _ _) (Writer.cost _ _ _ _ _)

abbrev Menus (W : Tile n) (A : W.Shapes) (d : Orientation) (N p t b q : ℕ) :=
  (c : Bool) → ListOf N p t b q (W.runs A d c)

namespace Menus
variable (M : Menus W A d N p t b q)

def layers : Layers W A d N p t b q := ⟨make (M true), make (M false)⟩

def Price (k : ℕ) :=
  ∀ c i (hi : i < W.runs A d c), perLine (M c i hi) ≤ W.reserved A d c i*k

theorem paid {k : ℕ} (h : M.Price k) : M.layers.Priced k :=
  ⟨billed (h true),billed (h false)⟩

def Incoming (fit : n ≤ b) (large : b ≤ 2*N) (x : W.Packed Y A d) (tag : Bits q) :=
  Records (M true) tag large (W.old_cols Y A d fit x) ∧
  Records (M false) tag large (W.old_rows Y A d fit x)

def Outgoing (fit : n ≤ b) (large : b ≤ 2*N) (x : W.Crossed Y A d) (tag : Bits q) :=
  Records (M true) tag large (W.new_cols Y A d fit x) ∧
  Records (M false) tag large (W.new_rows Y A d fit x)

theorem old {x : W.Packed Y A d} {tag : Bits q} (ok : M.Incoming fit large x tag) :
    M.layers.Old Y fit large tag x := ⟨made ok.1,made ok.2⟩

theorem new {x : W.Crossed Y A d} {tag : Bits q} (ok : M.Outgoing fit large x tag) :
    M.layers.New Y fit large tag x := ⟨made ok.1,made ok.2⟩

end Menus
end Fourier.Staircase.Profile
