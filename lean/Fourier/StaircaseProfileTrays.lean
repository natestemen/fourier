import Fourier.StaircaseProfileScatter
import Fourier.StaircaseProfilePad

/-!
# The two exact record loads around each strip word

Each loader is a classical change of basis labels. Its only inputs are
the frozen control bits. Every letter of the two output tapes passes
through unchanged. The second loader writes the exhausted version of
the stock so that its inverse clears the record after the emissions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip RectangleSchedule RectangleSchedule.Geometry

abbrev space (N p t b q h : ℕ) := Tape.wires (allocation N p t b) q (Track.cap b) h

variable {N p t b q h n : ℕ} {r : ℕ → ℕ} {F : ℕ → YoungDiagram} {g : Geometry}

def neutral (tag : Bits q) (w : Tape.words h (allocation N p t b).d) : State (space N p t b q h) :=
  let a := allocation N p t b
  let pref := Fin.append (Tape.header tag w) (blank 2)
  let recBits := Fin.append (Fin.append pref (blank (Record.side (Track.cap b) a.d)))
    (blank (Record.side (Track.cap b) a.d))
  Device.frame (a := a) recBits (blank _) (blank _)

structure Trays (N p t b q h n : ℕ) where
  openWord : ∀ i : ℕ, i < n → Circuit (space N p t b q h)
  depleted : ∀ i : ℕ, i < n → Circuit (space N p t b q h)

namespace Trays
variable (T : Trays N p t b q h n) (K : Routine) (L : Slots n h r)

def tagCost (i : ℕ) (hi : i < n) := (T.openWord i hi).length + (T.depleted i hi).length

def core (K : Routine) (L : Slots n h r) (i : ℕ) (hi : i < n) :
    Pulse (space N p t b q h) where
  gates := Tape.circuit _ _ _ K (Nat.le_succ _) (L.part i hi)
  exactOp := Tape.ideal _ _ _ (Nat.le_succ _) (L.part i hi)
  err := r i * tol (allocation N p t b).r
  nonneg := mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  close := Tape.accuracy _ _ _ _ _ _

def line (i : ℕ) (hi : i < n) :=
  ((Pulse.literal (T.openWord i hi)).thenDo
    (core (N := N) (p := p) (t := t) (b := b) (q := q) K L i hi)).thenDo
    (Pulse.literal (T.depleted i hi)).undo

theorem line_cost (i : ℕ) (hi : i < n) :
    (T.line K L i hi).gates.length ≤ T.tagCost i hi + r i * Step.cost (allocation N p t b) K := by
  simp only [line,Pulse.length_then,Pulse.length_undo,Pulse.gates_literal,tagCost]
  rw [Nat.add_right_comm]
  exact Nat.add_le_add_left (Tape.gates _ _ _ _ _ _) _

theorem line_error (i : ℕ) (hi : i < n) :
    (T.line K L i hi).err = r i * tol (allocation N p t b).r := by simp [line,core]

/-- Empty intervals are free padding. A stock need only represent this
edge's own signed contents, without recovering any other plateau. -/
def Writes (_large : b ≤ 2*N) (tag : Bits q) (C : Track b g F n r) :=
  ∀ i (hi : i < n), ∃ D : Stock (allocation N p t b) (Track.cap b),
    D.Safe ∧ D.lines.Lists (Diagram.shifted (C.valid i hi) (C.len hi) b) ∧
    (∀ w, eval (T.openWord i hi) (neutral tag w) =
      Tape.frame D tag (g.sign (.row i)) w) ∧
    (∀ w, eval (T.depleted i hi) (neutral tag w) =
      Tape.frame D.exhausted tag (g.sign (.row i)) w)

end Trays
end Fourier.Staircase.Profile
