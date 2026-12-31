import Fourier.StaircaseEndWindow

/-!
# Arithmetic instructions used by the two streaming passes

The cursor lives in the sampler's output word. No allocation depends on
the number of coordinates scanned. The interface below isolates ordinary
controlled word arithmetic. Each instruction touches at most three
addressed words of the tag, the cursor, and one destination. Its action
is specified for arbitrary prior contents of the unused words.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip CliffordT CliffordT.Boolean Peel

variable {N p t b q : ℕ}

abbrev Board (N b : ℕ) := Bool → Fin (Track.cap b) → Bits (2+sizeBits N+1)
abbrev width (N p t b q : ℕ) := Profile.space N p t b q (2*b)
abbrev Word (N p t b q : ℕ) := Circuit (width N p t b q)

def emptyBoard (N b : ℕ) : Board N b := fun _ _ => blank _

def set (B : Board N b) (bank : Bool) (j : Fin (Track.cap b)) (z : Bits (2+sizeBits N+1)) :=
  Function.update B bank (Function.update (B bank) j z)

def frame (tag : Bits q) (w : page N p t b) (s : Bits 2) (B : Board N b) (c : ℕ) :
    State (width N p t b q) :=
  let a := allocation N p t b
  let h := Fin.append (Tape.header tag w) s
  let r := Fin.append (Fin.append h (Bank.flatten (B false))) (Bank.flatten (B true))
  Device.frame (a := a) r (Digit.binary (plan a).d c) (blank _)

theorem blank_frame (tag : Bits q) (w : page N p t b) :
    frame tag w (blank _) (emptyBoard N b) 0 = neutral tag w := by
  rw [frame,Pack.zero]; rfl

def sideBank (C : Stock (allocation N p t b) (Track.cap b)) : Board N b :=
  fun high => if high then C.upper else C.lower

theorem full_frame (tag : Bits q) (w : page N p t b) (s : Orientation)
    (C : Stock (allocation N p t b) (Track.cap b)) :
    frame tag w (Record.mode s) (sideBank C) 0 = Tape.frame C tag s w := by
  rw [frame,Pack.zero]; rfl

def scalar (N p u : ℕ) := u*(sizeBits N+p)^2
def encode (N z : ℕ) := Stock.raise (2+sizeBits N) z

/-- The elementary instructions needed from a reversible arithmetic
library. The conditional writes are specified only on a blank target
when enabled. They can be implemented by XOR. In particular the
instruction input contains no truncated array, partition, sorting
permutation or computed rank. -/
structure Words (N p t b q u : ℕ) where
  advance : Window b q → Word N p t b q
  deposit : Window b q → Bool → Bool → Fin (Track.cap b) → Word N p t b q
  pad : Bool → Fin (Track.cap b) → Word N p t b q
  paint : Bits 2 → Word N p t b q
  advance_ok : ∀ (D : Window b q) (tag : Bits q) (w : page N p t b) s (B : Board N b) c, c ≤ b →
    eval (advance D) (frame tag w s B c) =
      frame tag w s B (c + if D.enabled tag then 1 else 0)
  deposit_ok : ∀ (D : Window b q) high bank (j : Fin (Track.cap b)) (tag : Bits q)
      (w : page N p t b) s (B : Board N b) c, c ≤ b →
    (D.enabled tag ∧ c = j.val → B bank j = blank _) →
    eval (deposit D high bank j) (frame tag w s B c) =
      frame tag w s (if D.enabled tag ∧ c = j.val
        then set B bank j (encode N (value b high (D.read tag))) else B) c
  pad_ok : ∀ bank (j : Fin (Track.cap b)) (tag : Bits q)
      (w : page N p t b) s (B : Board N b) c, c ≤ b →
    (c ≤ j.val → B bank j = blank _) →
    eval (pad bank j) (frame tag w s B c) =
      frame tag w s (if c ≤ j.val then set B bank j (encode N (spare b j.val)) else B) c
  paint_ok : ∀ s (tag : Bits q) (w : page N p t b) B,
    eval (paint s) (frame tag w (blank _) B 0) = frame tag w s B 0
  advance_cost : ∀ D, (advance D).length ≤ scalar N p u
  deposit_cost : ∀ D high bank j, (deposit D high bank j).length ≤ scalar N p u
  pad_cost : ∀ bank j, (pad bank j).length ≤ scalar N p u
  paint_cost : ∀ s, (paint s).length ≤ scalar N p u

end Fourier.Staircase.Profile.EdgeScan
