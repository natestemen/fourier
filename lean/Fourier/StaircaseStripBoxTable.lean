import Fourier.StaircaseStripBoxLane

/-!
# One corner table for a whole strip and all its prefixes

The metadata consists of four little-endian banks, two bits for the
orientation and zero, and an arbitrary spectator prefix. Both members
of a pair of endpoint shapes use the same upper-shape record.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box.Table
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Strip

abbrev bits (z r w : ℕ) := z+2+r*w+r*w+r*w+r*w
variable {z r w : ℕ}

def column (w : ℕ) (u : Fin r → Row) (f : Row → ℕ) :=
  Bank.flatten (fun i => Digit.binary w (f (u i)))

def contents (w : ℕ) (u : Fin r → Row) (s : Orientation) (x : Bits z) : Bits (bits z r w) :=
  Fin.append
    (Fin.append
      (Fin.append (Fin.append (Fin.append x (Record.mode s)) (column w u Row.low)) (column w u Row.high))
      (column w u Row.number))
    (column w u Row.base)

def mode (z r w : ℕ) (j : Fin 2) : Fin (bits z r w) :=
  ((((Fin.natAdd z j).castAdd (r*w)).castAdd (r*w)).castAdd (r*w)).castAdd (r*w)

def refs (z r w : ℕ) (i : Fin r) : Refs (bits z r w) w where
  zero := mode z r w 0
  low j := (((Fin.natAdd (z+2) (finProdFinEquiv (i,j))).castAdd (r*w)).castAdd (r*w)).castAdd (r*w)
  high j := ((Fin.natAdd (z+2+r*w) (finProdFinEquiv (i,j))).castAdd (r*w)).castAdd (r*w)
  number j := (Fin.natAdd (z+2+r*w+r*w) (finProdFinEquiv (i,j))).castAdd (r*w)
  base j := Fin.natAdd (z+2+r*w+r*w+r*w) (finProdFinEquiv (i,j))

theorem oriented (w : ℕ) (u : Fin r → Row) (s : Orientation) (x : Bits z) :
    contents w u s x (mode z r w 1) = Sign.vertical s := by
  simp only [contents,mode,Fin.append_left,Fin.append_right]
  rfl

theorem loaded (u : Fin r → Row) (s : Orientation) (x : Bits z) (ok : ∀ i, (u i).Fits w)
    (i : Fin r) : (refs z r w i).Loaded (contents w u s x) (u i) := by
  obtain ⟨l,h,t,b⟩ := ok i
  constructor
  · simp only [contents,refs,mode,Fin.append_left,Fin.append_right]
    rfl
  all_goals
    refine Eq.trans (congrArg value ?_) (Digit.binary_value _ _ (by assumption))
    funext j
    simp only [Function.comp_apply,contents,refs,column,Fin.append_left,Fin.append_right,Bank.flatten_at]

variable (B : YoungDiagram) (s : Orientation) (d o r : ℕ) (x : Bits z)

def data (B : YoungDiagram) (s : Orientation) (d o r : ℕ) (x : Bits z) :=
  contents (d+1) (line (Diagram.turn s B) d o (r := r)) s x

theorem ready (room : o+B.card+r < 2^d) (i : Fin r) :
    (refs z r (d+1) i).Loaded (data B s d o r x) (line (Diagram.turn s B) d o i) :=
  loaded _ _ _ (fun j => fits (by rw [Diagram.card]; exact room) j) i

end Fourier.Staircase.Peel.Box.Table
