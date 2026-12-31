import Fourier.StaircaseStripBoxSwap

/-!
# Signed content to the ordinary one-based cell field

One literal circuit works at every site of a strip. Its inputs are
fixed corner fields of the upper shape, an orientation bit, and one
possibly blank letter. The signed-content register is cleared.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box
open Contents CliffordT Boolean Strip Young
open RectangleSchedule.UnitGrid.Chunks

variable {n r w d : ℕ} (p : Fin r → Refs n w) (c : Fin n)

def readout (le : d ≤ w) : Circuit (n+w+cost w+(d+d)) :=
  circuit p le ++ turn (c.castAdd w) (cost w) d

theorem readout_price (le : d ≤ w) :
    (readout p c le).length ≤ r*(1023*w+120)+17*d := by
  rw [readout,List.length_append,turn_cost]
  exact Nat.add_le_add (gates _ _) le_rfl

variable {x : Bits n} {s : Orientation} {F : Fin r → Row} {T : ℕ} {q : Cell}

theorem readout_ok (le : d ≤ w) (loaded : ∀ i, (p i).Loaded x (F i))
    (flag : x c = Sign.vertical s) (ok : Valid F T (swap s q))
    (size : T < 2^w) (row : q.1 < 2^d) (col : q.2 < 2^d) :
    eval (readout p c le) (EuclideanSpace.basisFun _ ℂ
      (layout (cost w) (Fin.append x (Digit.binary w T)) (fun _ => false))) =
    EuclideanSpace.basisFun _ ℂ (layout (cost w) (Fin.append x (fun _ : Fin w => false))
      (pair d q.1 q.2)) := by
  have left : (swap s q).1 < 2^d := by cases s; exact col; exact row
  have right : (swap s q).2 < 2^d := by cases s; exact row; exact col
  rw [readout,eval_append,clean p le loaded ok size left right]
  apply turn_at _ _ _ _
  exact (Fin.append_left _ _ _).trans flag

variable {b o : ℕ} {A B : YoungDiagram} {p : Fin r → Refs n (w+1)}

def raw (s : Orientation) (w o : ℕ) : Option Cell → Bits (w+1)
  | none => fun _ => false
  | some a => Digit.binary (w+1) (letter s w o a)

def coord : Option Cell → Cell
  | none => (0,0)
  | some a => plus a

theorem cell (le : sizeBits b ≤ w+1)
    (loaded : ∀ i, (p i).Loaded x (line (Diagram.turn s B) w o i))
    (flag : x c = Sign.vertical s) (v : StripSeed.Valid s A B) (room : Diagram.count s B ≤ r)
    (offset : B.card ≤ o) (grid : o+B.card+r < 2^w) (cap : B.card ≤ b)
    (a : Option Cell) (ins : ∀ u ∈ a, u ∈ B.cells \ A.cells) :
    eval (readout p c le) (EuclideanSpace.basisFun _ ℂ
      (layout (cost (w+1)) (Fin.append x (raw s w o a)) (fun _ => false))) =
    EuclideanSpace.basisFun _ ℂ (layout (cost (w+1)) (Fin.append x (fun _ : Fin (w+1) => false))
      (Binary.pair b (coord a))) := by
  have range : b < 2^sizeBits b := by
    rw [sizeBits,pow_add]
    have := Layout.ceilLog_cover (b+1)
    omega
  cases a with
  | none =>
    conv_lhs => rw [raw,← Pack.zero (w+1)]
    have e : swap s (coord none) = (0,0) := by cases s <;> rfl
    exact readout_ok p c le loaded flag (.inr ⟨rfl,e,fun _ => Nat.succ_pos _⟩)
      (by positivity) (Nat.zero_le b |>.trans_lt range) (Nat.zero_le b |>.trans_lt range)
  | some a =>
    have h := ins a rfl
    have bounds := Shape.cell_bounds (⟨B,rfl⟩ : Shape B.card) (Finset.mem_sdiff.mp h).1
    obtain ⟨i,live⟩ := oriented v room offset w h
    have fits' : (line (Diagram.turn s B) w o i).Fits (w+1) :=
      fits (by rw [Diagram.card]; exact grid) i
    exact readout_ok p c le loaded flag (.inl ⟨i,live⟩)
      (((live.hit i).mpr rfl).2.trans_lt fits'.2.1)
      ((Nat.succ_le_of_lt bounds.1).trans cap |>.trans_lt range)
      ((Nat.succ_le_of_lt bounds.2).trans cap |>.trans_lt range)

end Fourier.Staircase.Peel.Box
