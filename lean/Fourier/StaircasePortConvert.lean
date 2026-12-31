import Fourier.StaircasePortRead
import Fourier.PlacedColumn
import Fourier.BatchColumns

/-!
# A reversible change of format

Two Boolean programs compute opposite directions on the legal pairs.
The second oracle is run backwards on the first oracle's output. The
same scratch wires serve both computations, and the old representation
is erased coherently. This construction requires no test of legality.
-/

noncomputable section
namespace Fourier.Staircase.Port.Convert
open CliffordT CliffordT.Boolean Reversible Exterior.Batch

variable {m n k : ℕ}

def exchange (m n k : ℕ) : Fin (m+k+n) → Fin (n+k+m) :=
  Fin.addCases (Fin.addCases (Fin.natAdd (n+k)) (fun i => (Fin.natAdd n i).castAdd m))
    (fun i => (i.castAdd k).castAdd m)

theorem left (m n k : ℕ) : Function.LeftInverse (exchange n m k) (exchange m n k) := by
  intro i
  cases i using Fin.addCases with
  | right i => simp only [exchange,Fin.addCases_left,Fin.addCases_right]
  | left i =>
    cases i using Fin.addCases <;> simp only [exchange,Fin.addCases_left,Fin.addCases_right]

def turn (m n k : ℕ) : Fin (m+k+n) ↪ Fin (n+k+m) :=
  ⟨exchange m n k,(left m n k).injective⟩

theorem rearrange (x : Bits m) (y : Bits n) :
    layout k x y ∘ turn n m k = layout k y x := by
  funext i
  change layout k x y (exchange n m k i) = _
  cases i using Fin.addCases with
  | right i =>
    rw [exchange,Fin.addCases_right]
    exact (layout_input _ _ i).trans (layout_output _ _ i).symm
  | left i =>
    cases i using Fin.addCases with
    | left j =>
      rw [exchange,Fin.addCases_left,Fin.addCases_left]
      exact (layout_output _ _ j).trans (layout_input _ _ j).symm
    | right j =>
      rw [exchange,Fin.addCases_left,Fin.addCases_right]
      trans false
      · apply layout_zero <;> simp
      · symm; apply layout_zero <;> simp

variable (A : Job m n) (B : Job n m) (f : A.size ≤ k) (g : B.size ≤ k)

def oracle := lower (A.program.oracle f A.output)

theorem action (x : Bits m) (y : Bits n) (h : A.program.answer A.output x = y) :
    eval (oracle A f) (ket (layout k x (fun _ => false))) = ket (layout k x y) := by
  rw [oracle,ket,Program.oracle_basis]
  have e : A.program.addAnswer A.output x (fun _ => false) = y := by
    funext i
    simp [Program.addAnswer,h]
  rw [e]

def circuit := place (turn m n k) (oracle A f) ++ reverse (oracle B g)

theorem gates : (circuit A B f g).length ≤ 30*A.size+n + (30*B.size+m) := by
  rw [circuit,List.length_append,place_length,reverse_length]
  exact Nat.add_le_add (Program.oracle_gates_le _ _ _) (Program.oracle_gates_le _ _ _)

theorem clean (x : Bits m) (y : Bits n) (h : A.program.answer A.output x = y)
    (e : B.program.answer B.output y = x) :
    eval (circuit A B f g) (ket (layout k (fun _ => false) x)) =
      ket (layout k y (fun _ => false)) := by
  rw [circuit,eval_append,eval_reverse]
  apply (eval (oracle B g)).symm_apply_eq.mpr
  refine Eq.trans ?_ (action B g y x e).symm
  apply place_basis
  · intro j hj
    exact (hj ⟨exchange n m k j,left n m k j⟩).elim
  · rw [rearrange,rearrange]
    exact action A f x y h

end Fourier.Staircase.Port.Convert
