import Fourier.StaircasePortPrice
import Fourier.StaircaseSweepBasis

/-!
# Placing the reversible mask decoder in the walk workspace

The same literal circuit works for both ports and all degrees. Its
input is supported only on the mask interval and its output is exactly
the code expected by the signed transfer, with every other bit clean.
-/

noncomputable section
namespace Fourier.Staircase.Port
open CliffordT Boolean Exterior Exterior.Batch Sweep

variable {m n r q : ℕ}

theorem pad_combo (f : m ≤ n) (g : n ≤ q) (v : Bits m) :
    Source.pad g (Source.pad f v) = Source.pad (f.trans g) v := by
  funext j
  by_cases e : j.val < n
  · simp [Source.pad,e]
  · have low : ¬ j.val < m := by omega
    simp [Source.pad,e,low]

theorem dormant (x : Bits n) (s : ℕ) :
    layout s x (fun _ : Fin r => false) = Source.pad (show n ≤ n+s+r by omega) x := by
  funext j
  simp only [layout,Source.pad]
  split <;> simp

variable (a : FiniteExterior.Plan) {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Basis α k)

theorem raw_pair (fit : Particle.Tagged.data a ≤ n) :
    Marks.raw fit ca hk P =
      Source.pad (show span a ≤ n by
        apply le_trans _ fit
        unfold span Particle.Tagged.data Arithmetic.Transfer.wires
        omega) (pair a ca hk P) := by
  change Source.pad fit (layout _ (pair a ca hk P) (fun _ => false)) = _
  rw [dormant]
  exact pad_combo (n := Particle.Tagged.data a) (by
    unfold span Particle.Tagged.data Arithmetic.Transfer.wires
    omega) fit (pair a ca hk P)

variable (room : total a ≤ q)

def seat (x : Bits (2^a.height)) : Bits q :=
  Source.pad room (layout (scratch a) (fun _ : Fin (span a) => false) x)

def pins : Fin (2^a.height) ↪ Fin q where
  toFun i := Source.wires room (Fin.natAdd (span a + scratch a) i)
  inj' := fun _ _ h => Fin.natAdd_injective _ _ ((Source.wires room).injective h)

theorem at_pin (x : Bits (2^a.height)) (i : Fin (2^a.height)) :
    seat a room x (pins a room i) = x i :=
  (Source.pad_wire room _ _).trans (layout_output _ _ _)

theorem elsewhere (x : Bits (2^a.height)) (j : Fin q) (out : ¬∃ i, pins a room i = j) :
    seat a room x j = false := by
  unfold seat Source.pad
  split
  · rename_i hj
    unfold total at hj
    simp only [layout]
    split
    · rfl
    split
    · rename_i lo
      exact (out ⟨⟨j.val-(span a + scratch a),by omega⟩,Fin.ext (Nat.add_sub_of_le lo)⟩).elim
    · rfl
  · rfl

def encoder : Circuit q := place (Source.wires room) (circuit a)

theorem gate_bound : (encoder a room).length ≤ 10^7*a.K*a.D^3 :=
  (place_length _ _).trans_le (gates a)

theorem encoded (fit : Particle.Tagged.data a ≤ n) (large : n ≤ q) :
    eval (encoder a room) (ket (seat a room (occupied a ca P))) =
      ket (Source.pad large (Marks.raw fit ca hk P)) := by
  rw [encoder,seat,ket,← Source.embed_basis,Source.run,run a ca hk P]
  refine (Source.embed_basis room
    (layout (scratch a) (pair a ca hk P) (fun _ : Fin (2^a.height) => false))).trans ?_
  apply congrArg ket
  rw [raw_pair,pad_combo,dormant]
  exact pad_combo (m := span a) (n := total a)
    ((Nat.le_add_right _ _).trans (Nat.le_add_right _ _)) room _

end Fourier.Staircase.Port
