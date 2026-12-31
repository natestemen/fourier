import Fourier.StaircasePortPulse

/-!
# From masks to the compact processor

The parity pulse runs on the original mask, before the sort.
The geometry and both weight arrays are spectators of the converter.
Their bit positions and those of the appended clean area are fixed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Cauchy DiagramWindow Exterior Exterior.Batch

variable (a : FiniteExterior.Plan)

def wrap (A : Circuit (Compact.qubits a)) : Circuit (wires a) :=
  place (Source.wires (fit a)) (place (Control.front _ (aux a)) A)

theorem wrap_length (A : Circuit (Compact.qubits a)) : (wrap a A).length = A.length := by
  rw [wrap,place_length,place_length]

def keep (p : Bits (aux a)) : State (Compact.qubits a) →ₗᵢ[ℂ] State (wires a) :=
  (Source.embed (fit a)).comp (Control.embed p _)

theorem wrap_run (p : Bits (aux a)) (A : Circuit (Compact.qubits a)) (x : State (Compact.qubits a)) :
    eval (wrap a A) (keep a p x) = keep a p (eval A x) := by
  change eval (wrap a A) (Source.embed (fit a) (Control.embed p _ x)) =
    Source.embed (fit a) (Control.embed p _ (eval A x))
  rw [wrap,Source.run]
  exact congrArg (Source.embed (fit a)) (Control.place_run p A x)

theorem keep_basis (p : Bits (aux a)) (x : Bits (Compact.qubits a)) :
    keep a p (ket x) = ket (Source.pad (fit a) (Fin.append x p)) := by
  change Source.embed (fit a) (Control.embed p _ _) = _
  rw [Control.basis]
  exact Source.embed_basis (fit a) (Fin.append x p)

theorem side {m n : ℕ} (A : Circuit m) (r : Bits n) (x y : Bits m)
    (h : eval A (ket x) = ket y) :
    eval (place (Control.front m n) A) (ket (Fin.append x r)) = ket (Fin.append y r) := by
  have e := Control.place_run r A (ket x)
  rw [Control.basis,h,Control.basis] at e
  exact e

def convert : Circuit (Compact.work a + Compact.bits a) :=
  place (Control.front (Compact.work a) (Compact.bits a)) (encoder a (room a))

def transfer (out : Bool) : Circuit (wires a) := pulse a out ++ wrap a (convert a)

theorem cost_transfer (out : Bool) : (transfer a out).length ≤ 10^8*a.K*a.D^3 := by
  have ec : (convert a).length ≤ 10^7*a.K*a.D^3 :=
    (place_length _ _).trans_le (gate_bound a (room a))
  rw [transfer,List.length_append,wrap_length]
  apply (Nat.add_le_add (pulse_cost a out) ec).trans
  have le : a.K ≤ a.K*a.D^3 := Nat.le_mul_of_pos_right _ (Nat.pow_pos a.size_pos)
  linarith only [le,Nat.zero_le a.K]

variable {a} {I : Type} [LinearOrder I] [Fintype I] {k : ℕ}
    (cap : Fintype.card I ≤ a.K) (hk : k ≤ a.K) (P : Basis I k)

theorem converted (r : Bits (Compact.bits a)) :
    eval (convert a) (ket (Fin.append (seat a (room a) (occupied a cap P)) r)) =
      ket (Fin.append (Source.pad (Compact.room a)
        (Sweep.Marks.raw (Deck.capacity a) cap hk P)) r) := by
  unfold convert
  exact side _ r _ _ (encoded a cap hk P (room a) (Deck.capacity a) (Compact.room a))

theorem unsigned (r : Bits (Compact.bits a)) (p : Bits (aux a)) :
    eval (wrap a (convert a))
      (ket (Source.pad (fit a) (Fin.append
        (Fin.append (seat a (room a) (occupied a cap P)) r) p))) =
    keep a p (ket (Fin.append (Source.pad (Compact.room a)
      (Sweep.Marks.raw (Deck.capacity a) cap hk P)) r)) := by
  refine Eq.trans (congrArg (eval _) (keep_basis a p (Fin.append _ r)).symm) ?_
  rw [wrap_run]
  exact congrArg (keep a p) (converted cap hk P r)

end Fourier.Staircase.Port.Phase
