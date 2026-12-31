import Fourier.StaircaseCauchyCompactWrap

/-!
# The walk on compact geometry and clean work

The only retained geometry is a pair of rank-ordered coordinate
prefixes and a little-endian row count. The public word generates
the coherent rank exchanges, drives the walk and erases its program
record on the way out. At the stated precision, the norm estimate
includes all workspace leakage.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Synthesis

def work (a : Plan) := Deck.qubits a + (task a).size
def qubits (a : Plan) := work a + bits a
def room (a : Plan) : Deck.working a ≤ work a :=
  Place.room (Deck.working a) (Deck.size a) (task a).size

def word (a : Plan) (K : Routine) : Circuit (qubits a) :=
  Place.wrap (Deck.working a) (task a) (Deck.word a K)

def port (a : Plan) (x : Bits (bits a)) :
    State (Deck.working a) →ₗᵢ[ℂ] State (qubits a) :=
  Place.free (Deck.working a) (Deck.size a) (task a).size x

theorem port_basis {a : Plan} (x : Bits (bits a)) (z : Bits (Deck.working a)) :
    port a x (ket z) = ket (Fin.append (Source.pad (room a) z) x) :=
  Place.free_basis _ _ _ _

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)
variable [LinearOrder (Option Y)] (t : Terminal Y)

include t in
theorem distance (K : Routine) (z v : State (Deck.working a)) :
    dist (eval (word a K) (port a (input S) z)) (port a (input S) v) =
      dist (eval (Deck.word a K) (Control.embed (Deck.initial S) (Deck.working a) z))
        (Control.embed (Deck.initial S) (Deck.working a) v) := by
  have e := Place.distance (Deck.working a) (task a) (input S) (Deck.word a K) z v
  rw [ready S t] at e
  unfold word port qubits work Deck.qubits
  exact e


end Compact
end Fourier.Staircase.Cauchy
