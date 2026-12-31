import Fourier.StaircaseCauchyControl

/-!
# Public wiring of both launches

The circuit generator uses only wire addresses. Changing the contents
of a retained record changes neither the gate list nor the amount of
scratch. This matters for comparisons on coherent sums of geometries.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck
variable {a : Plan} {q : ℕ} (K : Routine) (enough : width a + scratch (guarded a) ≤ q)

def worker (right : Bool) : Circuit q :=
  (machine a (fun _ => false)).word (Address.wires a) right K enough (table a right)

set_option maxHeartbeats 400000 in
theorem worker_eq (v : Bits (size a)) (right : Bool) :
    worker K enough right =
      (machine a v).word (Address.wires a) right K enough (table a right) := by
  rfl

end Deck

namespace Control
variable {q r : ℕ} {v : Bits r} {P Q : Particle.Packet q} {A : Particle.Packet (q+r)}

structure Linked (v : Bits r) (A : Particle.Packet (q+r)) (P : Particle.Packet q) : Prop where
  right : Runs v A.right P.right
  left : Runs v A.left P.left
  testRight : Runs v A.testRight P.testRight
  testLeft : Runs v A.testLeft P.testLeft

theorem Linked.all (h : Linked v A P) (s : ℕ) : Runs v (A.program s) (P.program s) := by
  have round : Runs v A.round P.round :=
    (h.left.reverse.append (h.testLeft.append h.left)).append
      (h.right.reverse.append (h.testRight.append h.right))
  have p : Runs v (A.prefixWord s) (P.prefixWord s) := by
    induction s with
    | zero => exact h.right
    | succ _ ih => exact ih.append round
  exact p.append h.left.reverse

end Control
end Fourier.Staircase.Cauchy
