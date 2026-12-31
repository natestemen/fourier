import Fourier.StaircaseProfileOld
import Fourier.StaircaseProfileMachine
import Fourier.StaircaseProfileReserve

/-!
# Assembling a complete tile from its deterministic layout circuits

This is the only use of the incoming and outgoing profile embeddings.
The caller supplies the deterministic basis actions and a crossing
machine. Both approximation estimates and the adjoint used in the
physical tile follow from the explicit pulse constructions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip

variable {N p t b m n : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}
    {ports : Particle.Tagged.data (allocation N p t b) ≤ m}
    {room : externalBits N p t b ≤ Site.fullSize b m}
    (K : Routine) (D : Old W Y A d fit large room) (E : New W Y A d z fit large room)
    (C : Machine (W.mixed Y A d) large ports)

def assemble :
    W.Assembly Y A d z fit large ports room
      (3*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r)
      (((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r) where
  machine := C
  old := (D.pulse K).gates
  new := (E.pulse K).gates
  oldForward := D.forward K C.room
  newForward := E.forward K

theorem close {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval (assemble K D E C).gates (W.oldState Y d fit large room (W.incoming Y v)))
      (W.newState Y d z fit large room (W.process Y A d z v)) ≤
        ((4*((W.meeting A d).letters:ℝ) + (W.meeting A d).cells) * tol (allocation N p t b).r) *
          amplitudeNorm (W.incoming Y v) := by
  exact ((assemble K D E C).close ok).trans_eq (by ring)

def adapters := D.overhead + E.enter.length + E.exit.length

def charge (N p t b : ℕ) :=
  Factor.unitCost K (sizeBits N) (allocation N p t b).r + Step.cost (allocation N p t b) K

theorem gates {k l L : ℕ}
    (oldPaid : D.layout.Priced k) (newPaid : E.layout.Priced l) (machinePaid : C.Bounded L) :
    (assemble K D E C).gates.length ≤ adapters D E + (W.meeting A d).cells * L +
      (W.meeting A d).letters * (k + l + 2 * charge K N p t b) := by
  apply ((assemble K D E C).cost machinePaid).trans
  refine (Nat.add_le_add (Nat.add_le_add_right (D.cost K oldPaid) _)
    (E.cost K newPaid)).trans_eq ?_
  rw [adapters,charge]
  ring

end Fourier.Staircase.Profile
