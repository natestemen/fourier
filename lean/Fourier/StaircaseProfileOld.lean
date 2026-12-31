import Fourier.StaircaseProfileCascade
import Fourier.StaircaseProfileEntry

/-!
# Physical preparation of incoming profiles

A single signed permutation resource is used forward and backward.
Each marked state drives the two strip preparations. The exit map
is requested only on basis strings whose shape path and cell bits
are recovered by the classical prefix and matching reads.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

variable {N p t b m n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (large : b ≤ 2*N)
    (room : externalBits N p t b ≤ Site.fullSize b m)

structure Old (room : externalBits N p t b ≤ Site.fullSize b m) where
  enough : Fits N p t b (tagWidth b) m
  routing : Factor.Route W Y A d fit large enough
  layout : Layers W A d N p t b (tagWidth b)
  exit : Circuit (Site.fullSize b m)
  stocks : ∀ x a, layout.Old Y fit large (marked W Y A d x b a) x
  endAt : ∀ x a P S, Entry.Readable W Y A d x a P S →
    eval exit (stage enough (marked W Y A d x b a) (oldInk W Y A d fit N p t x P S)) =
      Entry.page W Y A d x a P S room

namespace Old
variable {W Y A d fit large room} (D : Old W Y A d fit large room) (K : Routine)

def pulse :=
  ((D.routing.pulse K).thenDo ((D.layout.both fit K).room D.enough)).thenDo
    (Pulse.literal D.exit)

theorem err : (D.pulse K).err =
    3*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp only [pulse,Pulse.err_then,Pulse.err_literal,Pulse.err_room,Factor.Route.err,Layers.error]
  ring

def overhead := D.routing.overhead + D.exit.length

theorem cost {k : ℕ} (paid : D.layout.Priced k) :
    (D.pulse K).gates.length ≤ D.overhead + (W.meeting A d).letters *
      (2*Factor.unitCost K (sizeBits N) (allocation N p t b).r +
        (k + Step.cost (allocation N p t b) K)) := by
  simp only [pulse,Pulse.length_then,Pulse.length_room,Pulse.gates_literal]
  refine (Nat.add_le_add_right (Nat.add_le_add (D.routing.cost K) (D.layout.cost fit K paid)) _).trans_eq ?_
  rw [overhead]
  ring

theorem basis (x : W.Packed Y A d) :
    (D.pulse K).exactOp (supplied b m x) =
      ∑ i, W.incomingProfile Y A d x i • ket (W.fromBits Y d fit large p t room i) := by
  refine Eq.trans ?_ (Entry.sum W Y A d x fit large room).symm
  exact cascade (α := Choice W Y A d x)
    (β := Fill (W.place.active Y).left) (γ := Fill (W.place.active Y).right)
    (D.routing.pulse K) (D.layout.both fit K) D.enough D.exit (supplied b m x)
    (fun a => neutral (marked W Y A d x b a) (empty N p t b))
    (fun a P S => neutral (marked W Y A d x b a) (oldInk W Y A d fit N p t x P S))
    (fun a P S => Entry.page W Y A d x a P S room)
    (Factor.mass W Y A d x)
    (fun P S => rowState x (Packet.reference _) P * columnState x (Packet.reference _) S)
    (fun a P S => Inbound.prepared (W.mixed Y A d) x (P,S,a))
    (D.routing.actAt K x)
    (fun a => D.layout.old_prepare K (D.stocks x a))
    (fun a P S => (Inbound.prepared_eq (W.mixed Y A d) x (P,S,a)).symm)
    (fun a P S nz => D.endAt x a P S (Entry.readable W Y A d x a P S nz))

theorem forward (small : (W.meeting A d).cells ≤ bitReserve b) (v : W.Packed Y A d → ℂ) :
    dist (eval (D.pulse K).gates (recorded b m v))
      (W.oldState Y d fit large room (Wave.synth (W.incomingProfile Y A d) v)) ≤
      (3*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r) * amplitudeNorm v := by
  rw [← D.err K]
  exact approximate _ _ _ _ (Store.injective (ready_initial _ _)
    ((W.packed_le Y A d).trans fit) (W.bundle_balance Y A d)
    ((cell_count _ _).trans_le small)) (D.basis K)

end Old
end Fourier.Staircase.Profile
