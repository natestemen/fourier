import Fourier.StaircaseMeetingScript
import Fourier.StaircaseSweepMobileRegion

/-!
# Installing the same compact sweep in every exterior sector

The independent-list crossing routine and signed move reuse one bank.
The edge names, line reservations and positions of both calls depend
only on the public band pair. The diagram at the first vertex is
retained at both boundaries, so it can vary with the outer label.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Exterior.Batch Port RectangleSchedule RectangleSchedule.Geometry
open Exchange.OpenRun Strip

variable {b N p t r q m h n j : ℕ} {s d : Orientation} {g : Geometry}
    {f : Frontier} {cs : List Cell} {R : Shelf (allocation N p t b) b r q}

structure Install (m h : ℕ) (R : Shelf (allocation N p t b) b r q) where
  script : Script h R
  ports : Lists.count N p t b ≤ h
  wires : h + R.width ≤ Site.fullSize b m

namespace Install
variable (I : Install m h R) (large : b ≤ 2*N) (K : Routine) (T : Lists.Format N p t b)

def processor := widened (Lists.processor large K T) I.ports
def alphabet : Alphabet (I.processor large K T) := widen I.ports (Lists.labels large K T)
def middle := place (Source.wires I.wires) (I.script.executed (I.processor large K T).word)

def record (x : g.Cut f cs) := Source.pad I.wires (R.atVertex I.script.fit T 0 x)
def state (x : g.Cut f cs → ℂ) := Source.embed I.wires (R.vector I.script.fit T 0 x)

theorem expand (x : g.Cut f cs → ℂ) : I.state T x = ∑ y, x y • ket (I.record T y) := by
  simp only [state,Shelf.vector,map_sum,map_smul,record,ket,Source.embed_basis]

theorem action {signs : g.Opposite r q} (normal : Lists.Canonical T)
    (V : I.script.Valid T (I.alphabet large K T) signs) (x : g.OpenInput r q → ℂ) :
    dist (eval (I.middle large K T) (I.state T x)) (I.state T (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  rw [middle,state,state,Source.run,(Source.embed I.wires).isometry.dist_eq]
  exact V.rectangle large normal x

theorem price {L : ℕ} (paid : I.script.Priced L) :
    (I.middle large K T).length ≤ r*q*(L + (Lists.processor large K T).word.length +
      2*moveCost N p t b) := by
  rw [middle,place_length]
  apply (I.script.gates _ paid).trans
  rw [processor,same_length]

end Install

abbrev spec (W : Tile n) (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (N p t : ℕ) :=
  shelf W A d fit (allocation N p t b)

variable {W : Tile n} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}
    {room : externalBits N p t b ≤ Site.fullSize b m}

structure Pairing (Y : W.place.Exit s) (I : Install m h (spec W A d fit N p t))
    (T : Lists.Format N p t b) (large : b ≤ 2*N)
    (room : externalBits N p t b ≤ Site.fullSize b m) (ε δ : ℝ) where
  old : Circuit (Site.fullSize b m)
  new : Circuit (Site.fullSize b m)
  oldForward : ∀ x : W.Packed Y A d → ℂ,
    dist (eval old (I.state T x))
      (W.oldState Y d fit large room (Wave.synth (W.incomingProfile Y A d) x)) ≤
      ε * amplitudeNorm x
  newForward : ∀ x : W.Crossed Y A d → ℂ,
    dist (eval new (I.state T x))
      (W.newState Y d (W.roots Y) fit large room
        (Wave.synth (W.outgoingProfile Y A d (W.roots Y)) x)) ≤
      δ * amplitudeNorm x

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
