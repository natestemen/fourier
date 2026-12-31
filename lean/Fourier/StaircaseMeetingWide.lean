import Fourier.StaircaseMeetingFacade

/-!
# Installing the compact meeting in a wider bank

The processor and the cached frontier do not need the whole bank.
This allows the endpoint algorithms to have extra storage while the
number and cost of the operations in the rectangle stay fixed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Wide
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Young
open BandKernel.Transport

variable {n b N p t m j k : ℕ} {s : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}
    (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Adapter.Operations N p t b)
    (W : Tile n) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (space : (W.meeting A d).cells ≤ bitReserve b)
    (wide : capacity N p t b j 0 + (spec W A d fit N p t).width ≤ Site.fullSize b m)

def installed : Install m (capacity N p t b j 0) (spec W A d fit N p t) :=
  let I := Adapter.install pos large ht T normal ops W A d fit space 0
  ⟨I.script,I.ports,wide⟩

def Boundary (W : Tile n) (s : Orientation) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Adapter.Operations N p t b)
    (space : (W.meeting A d).cells ≤ bitReserve b)
    (wide : capacity N p t b j 0 + (spec W A d fit N p t).width ≤ Site.fullSize b m)
    (room : externalBits N p t b ≤ Site.fullSize b m) (k base per : ℕ) : Prop :=
  let w := W.meeting A d
  let I := installed pos large ht T normal ops W A d fit space wide
  Outside.Codec W s d N p t b k ∧
    ∃ (P : ∀ c : W.Segment s, Pairing (W.view c) I T large room
        (beginError N p t b w) (endError N p t b w))
      (U V : Circuit (Site.fullSize b m + Position.cutBits b)),
      (∀ c, Cauchy.Control.Runs (Outside.label W s fit c) U (P c).old) ∧
      (∀ c, Cauchy.Control.Runs (Outside.label W s fit c) V (P c).new) ∧
      2*Outside.changeCost N p t b k + U.length + V.length ≤ base + w.letters*per

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Wide
