import Fourier.StaircaseActiveTie

/-!
# Exposing the matching table between the two open words

At the end of the ordinary exchange all records use the destination
layout. Only the pending wires still follow the original bank order.
For a contributing matrix element those wires can equally be read
from the source. This is independent of the row-wave expansion.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT RectangleSchedule RectangleSchedule.Geometry Inbound

variable {ι : Type} {m c q d : ℕ}

def incoming (T : ι → Tie m c q) := fun i => (T i).source
def outgoing (T : ι → Tie m c q) := fun i => (T i).target

variable (N p r u : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q)
    (i : ι) (y : (T i).Finish) (x : (T i).Start)

def destination :=
  first N p r u z (panels (outgoing T)) i ((T i).target.fromStart y)

def source :=
  first N p r u z (panels (incoming T)) i ((T i).source.fromStart x)

def awaitSign :=
  fill (wires N p r m u d c q) (destination N p r u z T i y)
    (Pending.pack
      (Pending.bank c q ((T i).count-(T i).plan.b) (T i).plan.b y.bits)
      (Pending.bank c q 0 ((T i).count-(T i).plan.b) y.bits))

theorem extractIn :
    source N p r u z T i x ∘ wires N p r m u d c q =
      Pending.input c q (T i).plan x.bits := by
  rw [source,retained]
  simp only [panels,incoming,View.panel,Pending.input,(T i).split,(T i).rest]
  exact congrArg₂ Pending.pack ((T i).source.bank _ _ _) ((T i).source.bank _ _ _)

theorem extractOut :
    destination N p r u z T i y ∘ wires N p r m u d c q =
      Pending.output c q (T i).plan y.bits := by
  rw [destination,retained]
  simp only [panels,outgoing,View.panel,Pending.output,(T i).start,(T i).stop,
    (T i).split,(T i).rest]
  exact congrArg₂ Pending.pack ((T i).target.bank _ _ _) ((T i).target.bank _ _ _)

variable (live : (T i).live x y)
include live

theorem transmit : Pending.moved c q (T i).plan x.bits =
    Pending.output c q (T i).plan y.bits :=
  (Pending.wire_order _ _ _ (T i).first (T i).last (T i).low (T i).high).mpr live.2

theorem placedAt :
    fill (wires N p r m u d c q) (destination N p r u z T i y)
        (Pending.input c q (T i).plan x.bits) = awaitSign N p r u z T i y := by
  have e := (Pending.pack_inj _ _ _ _).mp (transmit T i y x live)
  rw [Pending.input,e.1,e.2]
  rfl

theorem finishedAt :
    fill (wires N p r m u d c q) (destination N p r u z T i y)
        (Pending.moved c q (T i).plan x.bits) = destination N p r u z T i y := by
  rw [transmit T i y x live,← extractOut N p r u z T i y,fill_self]

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
