import Fourier.StaircaseSweepRoots
import Fourier.StaircaseSweepHybrid
import Fourier.StaircaseEncoding

/-!
# The ordinary sides of a physical band-pair operation

Use two fixed-width signed tableau words. A pending matching is the
one-line permutation whose live slots appear in increasing order.
This uses b image fields, even when the ordinary grid has area b².
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open CliffordT RectangleSchedule RectangleSchedule.UnitGrid.Chunks.Binary
open Strip Young

def sideBits (N p t b : ℕ) := (2*b)*((allocation N p t b).d+1)
def externalBits (N p t b : ℕ) :=
  sideBits N p t b + sideBits N p t b + b*sizeBits b

theorem external_eq (N p t b : ℕ) :
    externalBits N p t b = b*(4*(sizeBits N + 3) + sizeBits b) := by
  simp only [externalBits,sideBits,allocation]
  ring

variable {b N p t m n k : ℕ}

private theorem base_inj : Function.Injective (Young.Cut.base (n := n) (k := k)) := by
  intro x y h
  exact (Prod.mk.inj ((Young.Cut.pack n k).injective h)).1

namespace Tile
variable {s : Orientation} (W : Tile n) (Y : W.place.Exit s) (d : Orientation)
    (fit : n ≤ b) (large : b ≤ 2*N) (p t : ℕ) (z : (W.place.active Y).Ends)

def oldBits (b N : ℕ) (x : W.Input Y) : Bits (externalBits N p t b) :=
  let a := W.inputTape Y d p t b N x
  Fin.append (Fin.append (fields a.1) (fields a.2.1))
    (oneLine b (Young.Cut.base a.2.2))

def newBits (b N : ℕ) (y : W.Output Y) : Bits (externalBits N p t b) :=
  let a := W.outputTape Y d p t b N z y
  Fin.append (Fin.append (fields a.1) (fields a.2)) (blank _)

include fit large in
theorem oldBits_inj : Function.Injective (W.oldBits Y d p t b N) := by
  intro x y e
  obtain ⟨g,h⟩ := pieces e
  obtain ⟨l,r⟩ := pieces g
  have cap := ((W.place.active Y).rank_rest (Nat.zero_le W.cols.size)).symm.trans_le
    ((W.top_le Y).trans fit)
  exact W.input_injective Y d fit large p t
    (Prod.ext (fields_inj l) (Prod.ext (fields_inj r) (base_inj (oneLine_injective cap h))))

include fit large in
theorem newBits_inj : Function.Injective (W.newBits Y d p t z b N) := by
  intro x y e
  obtain ⟨l,r⟩ := pieces (pieces e).1
  exact W.output_injective Y d fit large p t z (Prod.ext (fields_inj l) (fields_inj r))

variable (room : externalBits N p t b ≤ Site.fullSize b m)

def fromBits : W.Input Y ↪ Bits (Site.fullSize b m) :=
  Function.Embedding.trans ⟨_,W.oldBits_inj Y d fit large p t⟩ (Staircase.pad room)

def toBits : W.Output Y ↪ Bits (Site.fullSize b m) :=
  Function.Embedding.trans ⟨_,W.newBits_inj Y d fit large p t z⟩ (Staircase.pad room)

end Tile
end Fourier.Staircase.Sweep
