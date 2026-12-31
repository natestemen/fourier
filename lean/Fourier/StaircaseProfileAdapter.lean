import Fourier.StaircaseProfileShuffle
import Fourier.StaircaseProfileRate

/-!
# Endpoint compilation from Boolean programs

There are three pairs of reversible formatters and one table of
straight-line programs per endpoint. The conditions on the programs
refer only to bit strings. No operator, amplitude, error, circuit,
or individual matrix coefficient is a premise.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip Format
open RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks.Binary

variable {N p t b m n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)
    (fit : n ≤ b) (large : b ≤ 2*N)
    (room : externalBits N p t b ≤ Site.fullSize b m)

def prior (N p t b : ℕ) (x : W.Packed Y A d) (a : Choice W Y A d x)
    (P : Fill (W.place.active Y).left) (S : Fill (W.place.active Y).right) :
    Bits (externalBits N p t b) :=
  let left := Word.data (sign d false) (2*b) (allocation N p t b).d b P
  let right := Word.data (sign d true) (2*b) (allocation N p t b).d b S
  Fin.append (Fin.append (fields left) (fields right)) (mask W Y A d x b a)

def later (N p t b : ℕ) (v : W.Crossed Y A d) (P S : Fill (bothPeak W Y A d v)) :
    Bits (externalBits N p t b) :=
  let left := Word.data (sign d false) (2*b) (allocation N p t b).d b P
  let right := Word.data (sign d true) (2*b) (allocation N p t b).d b S
  Fin.append (Fin.append (fields left) (fields right)) (blank _)

structure Adapter (_room : externalBits N p t b ≤ Site.fullSize b m) where
  signed : radixWidth N p t b ≤ Site.fullSize b m
  first : Fits N p t b (tagWidth b) m
  last : Fits N p t b (storeSize b) m
  permutation : Bridge (raw N b) (raw N b) (Site.fullSize b m)
  enter : Bridge (tapeWidth N p t b (tagWidth b)) (externalBits N p t b) (Site.fullSize b m)
  exit : Bridge (tapeWidth N p t b (storeSize b)) (externalBits N p t b) (Site.fullSize b m)
  left : Menus W A d N p t b (tagWidth b)
  right : Menus W A d N p t b (storeSize b)
  relabel : Factor.Correct W Y A d fit large permutation
  oldRead : ∀ x a, left.Incoming fit large (Y := Y) x (marked W Y A d x b a)
  newRead : ∀ v, right.Outgoing fit large (Y := Y) v (newTag W Y A d b v)
  oldMap : ∀ x a P S, Entry.Readable W Y A d x a P S →
    enter.Links (Tape.header (a := allocation N p t b) (marked W Y A d x b a)
      (oldInk W Y A d fit N p t x P S)) (prior W Y A d N p t b x a P S)
  newMap : ∀ v P S, Exit.Readable W Y A d z v P S →
    exit.Links (Tape.header (a := allocation N p t b) (newTag W Y A d b v)
      (newInk W Y A d fit N p t v P S)) (later W Y A d N p t b v P S)

namespace Adapter
variable {W Y A d z fit large room} (D : Adapter W Y A d z fit large room)

def old : Old W Y A d fit large room where
  enough := D.first
  routing := Factor.route W Y A d fit large D.signed D.first D.permutation D.relabel
  layout := D.left.layers
  exit := Format.print D.first room D.enter
  stocks x a := D.left.old (D.oldRead x a)
  endAt x a P S h := print_at D.first room D.enter
    (marked W Y A d x b a) (oldInk W Y A d fit N p t x P S)
    (prior W Y A d N p t b x a P S) (D.oldMap x a P S h)

def new : New W Y A d z fit large room where
  enough := D.last
  layout := D.right.layers
  enter := Wire.openTray D.last
  exit := Format.print D.last room D.exit
  beginAt v := Wire.openTray_at D.last (newTag W Y A d b v)
  stocks v := D.right.new (D.newRead v)
  endAt v P S h := print_at D.last room D.exit
    (newTag W Y A d b v) (newInk W Y A d fit N p t v P S)
    (later W Y A d N p t b v P S) (D.newMap v P S h)

def cost := D.permutation.cost + D.enter.cost + D.exit.cost

def overhead (N b : ℕ) := 6*storeSize b + Factor.front (sizeBits N) (2*b) + 3*tagWidth b

theorem charge :
    adapters D.old D.new ≤ D.cost + overhead N b +
      (W.meeting A d).letters*(303*(sizeBits N+2)) := by
  let F := Factor.route W Y A d fit large D.signed D.first D.permutation D.relabel
  have h : F.overhead ≤ _ :=
    Factor.overhead W Y A d fit large D.signed D.first D.permutation D.relabel
  refine (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add h (print_price D.first room D.enter))
    (Wire.openTray_price D.last)) (print_price D.last room D.exit)).trans_eq ?_
  rw [cost,overhead]
  ring

variable (K : Routine) {ports : Particle.Tagged.data (allocation N p t b) ≤ m}
    (C : Machine (W.mixed Y A d) large ports)

def assembly := assemble K D.old D.new C

theorem price {k l L j : ℕ} (ht : t ≤ (N+1)^j)
    (oldPaid : D.left.Price (k*unit N p b)) (newPaid : D.right.Price (l*unit N p b))
    (machinePaid : C.Bounded L) :
    (D.assembly K C).gates.length ≤ D.cost + overhead N b + (W.meeting A d).cells*L +
      (W.meeting A d).letters*(303*(sizeBits N+2) + (k+l+2*unitRate K j)*unit N p b) := by
  apply (Profile.price K D.old D.new C ht (D.left.paid oldPaid) (D.right.paid newPaid)
    machinePaid).trans
  exact (Nat.add_le_add_right (Nat.add_le_add_right D.charge _) _).trans_eq (by ring)

end Adapter
end Fourier.Staircase.Profile
