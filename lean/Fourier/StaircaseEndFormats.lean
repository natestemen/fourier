import Fourier.StaircaseEndPulse

/-!
# Installing the streaming passes on the processor bank

The remaining deterministic conversions are the permutation splice
and the two changes between signed contents and ordinary labels.
The strip readers themselves need no Boolean program of size
proportional to the whole length of the line.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open CliffordT CliffordT.Synthesis Sweep Peel Strip Format

variable {N p t b m n j k u v : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)
    (fit : n ≤ b) (large : b ≤ 2*N)

structure Formats (p t k : ℕ) where
  perm : Change (raw N b) (raw N b) k
  enter : Change (tapeWidth N p t b (tagWidth b)) (externalBits N p t b) k
  exit : Change (tapeWidth N p t b (storeSize b)) (externalBits N p t b) k
  relabel : ∀ x a v, perm.Links
    (Factor.originalCode W Y A d fit large x ((Factor.splice W Y A d x).run.symm (a,v)))
    (Factor.shortCode W Y A d fit large x a v)
  oldMap : ∀ x a P S, Entry.Readable W Y A d x a P S →
    enter.Links (Tape.header (a := allocation N p t b) (marked W Y A d x b a)
      (oldInk W Y A d fit N p t x P S)) (prior W Y A d N p t b x a P S)
  newMap : ∀ x P S, Exit.Readable W Y A d z x P S →
    exit.Links (Tape.header (a := allocation N p t b) (newTag W Y A d b x)
      (newInk W Y A d fit N p t x P S)) (later W Y A d N p t b x P S)

namespace Formats
variable {W Y A d z fit large}

def ofPrograms (C : Programs W Y A d z fit large p t k) : Formats W Y A d z fit large p t k :=
  ⟨C.perm,C.enter,C.exit,C.relabel,C.oldMap,C.newMap⟩

def first (large : b ≤ 2*N) (p : ℕ) (ht : t ≤ (N+1)^j) (k m : ℕ) :
    Profile.Fits N p t b (tagWidth b) (Profile.width N p b j k m) :=
  Nat.le_trans (old_space large ht) (inside N p b j k m)

def last (large : b ≤ 2*N) (p : ℕ) (ht : t ≤ (N+1)^j) (k m : ℕ) :
    Profile.Fits N p t b (storeSize b) (Profile.width N p b j k m) :=
  Nat.le_trans (new_space large ht) (inside N p b j k m)

variable (C : Formats W Y A d z fit large p t k)
    (m : ℕ) (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)

def route := Factor.route W Y A d fit large
  ((signed_space ht).trans (inside N p b j k m))
  (first large p ht k m)
  (C.perm.mount (raw_size N b) (raw_size N b) p j m) C.relabel

def printOld := Format.print (first large p ht k m) (outside N p t b j k m)
  (C.enter.mount (tape_size N p t le_rfl) (ordinary_size N p t b) p j m)

def printNew := Format.print (last large p ht k m) (outside N p t b j k m)
  (C.exit.mount (tape_size N p t (Nat.le_add_right _ _)) (ordinary_size N p t b) p j m)

def front := (((C.route m ht).pulse K).thenDo
  ((Reserve.left fit K W Y A d P).room (first large p ht k m))).thenDo (Pulse.literal (C.printOld m ht))

def back := ((Pulse.literal (q := Site.fullSize b (Profile.width N p b j k m)) (Wire.openTray (last large p ht k m))).thenDo
  ((Reserve.right fit K W Y A d Q).room (last large p ht k m))).thenDo (Pulse.literal (C.printNew m ht))

theorem overhead :
    (C.route m ht).overhead + (C.printOld m ht).length +
      (Wire.openTray (last large p ht k m)).length + (C.printNew m ht).length ≤
        180*k + 33*carrier N b + (W.meeting A d).letters*(303*(sizeBits N+2)) := by
  have r := C.perm.price (raw_size N b) (raw_size N b) p j m
  have f := C.enter.price (tape_size N p t le_rfl) (ordinary_size N p t b) p j m
  have g := C.exit.price (tape_size N p t (Nat.le_add_right _ _)) (ordinary_size N p t b) p j m
  have h := Factor.overhead W Y A d fit large ((signed_space ht).trans (inside N p b j k m))
    (first large p ht k m) (C.perm.mount (raw_size N b) (raw_size N b) p j m) C.relabel
  have hd := overhead_size N b
  unfold Adapter.overhead at hd
  refine (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add h ((print_price _ _ _).trans f))
    (Wire.openTray_price _)) ((print_price _ _ _).trans g)).trans ?_
  omega

theorem err_front : (C.front m ht K P).err =
    3*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp only [front,Pulse.err_then,Pulse.err_literal,Pulse.err_room,
    Factor.Route.err,Reserve.left,Reserve.err]
  ring

theorem err_back : (C.back m ht K Q).err =
    ((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp only [back,Pulse.err_then,Pulse.err_literal,Pulse.err_room,Reserve.right,Reserve.err,
    zero_add,add_zero]

end Formats
end Fourier.Staircase.Profile.EdgeScan
