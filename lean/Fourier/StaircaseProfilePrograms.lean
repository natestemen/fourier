import Fourier.StaircaseProfileCapacity

/-!
# Endpoint tasks expressed independently of workspace choices

A formatter supplies Boolean jobs and a size cap. Their widths are
determined by the actual strings of the two endpoints. The same set
of jobs can be installed for every crossing machine size. The number
of extra wires is derived here, including the scratch of the jobs.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip Format

variable {N p t b m n j k : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)
    (fit : n ≤ b) (large : b ≤ 2*N)

structure Programs (p t k : ℕ) where
  perm : Change (raw N b) (raw N b) k
  enter : Change (tapeWidth N p t b (tagWidth b)) (externalBits N p t b) k
  exit : Change (tapeWidth N p t b (storeSize b)) (externalBits N p t b) k
  left : Menus W A d N p t b (tagWidth b)
  right : Menus W A d N p t b (storeSize b)
  relabel : ∀ x a v, perm.Links
    (Factor.originalCode W Y A d fit large x ((Factor.splice W Y A d x).run.symm (a,v)))
    (Factor.shortCode W Y A d fit large x a v)
  oldRead : ∀ x a, left.Incoming fit large (Y := Y) x (marked W Y A d x b a)
  newRead : ∀ v, right.Outgoing fit large (Y := Y) v (newTag W Y A d b v)
  oldMap : ∀ x a P S, Entry.Readable W Y A d x a P S →
    enter.Links (Tape.header (a := allocation N p t b) (marked W Y A d x b a)
      (oldInk W Y A d fit N p t x P S)) (prior W Y A d N p t b x a P S)
  newMap : ∀ v P S, Exit.Readable W Y A d z v P S →
    exit.Links (Tape.header (a := allocation N p t b) (newTag W Y A d b v)
      (newInk W Y A d fit N p t v P S)) (later W Y A d N p t b v P S)

namespace Programs
variable {W Y A d z fit large} (P : Programs W Y A d z fit large p t k)
    (ht : t ≤ (N+1)^j)

def install (m : ℕ) (ht : t ≤ (N+1)^j) :
    Adapter W Y A d z fit large (outside N p t b j k m) where
  signed := (signed_space ht).trans (inside N p b j k m)
  first := Nat.le_trans (old_space large ht) (inside N p b j k m)
  last := Nat.le_trans (new_space large ht) (inside N p b j k m)
  permutation := P.perm.mount (raw_size N b) (raw_size N b) p j m
  enter := P.enter.mount (tape_size N p t le_rfl) (ordinary_size N p t b) p j m
  exit := P.exit.mount (tape_size N p t (Nat.le_add_right _ _)) (ordinary_size N p t b) p j m
  left := P.left
  right := P.right
  relabel := P.relabel
  oldRead := P.oldRead
  newRead := P.newRead
  oldMap := P.oldMap
  newMap := P.newMap

theorem format_price :
    (P.install m ht).cost + Adapter.overhead N b ≤ 180*k + 33*carrier N b := by
  have r := P.perm.price (raw_size N b) (raw_size N b) p j m
  have f := P.enter.price (tape_size N p t le_rfl) (ordinary_size N p t b) p j m
  have g := P.exit.price (tape_size N p t (Nat.le_add_right _ _)) (ordinary_size N p t b) p j m
  exact (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add r f) g) (overhead_size N b)).trans_eq
    (by ring)

end Programs
end Fourier.Staircase.Profile
