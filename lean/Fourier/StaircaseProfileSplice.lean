import Fourier.StaircaseProfileBanks
import Fourier.StaircaseProfileNew

/-!
# Wiring full permutations to their unmatched restrictions

The deterministic map in this file is the actual two-axis
permutation bijection, with its orientation specialized to the tile.
The unused degrees are still present as zero digits.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip
open RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound
open RectangleSchedule.UnitGrid.Chunks.Binary

def tagWidth (b : ℕ) := storeSize b + b*sizeBits b
def radixWidth (N p t b : ℕ) :=
  Factor.wires (sizeBits N) (2*b) (tagWidth b) (allocation N p t b).r

variable {N p t b m n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (x : W.Packed Y A d)

abbrev Choice := Sorted (W.mixed Y A d) x

def initialTag (b : ℕ) : Bits (tagWidth b) :=
  Fin.append (Store.code b (bitReserve b) x) (blank _)

def mask (b : ℕ) (a : Choice W Y A d x) :=
  oneLine b (Young.Cut.base (W.stripMask Y A d a.val.val))

def marked (b : ℕ) (a : Choice W Y A d x) : Bits (tagWidth b) :=
  Fin.append (Store.code b (bitReserve b) x) (mask W Y A d x b a)

namespace Factor

abbrev Full := Twin (original W Y A d) (W.runs A d)
abbrev Short := Twin (short W Y A d x) (W.runs A d)

def mass (a : Choice W Y A d x) :=
  normalizedMatching (W.mixed Y A d) x a.val.val

theorem orig_eq (z : Full W Y A d) :
    amplitude (original W Y A d) (sign d) z =
      (Shuffle.full (g := W.bundle Y A d) (r := W.runs A d false) (q := W.runs A d true)).amp z :=
  rfl

theorem short_eq (z : Short W Y A d x) :
    amplitude (short W Y A d x) (sign d) z = (Shuffle.oldPair x).amp z := rfl

private theorem wire_factor
    (e : Shuffle.Wiring (Shuffle.full (g := W.bundle Y A d)
        (r := W.runs A d false) (q := W.runs A d true))
      (Shuffle.product (Shuffle.ordered (W.mixed Y A d) x) (Shuffle.oldPair x)))
    (a : Choice W Y A d x) (z : Short W Y A d x) :
    amplitude (original W Y A d) (sign d) (n := W.runs A d) ((show Full W Y A d ≃ Choice W Y A d x × Short W Y A d x from e.run).symm (a,z)) =
      mass W Y A d x a * amplitude (short W Y A d x) (sign d) z := by
  rw [orig_eq,short_eq]
  exact Shuffle.Wiring.inv_product e a z

structure Relabel where
  run : Full W Y A d ≃ Choice W Y A d x × Short W Y A d x
  weight : ∀ a z, amplitude (original W Y A d) (sign d) (run.symm (a,z)) =
    mass W Y A d x a * amplitude (short W Y A d x) (sign d) z

def wiring
    (e : Shuffle.Wiring (Shuffle.full (g := W.bundle Y A d)
        (r := W.runs A d false) (q := W.runs A d true))
      (Shuffle.product (Shuffle.ordered (W.mixed Y A d) x) (Shuffle.oldPair x))) :
    Relabel W Y A d x where
  run := e.run
  weight := wire_factor W Y A d x e

def splice := wiring W Y A d x (Shuffle.bothAxes (W.mixed Y A d) x (sign d true)
  (fun _ _ => rfl))

variable (enough : radixWidth N p t b ≤ Site.fullSize b m)

def freshFull :=
  padded enough (blank _) ((banks W A d fit large).beginAt (original W Y A d)
    (allocation N p t b).r (initialTag W Y A d x b))

def packedFull (z : Full W Y A d) :=
  padded enough (blank _) ((banks W A d fit large).endAt (original W Y A d) (sign d)
    (allocation N p t b).r (initialTag W Y A d x b) z)

def freshShort (a : Choice W Y A d x) :=
  padded enough (blank _) ((banks W A d fit large).beginAt (short W Y A d x)
    (allocation N p t b).r (marked W Y A d x b a))

def packedShort (a : Choice W Y A d x) (z : Short W Y A d x) :=
  padded enough (blank _) ((banks W A d fit large).endAt (short W Y A d x) (sign d)
    (allocation N p t b).r (marked W Y A d x b a) z)

def pairWord (K : Routine) :=
  (prepare W A d fit large K (tagWidth b) (allocation N p t b).r).room enough

theorem drawFull (K : Routine) :
    (pairWord W A d fit large enough K).exactOp (freshFull W Y A d fit large x enough) =
      ∑ z, amplitude (original W Y A d) (sign d) z • packedFull W Y A d fit large x enough z := by
  erw [pairWord,freshFull,padded_at,prepare,Pair.apply (original W Y A d) (sign d) (banks W A d fit large) (fun c i _ => W.degree_bound Y A d c i),
    map_sum]
  exact Finset.sum_congr rfl fun _ _ => map_smul _ _ _

theorem drawShort (K : Routine) (a : Choice W Y A d x) :
    (pairWord W A d fit large enough K).exactOp (freshShort W Y A d fit large x enough a) =
      ∑ z, amplitude (short W Y A d x) (sign d) z • packedShort W Y A d fit large x enough a z := by
  erw [pairWord,freshShort,padded_at,prepare,Pair.apply _ (sign d) (banks W A d fit large) (short_bound W Y A d fit x),map_sum]
  exact Finset.sum_congr rfl fun _ _ => map_smul _ _ _

end Factor
end Fourier.Staircase.Profile
