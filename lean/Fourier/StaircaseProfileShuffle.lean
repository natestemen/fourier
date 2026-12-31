import Fourier.StaircaseProfileFormat

/-!
# The only matching-specific reversible obligation

A pair of Boolean programs must compute the two-axis relabeling of
the digit, header, and tag strings in both directions. The initial
headers are public. The final headers are obtained from the preceding
edge scan. The constructor supplies all three physical words.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT Sweep Strip Format

variable {N p t b m n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (large : b ≤ 2*N)
    (x : W.Packed Y A d)

def originalCode (z : Full W Y A d) : Bits (raw N b) :=
  let P := banks W A d fit large
  data (P.digits (original W Y A d) (sign d) z) (P.header (original W Y A d))
    (initialTag W Y A d x b)

def shortCode (a : Choice W Y A d x) (z : Short W Y A d x) : Bits (raw N b) :=
  let P := banks W A d fit large
  data (P.digits (short W Y A d x) (sign d) z) (P.header (short W Y A d x))
    (marked W Y A d x b a)

variable (enough : radixWidth N p t b ≤ Site.fullSize b m)
    (tapes : Fits N p t b (tagWidth b) m)
    (B : Bridge (raw N b) (raw N b) (Site.fullSize b m))

def Correct := ∀ y a z, B.Links
  (originalCode W Y A d fit large y ((splice W Y A d y).run.symm (a,z)))
  (shortCode W Y A d fit large y a z)

theorem input (z : Full W Y A d) :
    ket ((radix enough).code (originalCode W Y A d fit large x z)) =
      packedFull W Y A d fit large x enough z := by
  rw [originalCode,radix_at]
  rfl

theorem output (a : Choice W Y A d x) (z : Short W Y A d x) :
    ket ((radix enough).code (shortCode W Y A d fit large x a z)) =
      packedShort W Y A d fit large x enough a z := by
  rw [shortCode,radix_at]
  rfl

def route (ok : Correct W Y A d fit large B) : Route W Y A d fit large tapes where
  enough := enough
  enter := Wire.openFull W Y A d fit large enough
  relabel := B.gates (radix enough) (radix enough)
  leave := reset W Y A d fit large enough tapes
  first := Wire.openFull_at W Y A d fit large enough
  act := by
    intro y a z
    rw [← input,← output]
    exact B.action _ _ (ok y a z)
  last := reset_at W Y A d fit large enough tapes

theorem overhead (ok : Correct W Y A d fit large B) :
    (route W Y A d fit large enough tapes B ok).overhead ≤
      3*storeSize b + front (sizeBits N) (2*b) + B.cost +
      ((W.meeting A d).letters*(303*(sizeBits N+2)) + 3*tagWidth b) := by
  have h := B.price (radix enough) (radix enough)
  rw [radix_cost,zero_add,add_zero] at h
  exact Nat.add_le_add (Nat.add_le_add (Wire.openFull_price W Y A d fit large enough) h)
    (cost_reset W Y A d fit large enough tapes)

end Fourier.Staircase.Profile.Factor
