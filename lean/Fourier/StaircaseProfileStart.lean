import Fourier.StaircaseProfileMount

/-!
# Literal first words of both profile preparations

The ordinary entry moves a single cut field and leaves the blank
strip records in place. The incoming entry also writes the public
capacities to the first-slot headers of the signed permutation bank.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Wire
open CliffordT Sweep Peel Strip RectangleSchedule.Geometry

variable {b m N p t n : ℕ} {s : Orientation}

def openTray (enough : Fits N p t b (storeSize b) m) :=
  (suppliedField b m).word (((Field.identity (storeSize b)).tray N p t b).expand
    (Q := Site.fullSize b m) enough)

theorem openTray_price (enough : Fits N p t b (storeSize b) m) :
    (openTray enough).length ≤ 3*storeSize b := by
  apply (Field.length _ _).trans
  erw [Field.expand_cost]
  simp

theorem openTray_at (enough : Fits N p t b (storeSize b) m) (x : Bits (storeSize b)) :
    eval (openTray enough) (ket (Sweep.pad b m x)) = stage enough x (empty N p t b) := by
  change eval _ (ket ((suppliedField b m).code x)) = _
  erw [openTray,Field.acts,Field.expand_ket,Field.tray_ket]
  rfl

variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (enough : radixWidth N p t b ≤ Site.fullSize b m)

def fullField :=
  let F := (Field.identity (storeSize b)).post (blank (b*sizeBits b))
  let z := (Factor.banks W A d fit large).header (Factor.original W Y A d)
  (F.radix (allocation N p t b).r z).expand enough

def openFull :=
  (suppliedField b m).word (fullField W Y A d fit large enough)

theorem openFull_price :
    (openFull W Y A d fit large enough).length ≤
      3*storeSize b + Factor.front (sizeBits N) (2*b) := by
  let F := (Field.identity (storeSize b)).post (blank (b*sizeBits b))
  let z := (Factor.banks W A d fit large).header (Factor.original W Y A d)
  have charge : F.cost = 0 := by simp [F]
  have h : (fullField W Y A d fit large enough).cost ≤ Factor.front (sizeBits N) (2*b) :=
    (Field.expand_cost (F.radix (allocation N p t b).r z) enough).trans_le
      ((F.radix_cost _ _).trans_eq (by rw [charge,Nat.add_zero]))
  apply (Field.length _ _).trans
  exact Nat.add_le_add ((Nat.add_le_add_right (supplied_cost b m).le _).trans_eq
    (Nat.zero_add _)) h

theorem openFull_at (x : W.Packed Y A d) :
    eval (openFull W Y A d fit large enough) (supplied b m x) =
      Factor.freshFull W Y A d fit large x enough := by
  let word := Store.code b (bitReserve b) x
  change eval _ (ket ((suppliedField b m).code word)) = _
  erw [openFull,Field.acts,fullField,Field.expand_ket,Field.radix_ket]
  rfl

end Fourier.Staircase.Profile.Wire
