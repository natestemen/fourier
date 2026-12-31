import Fourier.StaircaseProfileRoute

/-!
# Recovering the incoming cut and gathering its coefficients

The two ordinary content words determine the edge shapes through
the old prefix formula. The matching determines the cell counts.
On occupied registers the three ordinary records are the original
thin label. This also proves disjointness of the occupied columns.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Entry
open CliffordT Sweep Strip Young Young.StripSeed
open RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound
open RectangleSchedule.UnitGrid.Chunks.Binary

variable {N p t b m n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (x : W.Packed Y A d) (a : Choice W Y A d x)
    (P : Fill (W.place.active Y).left) (S : Fill (W.place.active Y).right)

def Readable :=
  Extends (Packet.reference (chain x 0)) P ∧ Extends (Packet.reference (chain x 0)) S ∧
    readShape (W.bundle Y A d) (W.runs A d false) (W.runs A d true) P S a.val.val = x.shape ∧
    readBits (W.bundle Y A d) (W.runs A d false) (W.runs A d true) a.val.val = x.bits

theorem readable (nz : Inbound.prepared (W.mixed Y A d) x (P,S,a) ≠ 0) :
    Readable W Y A d x a P S := by
  refine ⟨?_,?_,lookup_shape (W.mixed Y A d) x (b := a.val.val) (P := P) (S := S) (K := chain x 0) nz,
    lookup_bits (W.mixed Y A d) x (b := a.val.val) (P := P) (S := S) (K := chain x 0) nz⟩
  rw [prepared_eq] at nz
  · exact row_based x _ P (left_ne_zero_of_mul (left_ne_zero_of_mul nz))
  · rw [prepared_eq] at nz
    exact column_based x _ S (right_ne_zero_of_mul (left_ne_zero_of_mul nz))

variable (fit : n ≤ b) (large : b ≤ 2*N)
    (room : externalBits N p t b ≤ Site.fullSize b m)

def page : State (Site.fullSize b m) :=
  let left := Word.data (sign d false) (2*b) (allocation N p t b).d b P
  let right := Word.data (sign d true) (2*b) (allocation N p t b).d b S
  ket (Staircase.pad room (Fin.append (Fin.append (fields left) (fields right))
    (mask W Y A d x b a)))

def read (u : Registers (W.mixed Y A d) x) := page W Y A d x u.2.2 u.1 u.2.1 room

theorem page_read (i : W.Fibre Y A d x) :
    read W Y A d x room (W.readRegisters Y A d x i) =
      ket (W.fromBits Y d fit large p t room i.val) := by
  rw [read,page,mask]
  simp only [Tile.readRegisters,Tile.mask_inverse]
  rfl

private theorem live {ι : Type} [Fintype ι] {q : ℕ} (f : ι → ℂ) (g : ι → State q) :
    ∑ i : Occupied f, f i.val • g i.val = ∑ i, f i • g i := by
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro i h
  have eq : f i = 0 := by_contra fun ne => h ⟨⟨i,ne⟩,rfl⟩
  rw [eq,zero_smul]

theorem collect :
    (∑ i, W.incomingProfile Y A d x i • ket (W.fromBits Y d fit large p t room i)) =
      ∑ u, Inbound.prepared (W.mixed Y A d) x u • read W Y A d x room u := by
  rw [← live _ (fun i => ket (W.fromBits Y d fit large p t room i)),← live _ (read W Y A d x room),
    ← Equiv.sum_comp (W.registers Y A d x)]
  refine Finset.sum_congr rfl fun i _ => ?_
  change _ = Inbound.prepared _ _ (W.readRegisters Y A d x i) • read _ _ _ _ _ _ (W.readRegisters Y A d x i)
  rw [Tile.weight,page_read W Y A d x fit large]

theorem sum :
    (∑ i, W.incomingProfile Y A d x i • ket (W.fromBits Y d fit large p t room i)) =
      ∑ a, ∑ P, ∑ S, Inbound.prepared (W.mixed Y A d) x (P,S,a) • page W Y A d x a P S room := by
  rw [collect]
  simp only [Fintype.sum_prod_type,read]
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

end Fourier.Staircase.Profile.Entry
