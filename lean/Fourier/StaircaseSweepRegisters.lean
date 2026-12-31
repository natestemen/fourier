import Fourier.StaircaseSweepImage
import Fourier.OpenRadixClean

/-!
# Explicit input registers and erasure of the matching auxiliaries

The occupied coefficient fibre is identified with the prepared old
words and the sorted matching. The signed permutation states generating
the matching return all old permutation factors.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound Young Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (y : W.Packed Y A d)

abbrev Fibre := Occupied (W.incomingProfile Y A d y)
abbrev Draw := Occupied (Inbound.prepared (W.mixed Y A d) y)
abbrev Draws := Σ y, W.Draw Y A d y

variable (x : W.Fibre Y A d y)

theorem label_valid :
    chain x.val 0 = chain y 0 ∧
    Inbound.assignment (W.mixed Y A d) y (W.matching Y A d x.val) ≠ 0 ∧
    Ordered y (W.matching Y A d x.val) := by
  have h : W.incomingCoeff Y A d x.val y ≠ 0 := x.property
  rw [W.incoming_prepared,extract] at h
  split at h
  · assumption
  · contradiction

def readRegisters : Registers (W.mixed Y A d) y :=
  let a := W.label_valid Y A d y x
  (rowIndex (g := W.place.active Y) x.val (W.thin Y),
    colIndex (g := W.place.active Y) x.val (W.thin Y),
    ⟨⟨W.matching Y A d x.val,a.2.1⟩,a.2.2⟩)

theorem weight :
    Inbound.prepared (W.mixed Y A d) y (W.readRegisters Y A d y x) =
      W.incomingProfile Y A d y x.val := by
  rw [incomingProfile,incoming_prepared,extract,dif_pos (W.label_valid Y A d y x)]
  rfl

def draw : W.Draw Y A d y := ⟨W.readRegisters Y A d y x,by rw [W.weight];exact x.property⟩

def stripMask (m : (W.bundle Y A d).Pending (W.runs A d true) 0) :
    (W.place.active Y).Pending W.cols.size 0 :=
  Packet.liftMask (L := (W.bundle Y A d).left) (L' := (W.place.active Y).left) rfl
    (Slice.rest_eq (g := W.place.active Y) (h := W.bundle Y A d) rfl (W.bundle_top Y A d)).symm m

theorem mask_inverse (i : W.Input Y) :
    W.stripMask Y A d (W.matching Y A d i) = ticket (W.place.signs Y) i :=
  Packet.lift_back _ _ _

theorem read_injective : Function.Injective (W.draw Y A d y) := by
  intro a b h
  apply Subtype.ext
  have e : W.readRegisters Y A d y a = W.readRegisters Y A d y b := congrArg Subtype.val h
  refine Slice.input_ext (W.place.signs Y) (W.thin Y) s (fun _ _ => rfl)
    ((W.label_valid Y A d y a).1.trans (W.label_valid Y A d y b).1.symm)
    (congrArg Prod.fst e) (congrArg (fun z => z.2.1) e) ?_
  rw [← W.mask_inverse Y A d a.val,← W.mask_inverse Y A d b.val]
  exact congrArg (fun z => W.stripMask Y A d z.2.2.val.val) e

def registers : W.Fibre Y A d y ≃ W.Draw Y A d y :=
  Equiv.ofBijective _ (occupied_bijective
    ((W.incoming_orthonormal Y A d y y).trans (if_pos rfl))
    (W.incoming_unit Y A d y) (W.draw Y A d y)
    (W.read_injective Y A d y) (W.weight Y A d y))

variable (a : W.Draws Y A d)

def thinLabel := ((W.registers Y A d a.1).symm a.2).val

theorem relabelled : W.readRegisters Y A d a.1 ((W.registers Y A d a.1).symm a.2) = a.2.val :=
  congrArg Subtype.val ((W.registers Y A d a.1).apply_symm_apply a.2)

def amplitude :=
  rowState a.1 (Packet.reference _) a.2.val.1 *
    columnState a.1 (Packet.reference _) a.2.val.2.1 *
    Shuffle.undo (W.mixed Y A d) a.1 (sign d true) (fun _ _ => rfl) a.2.val.2.2

theorem exact_amplitude :
    W.incomingProfile Y A d a.1 (W.thinLabel Y A d a) = W.amplitude Y A d a := by
  unfold thinLabel amplitude
  rw [← W.weight,W.relabelled,Shuffle.clean_preparation]

theorem nonzero : W.amplitude Y A d a ≠ 0 := by
  rw [amplitude,Shuffle.clean_preparation]
  exact a.2.property

end Fourier.Staircase.Sweep.Tile
