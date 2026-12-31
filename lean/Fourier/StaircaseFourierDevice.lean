import Fourier.StaircaseFourierDispatch
import Fourier.StaircaseFourierIndexBudget

/-!
# Installing the public sweeps into a forward or inverse Fourier call

The two dispatches can have different instructions and partitions of
time. The same live bank is used in both. The external sorting calls
are each surrounded by a literal reversible encoding and decoding.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

namespace Timed
variable {m p b k n a r w D C u v e H J L G : ℕ} {R : Type} [Fintype R] {s : Orientation}
    {F : Factory m p b k} {late : Bool}

structure Reorder (b m p H q : ℕ) (x y : Image m q) where
  enter : Circuit q
  leave : Circuit q
  budget : enter.length + leave.length ≤ H*volume m p b

namespace Reorder
variable {q : ℕ} {x y : Image m q}

def block (A : Reorder b m p H q x y) :
    Block p x y [fullPerm b] (H*volume m p b) (quota b) := by
  let i := (eval A.enter).toLinearIsometry.comp x
  let o := (eval A.leave).symm.toLinearIsometry.comp y
  let load : Block p x i [] A.enter.length 0 := .exactWord p _ (fun _ => rfl)
  let unload : Block p o y [] A.leave.length 0 :=
    .exactWord p _ (fun _ => (eval A.leave).apply_symm_apply _)
  let body := (load.thenDo (Block.invoke p (fullPerm b) i o)).thenDo unload
  exact body.limit (.refl _) A.budget (Nat.zero_le _)

end Reorder

def price (H G C J B : ℕ) := timerRate H G C J + 4*B

abbrev cap (n a r w D C u : ℕ) := Transform.bank n a r w D C u

structure Device (F : Factory m p b k) (X : Frame R b m p k n a r w)
    (s : Orientation) (D C u v e H J L G B : ℕ) where
  input : Source b R →ₗᵢ[ℂ] State (cap n a r w D C u)
  output : EuclideanSpace ℂ (Young.Output b R) →ₗᵢ[ℂ] State (cap n a r w D C u)
  ref : Logical m →ₗᵢ[ℂ] Source b R
  save : Index.Chain p (2*b) B (input.comp ref)
    ((view (physical X.x X.order r w D C u) (maps s X.plug) false false).comp ref)
    (Index.widths b false)
  early : Dispatch F X s false D C u v e H J L G
  pivot : Index.Chain p (2*b) B
    ((view (physical X.x X.order r w D C u) (maps s X.plug) false true).comp ref)
    ((view (physical X.x X.order r w D C u) (maps s X.plug) true false).comp ref)
    (Index.widths b true)
  late : Dispatch F X s true D C u v e H J L G
  domain : Reorder b m p (price H G C J B) (cap n a r w D C u)
    ((lastView (physical X.x X.order r w D C u) (maps s X.plug) .sorted).comp ref)
    ((lastView (physical X.x X.order r w D C u) (maps s X.plug) .first).comp ref)
  image : Reorder b m p (price H G C J B) (cap n a r w D C u)
    ((lastView (physical X.x X.order r w D C u) (maps s X.plug) .first).comp ref)
    ((lastView (physical X.x X.order r w D C u) (maps s X.plug) .both).comp ref)
  restore : Index.Chain p (2*b) B
    ((lastView (physical X.x X.order r w D C u) (maps s X.plug) .both).comp ref)
    ((finalMap output).comp ref) (Index.widths b false)

namespace Device
variable {X : Frame R b m p k n a r w} {B : ℕ} (Z : Device F X s D C u v e H J L G B)

def arms : Interfaces (physical X.x X.order r w D C u) (maps s X.plug)
    F.big p (price H G C J B) Z.ref Z.input Z.output where
  save := Z.save.fourier F.big (Nat.le_add_left _ _)
  early := Z.early.region
  early_bound := Z.early.gate_count.trans (Nat.mul_le_mul_right _ (Nat.le_add_right _ _))
  pivot := Z.pivot.fourier F.big (Nat.le_add_left _ _)
  late := Z.late.region
  late_bound := Z.late.gate_count.trans (Nat.mul_le_mul_right _ (Nat.le_add_right _ _))
  domain := Z.domain.block
  image := Z.image.block
  restore := Z.restore.fourier F.big (Nat.le_add_left _ _)

def first (i : Machine.Config) : Point m (cap n a r w D C u) := ⟨i,Z.input.comp Z.ref⟩
def last (o : Machine.Config) : Point m (cap n a r w D C u) :=
  ⟨o,(finalMap Z.output).comp Z.ref⟩

def reserve (X : Frame R b m p k n a r w) (D C u : ℕ) := cap n a r w D C u - X.kept

end Device
end Timed
end Fourier.Staircase.Transform
