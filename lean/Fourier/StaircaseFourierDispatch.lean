import Fourier.StaircaseFourierSlices
import Fourier.StaircaseFourierTimer
import Fourier.StaircaseFourierAssembly

/-!
# One emitted gate list for all saved sizes, labels, and spectators

The obligation at a label is a legal list of requests for a fixed
tree, split into consecutive meetings with the appropriate physical
boundary circuits. The list of gates at each processor leaf, including
the pad slots, is independent of the label.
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

structure Frame (R : Type) (b m p k n a r w : ℕ) where
  /-- Parent fields are still present on the physical tape. -/
  kept : ℕ
  fits : kept ≤ n
  x : labelsAt b R n
  order : Tag b R → Equiv.Perm (Fin a)
  plug : Tag b R → Bits (payload b m p k) ↪ Bits (a*r+w)

variable {X : Frame R b m p k n a r w}

structure Dispatch (F : Factory m p b k) (X : Frame R b m p k n a r w)
    (s : Orientation) (late : Bool) (D C u v e H J L G : ℕ) where
  tree : Routing.Resident.Schedule n a r w D C u v e
  limits : PlanLimits b m p (n-X.kept) a r w D u v e H J L
  price : tree.Priced (G*Mobile.step m p b)
  pieces : ∀ z : Tag b R, ∀ h : Complete z.2.2, ∃ es,
    Routing.Legal (X.x z) tree.ts es ∧
      Checks F s late X.plug z h (Routing.Resident.direct tree.instructions (X.order z) es)

namespace Dispatch
variable (T : Dispatch F X s late D C u v e H J L G)

def blocks (z : Tag b R) : Circuit (a*r+w) :=
  if h : Complete z.2.2 then
    Routing.Resident.direct T.tree.instructions (X.order z) (T.pieces z h).choose
  else []

omit [Fintype R] in
theorem local_ok (z : Tag b R) (h : Complete z.2.2) :
    Pointwise (maps s X.plug) F.big late m p z h (T.blocks z) := by
  rw [blocks,dif_pos h]
  exact (T.pieces z h).choose_spec.2.pointwise

def region : Region (physical X.x X.order r w D C u) (maps s X.plug) F.big late m p :=
  routedRegion X.x X.order T.tree T.blocks T.local_ok (by
    intro z h
    refine ⟨T.blocks z,?_,fun _ _ => rfl⟩
    rw [blocks,dif_pos h]
    exact ⟨_,(T.pieces z h).choose_spec.1,rfl⟩)

theorem literal : T.region.word = T.tree.program := rfl

theorem gate_count :
    T.region.word.length ≤ timerRate H G C J * volume m p b :=
  public_price T.limits T.tree T.price

omit [Fintype R] in
include T in
theorem wire_count :
    bank n a r w D C u - X.kept ≤ wireFactor L H C J * storage m p b := by
  apply le_trans _ (bank_limits (C := C) T.limits)
  have := X.fits
  unfold bank
  omega

theorem correct (x : Source b R) :
    dist (eval T.tree.program (view (physical X.x X.order r w D C u)
      (maps s X.plug) late false x))
      (view (physical X.x X.order r w D C u) (maps s X.plug) late true x) ≤
      Region.loss b m p * ‖x‖ :=
  T.region.close x

end Dispatch
end Timed
end Fourier.Staircase.Transform
