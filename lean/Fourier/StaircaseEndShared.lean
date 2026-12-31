import Fourier.StaircaseEndBank

/-!
# One band pair with concrete outside labels

Only the six deterministic address changes require joint execution
conditioned on a singleton cut label. The samplers and all cache
traversals use the fixed lists proved above.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Region
open RectangleSchedule RectangleSchedule.UnitGrid Chunks Sweep
open Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

variable {N p t b j k c n u v l z : ℕ} {W : Tile n} {A : W.Shapes} {d s : Orientation}
    {fit : n ≤ b} {pos : 0 < b} {large : b ≤ 2*N} {ht : t ≤ (N+1)^j}
    {T : Port.Lists.Format N p t b} {norm : Port.Lists.Canonical T}
    {ops : Sweep.Mobile.MeetingEdge.Adapter.Operations N p t b}
    {small : (W.meeting A d).cells ≤ bitReserve b}
    {sort : Group.Compiler l} {le : Group.cost l N b ≤ k}

def Data (W : Tile n) (s : Orientation) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Port.Lists.Format N p t b) (norm : Port.Lists.Canonical T)
    (ops : Sweep.Mobile.MeetingEdge.Adapter.Operations N p t b)
    (small : (W.meeting A d).cells ≤ bitReserve b)
    (sort : Group.Compiler l) (le : Group.cost l N b ≤ k) (c z : ℕ) : Prop :=
  let I := Wide.installed pos large ht T norm ops W A d fit small
    (Budget.fits (spec W A d fit N p t) j k c (core N p t b j))
  Outside.Codec W s d N p t b k ∧
    ∃ (C : ∀ y : W.Segment s,
      Formats W (W.view y) A d (W.roots (W.view y)) fit large p t k)
      (E : Joint.Changes (total N p t b j k c)),
      E.cost ≤ z ∧ ∀ y, E.RunsOn (Joint.classical I T sort pos le ht C y) (Outside.label W s fit y)

variable (K : Routine) (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (law : Unsigned.Compiler c)

include law P Q in
theorem boundary (data : Data W s A d fit pos large ht T norm ops small sort le c z) :
    Wide.Boundary W s A d fit pos large ht T norm ops small
      (Budget.fits (spec W A d fit N p t) j k c (core N p t b j))
      (room N p t b j k c) k (fixed N p t b j k z) (per K N p b j u v c) := by
  let I := Wide.installed pos large ht T norm ops W A d fit small
    (Budget.fits (spec W A d fit N p t) j k c (core N p t b j))
  obtain ⟨codec,C,E,cost,runs⟩ := data
  obtain ⟨U,V,before,after,price⟩ :=
    Joint.controls I T sort pos le ht K P Q law norm small C (Outside.label W s fit) E runs cost
  refine ⟨codec,Joint.pair I T sort pos le ht K P Q law norm small C,U,V,before,after,?_⟩
  rw [Nat.add_assoc]
  apply (Nat.add_le_add_left price _).trans_eq
  rw [Budget.bill,fixed,per]
  ring

end Fourier.Staircase.Profile.EdgeScan.Region
