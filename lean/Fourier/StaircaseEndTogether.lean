import Fourier.StaircaseEndBlocks

/-!
# Coherent endpoint pair from controlled deterministic changes

There is one traversal and one sampler per pass on the joint bank.
The cost of the controls is charged once. No sum over sectors occurs,
including in the empty family.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Joint
open Sweep Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

variable {N p t b n h j k c u v l r z : ℕ} {s : Orientation} {W : Tile n} {A : W.Shapes}
    {d : Orientation} {fit : n ≤ b} {large : b ≤ 2*N}
    (I : Install (Budget.processor N p t b j k c h) h (spec W A d fit N p t))
    (T : Port.Lists.Format N p t b) (sort : Group.Compiler l)
    (pos : 0 < b) (le : Group.cost l N b ≤ k)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (law : Unsigned.Compiler c) (norm : Port.Lists.Canonical T)
    (small : (W.meeting A d).cells ≤ bitReserve b)
    (C : ∀ y : W.Segment s, Formats W (W.view y) A d (W.roots (W.view y)) fit large p t k)

def classical (y : W.Segment s) :=
  changes I T ht (C y) (Budget.profiles I T sort pos le large (W.view y))

def pair (y : W.Segment s) :=
  Budget.endpoints I T sort pos le (C y) ht K P Q law norm small

local notation "reg" => Budget.total N p t b j k c h
local notation "wavePair" => pair I T sort pos le ht K P Q law norm small C
local notation "draw" => fixed I ht K P Q law large
local notation "ops" => classical I T sort pos le ht C

theorem old (y : W.Segment s) :
    (wavePair y).old = (draw).old (ops y) :=
  old_eq I T ht K P Q law (C y) (Budget.profiles I T sort pos le large (W.view y)) norm small

theorem new (y : W.Segment s) :
    (wavePair y).new = (draw).new (ops y) :=
  new_eq I T ht K P Q law (C y) (Budget.profiles I T sort pos le large (W.view y)) norm small

theorem controls (tag : W.Segment s → Bits r) (E : Changes (reg+r))
    (runs : ∀ y, E.RunsOn (ops y) (tag y)) (paid : E.cost ≤ z) :
    ∃ U V : Circuit (reg+r), (∀ y, Cauchy.Control.Runs (tag y) U (wavePair y).old) ∧
      (∀ y, Cauchy.Control.Runs (tag y) V (wavePair y).new) ∧
      U.length+V.length ≤ Budget.bill K N p b j k h u v c (W.meeting A d) + z := by
  have bound (y : W.Segment s) : ((draw).old (ops y)).length + ((draw).new (ops y)).length ≤
      Budget.bill K N p b j k h u v c (W.meeting A d) := by
    rw [← old I T sort pos le ht K P Q law norm small C y,
      ← new I T sort pos le ht K P Q law norm small C y]
    exact Budget.endpoint_price I T sort pos le (C y) ht K P Q law norm small
  obtain ⟨U,V,a,b,price⟩ := (draw).compile (ops) tag E runs paid bound
  refine ⟨U,V,fun y => ?_,fun y => ?_,price⟩
  · rw [old]
    exact a y
  · rw [new]
    exact b y

end Fourier.Staircase.Profile.EdgeScan.Joint
