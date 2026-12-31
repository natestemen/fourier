import Fourier.StaircaseEndRebuild

/-!
# Endpoint installation from elementary arithmetic and sorting

The two circuits below have the opposing endpoint actions required
by the compact meeting. The Boolean profile formats comprise only
the permutation splice and the two signed-to-ordinary label changes.
The scans, coordinate loads, cache conversions, and their adjoints
are constructed in this development.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Budget
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Sweep Sweep.Mobile Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

variable {N p t b n h j k c l u v : ℕ} {s : Orientation} {W : Tile n} {A : W.Shapes}
    {d : Orientation} {fit : n ≤ b} {large : b ≤ 2*N} (Y : W.place.Exit s)
    (I : Install (processor N p t b j k c h) h (spec W A d fit N p t))
    (T : Port.Lists.Format N p t b)
    (sort : Group.Compiler l) (pos : 0 < b) (le : Group.cost l N b ≤ k)

include sort pos le in
theorem prepare (large : b ≤ 2*N) :
    ∃ E : Formats.Streaming Y I T (Unsigned.budget c N p b),
      E.entry.compress.size ≤ k ∧ E.exit.compress.size ≤ k := by
  let R := spec W A d fit N p t
  have mat : (Reserve.layout W A d).capacity = R.full := by funext e;cases e <;> rfl
  obtain ⟨left,f,ef⟩ := Group.available_job (R := R) (ready_initial _ _)
    (Reserve.count W A d fit (ready_initial _ _)) mat I.script.fit T
    (W.bundle Y A d).left sort pos large
  obtain ⟨right,g,eg⟩ := Group.available_job (R := R) (Slice.Place.end_ready _ _)
    (Reserve.count W A d fit (Slice.Place.end_ready _ _)) mat I.script.fit T
    (W.bundle Y A d).left sort pos large
  exact ⟨⟨encoder R j c left (f.trans le),encoder R j c right (g.trans le),ef,eg⟩,
    f.trans le,g.trans le⟩

variable {Y}

def profiles (sort : Group.Compiler l) (pos : 0 < b) (le : Group.cost l N b ≤ k)
    (large : b ≤ 2*N) (Y : W.place.Exit s) :=
  (prepare Y I T sort pos le large).choose

variable (C : Formats W Y A d (W.roots Y) fit large p t k)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (law : Unsigned.Compiler c) (normal : Port.Lists.Canonical T)
    (small : (W.meeting A d).cells ≤ bitReserve b)

def endpoints :=
  pair C ht K P Q I T law (profiles I T sort pos le large Y) normal small

theorem endpoint_price :
    (endpoints I T sort pos le C ht K P Q law normal small).old.length +
      (endpoints I T sort pos le C ht K P Q law normal small).new.length ≤
      bill K N p b j k h u v c (W.meeting A d) :=
  price C ht K P Q I T law (profiles I T sort pos le large Y) normal small
    (prepare Y I T sort pos le large).choose_spec.1
    (prepare Y I T sort pos le large).choose_spec.2

end Fourier.Staircase.Profile.EdgeScan.Budget
