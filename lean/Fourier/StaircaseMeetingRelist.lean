import Fourier.StaircaseMeetingEndpoints

/-!
# Pending-order changes on the ordinary singleton register

The matching is indexed by the row and records the cell itself.
Changing the enumeration of pending cells therefore has no effect
on this encoding. The entire final relabeling word can be empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Adapter
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Strip Chunks BandKernel.Transport

variable {n b Q : ℕ} {s : Orientation} {f : Frontier} {ks ds : List Cell}
    (reach : Reachable n f ks) (fv : Reachable n f ds) (pe : ks.Perm ds)
    (i : (grid s).Cut f ds)

theorem matching :
    let L : Position n := ⟨f,ks,reach⟩
    let R : Position n := ⟨f,ds,fv⟩
    L.matching ((orderEquiv (grid s) f pe).symm i) = R.matching i := by
  intro L R
  funext j
  apply congrArg pairSlot
  ext c
  simp only [Position.partners,Finset.mem_filter,List.mem_toFinset]
  constructor
  · rintro ⟨h,u,v,e⟩
    exact ⟨pe.mem_iff.mp h,pe.mem_iff.mp u,v,e⟩
  · rintro ⟨h,u,v,e⟩
    exact ⟨pe.mem_iff.mpr h,pe.mem_iff.mpr u,v,e⟩

theorem same (fit : n ≤ b) (room : Position.cutBits b ≤ Q) :
    let E := TapeMap.concrete s fit room
    E.encode reach ((orderEquiv (grid s) f pe).symm i) = E.encode fv i := by
  let L : Position n := ⟨f,ks,reach⟩
  let R : Position n := ⟨f,ds,fv⟩
  change Staircase.pad room (L.encode ((orderEquiv (grid s) f pe).symm i) b) =
    Staircase.pad room (R.encode i b)
  have e : L.matching ((orderEquiv (grid s) f pe).symm i) = R.matching i :=
    matching reach fv pe i
  rw [Position.encode,Position.encode,e]
  rfl

theorem finish (s : Orientation) (fit : n ≤ b) (room : Position.cutBits b ≤ Q) (last : ℕ) :
    let E := TapeMap.concrete s fit room
    ∃ U : Update Q, U.cost ≤ last ∧
      ∀ i, U.Maps (E.encode reach ((orderEquiv (grid s) f pe).symm i)) (E.encode fv i) :=
  ⟨.skip,Nat.zero_le _,fun i => same reach fv pe i fit room⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Adapter
