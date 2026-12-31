import Fourier.StaircaseFourierPrice

/-!
# The meeting construction at every complete saved file

All files share a width and a precision. This first produces local
words. Implementing them on a coherent address register is a separate
condition.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {n b m p k r : ℕ} {R : Type} {s : Orientation}

abbrev wires (m p b k r : ℕ) := work m p (slots m) b 4 k + r

def route (big : M ≤ b) (late : Bool) (z : Tag b R) (h : Complete z.2.2) :
    Plan (layoutAt big z h).coarse (positionAt late true z).path (positionAt late true z).pending
      (positionAt late false z).path (positionAt late false z).pending := by
  cases late
  · exact (layoutAt big z h).front
  · exact (layoutAt big z h).back

theorem route_ledger (big : M ≤ b) (late : Bool) (z : Tag b R) (h : Complete z.2.2) :
    (route big late z h).ledger (layoutAt big z h).label (direction late) =
      ledger (layoutAt big z h) late := by
  cases late <;> rfl

def Ready (P : Sweep.Partition n) (B : Shapes P) (d : Orientation)
    (E : TapeMap n s (wires m p b k r)) (f : Chunks.Position n)
    (fit : n ≤ b) (small : b ≤ m) (K : Routine) (l a c e : ℕ) (ws : List Meeting) : Prop :=
  (∀ {ks : List RectangleSchedule.Cell} (reach : Reachable n f.path ks) (pe : ks.Perm f.pending),
      ∃ U : Sweep.Mobile.Update (wires m p b k r), U.cost ≤ e*storage m p b ∧
        ∀ i, U.Maps (E.encode reach ((orderEquiv (grid s) f.path pe).symm i))
          (E.encode f.reach i)) ∧
  (∀ {ks : List RectangleSchedule.Cell} (W : Tile n) (order : ks.Perm (W.cells ++ W.rest))
      (x : P.has false W.rows) (y : P.has true W.cols),
      let A := pairShapes B W x y
      W.meeting A d ∈ ws →
      ReadyMeeting E order A d fit (by omega : b ≤ 2*m) K (le_refl ((m+1)^4))
        l (a*storage m p b) (c*Profile.unit m p b))

variable {E : Maps b R s (wires m p b k r)} {big : M ≤ b} {late : Bool}
  {K : Routine} {l a c e : ℕ} {small : b ≤ m}

def Components (E : Maps b R s (wires m p b k r)) (big : M ≤ b)
    (small : b ≤ m) (late : Bool) (K : Routine) (l a c e : ℕ) : Prop :=
  ∀ z : Tag b R, ∀ h : Complete z.2.2,
    let D := layoutAt big z h
    Ready D.coarse D.label (direction late) (E z) (positionAt late true z)
      D.fit small K l a c e (ledger D late)

set_option maxHeartbeats 800000 in
theorem Components.localWords (C : Components E big small late K l a c e) :
    ∃ U : Tag b R → Circuit (wires m p b k r),
      (∀ z, (U z).length ≤ factor K l a c e * volume m p b) ∧
      (∀ z h, Pointwise E big late m p z h (U z)) := by
  suffices ∀ z : Tag b R, ∃ U : Circuit (wires m p b k r),
      U.length ≤ factor K l a c e * volume m p b ∧ (∀ h, Pointwise E big late m p z h U) by
    choose U length ok using this
    exact ⟨U,length,ok⟩
  intro z
  by_cases h : Complete z.2.2
  · let D := layoutAt big z h
    obtain ⟨finish,data⟩ := C z h
    rw [← route_ledger] at data
    obtain ⟨U,cost,ok⟩ := region (route big late z h) D.label (direction late)
      (E z) (positionAt late false z).reach (positionAt late true z).reach D.fit
      (by omega : b ≤ 2*m) K (le_refl ((m+1)^4)) l (a*storage m p b)
      (c*Profile.unit m p b) (e*storage m p b) finish data
    dsimp [D] at cost ok
    rw [route_ledger] at cost ok
    exact ⟨U,cost.trans (half_total D K l a c e big small p late),fun _ => ok⟩
  · exact ⟨[],Nat.zero_le _,fun h' => (h h').elim⟩

end Fourier.Staircase.Transform
