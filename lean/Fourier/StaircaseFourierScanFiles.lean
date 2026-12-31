import Fourier.StaircaseFourierScanAssembly
import Fourier.StaircaseFourierDispatch

/-!
# Combining the endpoint and crossing costs at every saved file

Both orientations use the same buffer sizes. File-dependent circuits
are kept as lists with checked meeting boundaries. A public schedule
can use these witnesses without reproving their quantum action.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform.Timed.Factory
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {m n b p k q r base per : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)} {F : Factory m p b k}
  {space : (W.meeting A d).cells ≤ bitReserve b}

open Profile.EdgeScan
variable {R : Type} {c l u v z H J : ℕ}
   (F : Factory m p b (scanExtra m p b r c)) (lib : Primitives m p b r c l u v)

def ScanData (s : Orientation) (late : Bool) (y : Tag b R)
    (h : Complete y.2.2) (z : ℕ) : Prop :=
  let D := layoutAt F.big y h
  ∀ (W : Tile y.1.val) (x : D.coarse.has false W.rows) (t : D.coarse.has true W.cols),
    let A := pairShapes D.label W x t
    ∀ used : W.meeting A (direction late) ∈ ledger D late,
      Materials F lib s A (direction late) D.fit (fits_meeting D used) z

def amount (F : Factory m p b k) (H J u v c : ℕ) :=
  meetingRate F.K (fixedRate H J c) (Budget.rate F.K 4 u v c)

theorem file (scratch : r ≤ H*storage m p b) (control : z ≤ J*storage m p b)
    {late : Bool} (y : Tag b R) (h : Complete y.2.2)
    (plug : Tag b R → Bits (payload b m p (scanExtra m p b r c)) ↪ Bits q)
    (pins : Pins _ _ (plug y)) (data : ScanData F lib s late y h z) :
    ∃ U : Circuit q, U.length ≤ F.amount H J u v c * volume m p b ∧
      Checks F s late plug y h U := by
  let D := layoutAt F.big y h
  let f := invoice F.K m p b (Adapter.rate 4) (fixedRate H J c) (Budget.rate F.K 4 u v c)
  have step : ∀ {ks : List RectangleSchedule.Cell} (W : Tile y.1.val)
      (order : ks.Perm (W.cells ++ W.rest)) (x : D.coarse.has false W.rows)
      (t : D.coarse.has true W.cols),
      let A := pairShapes D.label W x t
      W.meeting A (direction late) ∈ (route F.big late y h).ledger D.label (direction late) →
      ∃ I : F.Instrument s order A (direction late) D.fit,
        I.word.length ≤ f (W.meeting A (direction late)) := by
    intro ks W order x t A used
    unfold D at used
    rw [route_ledger] at used
    exact charged F lib order scratch control (data W x t used)
  obtain ⟨U,cost,run⟩ := assemble F D.label (route F.big late y h) pins f step
  refine ⟨U,?_,run⟩
  unfold D at cost
  rw [route_ledger] at cost
  refine cost.trans ?_
  have bound := half_total D F.K (Adapter.rate 4) (fixedRate H J c)
    (Budget.rate F.K 4 u v c) 0 F.big F.small p late
  rw [Nat.zero_mul,Nat.add_zero] at bound
  exact bound

def ListsReady (F : Factory m p b k) (s : Orientation) (late : Bool)
    (plug : Tag b R → Bits (payload b m p k) ↪ Bits q) (rate : ℕ) :=
  ∃ words : Tag b R → Circuit q, (∀ y, (words y).length ≤ rate*volume m p b) ∧
    ∀ y h, Checks F s late plug y h (words y)

theorem files (scratch : r ≤ H*storage m p b) (control : z ≤ J*storage m p b)
    {late : Bool} (plug : Tag b R → Bits (payload b m p (scanExtra m p b r c)) ↪ Bits q)
    (pins : ∀ y, Complete y.2.2 → Pins _ _ (plug y))
    (data : ∀ y : Tag b R, ∀ h, ScanData F lib s late y h z) :
    ListsReady F s late plug (F.amount H J u v c) := by
  suffices ∀ y : Tag b R, ∃ U : Circuit q,
      U.length ≤ F.amount H J u v c * volume m p b ∧ ∀ h, Checks F s late plug y h U by
    choose words cost ok using this
    exact ⟨words,cost,ok⟩
  intro y
  by_cases h : Complete y.2.2
  · obtain ⟨U,cost,ok⟩ := file F lib scratch control y h plug (pins y h) (data y h)
    exact ⟨U,cost,fun _ => ok⟩
  · exact ⟨[],Nat.zero_le _,fun bad => (h bad).elim⟩

end Fourier.Staircase.Transform.Timed.Factory
