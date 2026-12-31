import Fourier.StaircaseFourierFitted
import Fourier.StaircaseEndRegion

/-!
# From signed endpoint scans to timed Fourier meetings

Reconcile the endpoint and scheduler wire counts before installing
the meeting. The subtraction below is exact because the scanning
processor contains the whole moving bank. The same extra allowance
works at every cut, on every file, in both orientations.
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
variable {c l u v z : ℕ}

def scanExtra (m p b r c : ℕ) :=
  Profile.EdgeScan.Region.bank m p (slots m) b 4 r c -
  Mobile.MeetingEdge.bank m p (slots m) b 4 0

theorem scanBank (m p b r c : ℕ) :
    Profile.EdgeScan.Region.bank m p (slots m) b 4 r c =
      Mobile.MeetingEdge.bank m p (slots m) b 4 (scanExtra m p b r c) := by
  have h := Profile.EdgeScan.Region.wide m p (slots m) b 4 r c
  unfold scanExtra Mobile.MeetingEdge.bank Mobile.capacity more Profile.width Profile.allowance at *
  omega

theorem scanSpace (F : Factory m p b (scanExtra m p b r c)) :
    payload b m p (scanExtra m p b r c) ≤ r + (36+13*Profile.overheadRate)*b*(sizeBits m+p) +
      (10^32+2*10^23+67406+40000*c)*Budget.scale m p b 4 := by
  have h := Profile.EdgeScan.Region.workspace (t := slots m) F.K (le_refl ((m+1)^4)) F.large p r c
  unfold Profile.EdgeScan.Region.total Profile.EdgeScan.Region.work at h
  rw [scanBank] at h
  exact h

theorem ofBank {j : ℕ} (order : ks.Perm (W.cells ++ W.rest))
    (eq : j = Mobile.MeetingEdge.bank m p (slots m) b 4 k)
    (width : externalBits m p (slots m) b + Chunks.Position.cutBits b +
      Chunks.Position.cutBits b + r ≤ Site.fullSize b j)
    (wide : Mobile.capacity m p (slots m) b 4 0 + (spec W A d fit m p (slots m)).width ≤
      Site.fullSize b j) (fits : externalBits m p (slots m) b ≤ Site.fullSize b j)
    (data : Wide.Boundary W s A d fit F.pos F.large (le_refl ((m+1)^4))
      (format F.small p) (format_valid F.small p) F.ops space wide fits r base per) :
    ∃ I : F.Instrument s order A d fit,
      I.word.length ≤ bill m p b 4 (Adapter.rate 4) base per F.K (W.meeting A d) := by
  subst j
  exact ofBoundary order width data

theorem scanner (F : Factory m p b (scanExtra m p b r c)) (order : ks.Perm (W.cells ++ W.rest))
    (lhs : Words m p (slots m) b (Profile.tagWidth b) u)
    (rhs : Words m p (slots m) b (storeSize b) v)
    (law : Unsigned.Compiler c) {sort : Group.Compiler l} {le : Group.cost l m b ≤ r}
    (data : Profile.EdgeScan.Region.Data W s A d fit F.pos F.large (le_refl ((m+1)^4))
      (format F.small p) (format_valid F.small p) F.ops space sort le c z) :
    ∃ I : F.Instrument s order A d fit,
      I.word.length ≤ bill m p b 4 (Adapter.rate 4)
        (Profile.EdgeScan.Region.fixed m p (slots m) b 4 r z)
        (Profile.EdgeScan.Region.per F.K m p b 4 u v c) F.K (W.meeting A d) :=
  ofBank order (scanBank m p b r c)
    (Profile.EdgeScan.Region.width F.large p (slots m) 4 r c) _ _
    (Profile.EdgeScan.Region.boundary F.K lhs rhs law data)

end Fourier.Staircase.Transform.Timed.Factory
