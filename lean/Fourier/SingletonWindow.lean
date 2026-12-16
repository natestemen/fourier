import Fourier.SingletonColumnLocal
import Fourier.GridKernel

/-!
# Physical action of each signed line at a rectangle exit

The slab and line intervals are the subgroups selected by the saved
shapes. At the exit of the scheduled encounter these actions are the
physical skew-word kernels on the two adjacent chains.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Young Strip Contents Contents.Reading Contents.Reading.Bank Layout Carrier.Circuit
open Arbitrary

variable {n k b : ℕ} {a : Frontier} {cs : List RectangleSchedule.Cell} {s : Orientation}

namespace Slots
variable (U : Slots n k) (A : Shape k) (sch : Schedule b) (fit : k ≤ w b)

theorem any_local_carrier (p : Tag b) (axis : Axis) (s : Orientation)
    (av : Reachable n a cs) :
    localAction A (U.anyCarrier axis s av) p =
      (U.localSlot A sch fit p).anyCarrier axis s av := by
  funext g
  simp only [localAction,Slots.anyCarrier,local_perm]

theorem any_line_carrier (p : Tag b) (d : Orientation) (i : ℕ)
    (g : GroupN (Reading.length d (tile A p).val i))
    (axis : Axis) (s : Orientation) (av : Reachable n a cs) :
    localAction A (U.anyCarrier axis s av) p ((Reading.run d (tile A p) i).embed g) =
      (U.lineSlot A sch fit p d i).anyCarrier axis s av g := by
  rw [any_local_carrier U A sch fit]
  simp only [Slots.anyCarrier,lineSlot,sub_perm,Reading.run]
  rfl

end Slots

namespace Chunks.Window
variable (q : Window n b) (c : Bool)

def side := if c then q.task.2 else q.task.1
def key : Key b := (c,(q.side c).name.1)
def orient := if c then (meeting q.task).right.sign else (meeting q.task).left.sign
def height := if c then q.task.1.hi else q.task.2.hi

theorem height_le : q.height c ≤ n := by
  cases c
  · exact q.legal.yr
  · exact q.legal.xr

theorem member : q.side c ∈ partitions q.file c := by
  have h := q.used
  rw [itinerary,visit,List.mem_flatMap] at h
  obtain ⟨y,hy,h⟩ := h
  obtain ⟨x,hx,h⟩ := List.mem_map.mp h
  cases c
  · change q.task.1 ∈ partitions q.file false
    rwa [← h]
  · change q.task.2 ∈ partitions q.file true
    rw [← h];exact hy

def Inside (U : Slots n k) : Prop := (q.side c).lo ≤ U.offset ∧ U.offset + k ≤ (q.side c).hi

variable {q c}
theorem Inside.sub {U : Slots n k} (h : q.Inside c U) (o l : ℕ) (cap : o+l ≤ k) :
    q.Inside c (U.sub o l cap) := by
  obtain ⟨hl,hr⟩ := h
  change (q.side c).lo ≤ U.offset+o ∧ U.offset+o+l ≤ (q.side c).hi
  omega

variable (q c)
def physical (D : BandKernel) (v : q.Target s) : q.Target s :=
  if c then D.columnAct v else D.act v

theorem at_exit (s : Orientation) (U : Slots n k) (h : q.Inside c U)
    (g : GroupN k) (v : q.Target s) :
    U.anyCarrier (axis (q.key c)) s q.finish g v =
      q.physical c (U.rowBand s (q.height_le c) g).kernel v := by
  cases c
  · exact U.chunk_row_upper s g q.legal.yl q.legal.yr q.legal.xr h.2 q.finish v
  · exact U.chunk_column s g q.legal.xr h.1 h.2 q.legal.yr q.finish v

variable (sch : Schedule b) (z : Index (amount n (q.key c))) (r : Fin (count b))

def tag : Tag b := ((q.side c).name.2,r)

def slab := (interval n (q.key c)).localSlot z.1 sch (fit _ _) (q.tag c r)

def lineAt (i : ℕ) :=
  (interval n (q.key c)).lineSlot z.1 sch (fit _ _) (q.tag c r) (q.orient c) i

theorem slab_inside (hz : q.file (q.key c) = some z) :
    q.Inside c (q.slab c sch z r) :=
  Chunks.slab_inside sch q.file c _ (q.member c) z hz r

theorem line_inside (hz : q.file (q.key c) = some z) (i : ℕ) :
    q.Inside c (q.lineAt c sch z r i) :=
  (q.slab_inside c sch z r hz).sub _ _ (Reading.fits (q.orient c) (tile z.1 (q.tag c r)) i)


theorem source_sign (hz : q.file (q.key c) = some z)
    {v : q.Source s} (hv : q.Signed s v) :
    Reading.Signed (actions b s q.reach (q.key c)) z.1 (q.orient c) (q.side c).name.2 v := by
  cases c
  · have h := hv.1
    change q.file (meeting q.task).left.id = some z at hz
    rw [Request.Ready,hz] at h
    exact h
  · have h := hv.2
    change q.file (meeting q.task).right.id = some z at hz
    rw [Request.Ready,hz] at h
    exact h

theorem slab_exit (hz : q.file (q.key c) = some z)
    (g : GroupN (volume z.1 b (q.side c).name.2 r)) (v : q.Target s) :
    localAction z.1 (actions b s q.finish (q.key c)) (q.tag c r) g v =
      q.physical c ((q.slab c sch z r).rowBand s (q.height_le c) g).kernel v := by
  rw [actions,Slots.any_local_carrier _ _ sch (fit _ _)]
  exact q.at_exit c s _ (q.slab_inside c sch z r hz) g v

theorem line_exit (hz : q.file (q.key c) = some z) (i : ℕ)
    (g : GroupN (Reading.length (q.orient c) (tile z.1 (q.tag c r)).val i))
    (v : q.Target s) :
    localAction z.1 (actions b s q.finish (q.key c)) (q.tag c r)
      ((Reading.run (q.orient c) (tile z.1 (q.tag c r)) i).embed g) v =
      q.physical c ((q.lineAt c sch z r i).rowBand s (q.height_le c) g).kernel v := by
  rw [actions,Slots.any_line_carrier _ _ sch (fit _ _)]
  exact q.at_exit c s _ (q.line_inside c sch z r hz i) g v

theorem physical_signed (hz : q.file (q.key c) = some z) (i : ℕ)
    (g : GroupN (Reading.length (q.orient c) (tile z.1 (q.tag c r)).val i))
    {v : q.Source s} (hv : q.Signed s v) :
    q.physical c ((q.lineAt c sch z r i).rowBand s (q.height_le c) g).kernel
      (q.ordinary s v) = ((q.orient c).character g : ℂ) • q.ordinary s v := by
  rw [← q.line_exit c sch z r hz i,localAction]
  have eq := q.natural s (q.key c)
    ((Reading.carrier z.1 b (q.side c).name.2 r).embed
      ((Reading.run (q.orient c) (tile z.1 (q.tag c r)) i).embed g)) v
  simp only [LinearEquiv.coe_coe] at eq
  have he := q.source_sign c z hz hv r i g
  rw [localAction] at he
  exact eq.trans ((congrArg (q.ordinary s) he).trans (map_smul _ _ _))

end Chunks.Window
end Fourier.RectangleSchedule.UnitGrid
