import Fourier.StaircaseEndOutput
import Fourier.StaircaseEndPairing

/-!
# Streaming endpoints on the compact crossing bank

Both public frontiers use the same coordinate query. A loader is
needed only in the direction from the coordinate array to the cache.
All inverses and all cleanup are included in the gate bound.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Sweep Sweep.Mobile Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

namespace Reserve

variable {n : ℕ} (W : Tile n) (A : W.Shapes) (d : Orientation)

theorem volume_eq {f : Frontier} {cs : List Cell}
    (av : Ready (W.runs A d false) (W.runs A d true) f cs) :
    Store.count (layout W A d) f = (W.meeting A d).letters := by
  obtain ⟨_,_,route⟩ := av
  have sum (c : Bool) : ((List.range (W.runs A d c)).map (W.reserved A d c)).sum =
      (W.side c).size := by
    rw [← List.sum_toFinset _ List.nodup_range,List.toFinset_range,volume]
  rw [Store.count_sum,← (route.perm.map (layout W A d).capacity).sum_eq,initial,List.map_append,
    List.sum_append,RectangleSchedule.rows,RectangleSchedule.cols,List.map_reverse,List.sum_reverse,List.map_map,
    List.map_map]
  exact congrArg₂ (·+·) (sum false) (sum true)

theorem lines_le :
    W.runs A d false + W.runs A d true ≤ (W.meeting A d).letters :=
  Nat.add_le_add (lengths W A d false) (lengths W A d true)

end Reserve
namespace Formats

variable {N p t b n j k u v m h l : ℕ} {s : Orientation} {W : Tile n} {Y : W.place.Exit s}
    {A : W.Shapes} {d : Orientation} {fit : n ≤ b} {large : b ≤ 2*N}
    (C : Formats W Y A d (W.roots Y) fit large p t k)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (I : Install (Profile.width N p b j k m) h (spec W A d fit N p t)) (T : Port.Lists.Format N p t b)

local notation "room" => outside N p t b j k m
local notation "size" => Profile.width N p b j k m
local notation "R" => spec W A d fit N p t
local notation "frontier" => Reserve.count W A d fit (ready_initial _ _)
local notation "lastCut" => Reserve.count W A d fit (Slice.Place.end_ready _ _)

structure Streaming (Y : W.place.Exit s) (I : Install size h R) (T : Port.Lists.Format N p t b)
    (l : ℕ) where
  entry : Stream.Encoder R h l (Site.fullSize b size)
  exit : Stream.Encoder R h l (Site.fullSize b size)
  before : entry.Rebuilds I frontier T (W.bundle Y A d).left
  after : exit.Rebuilds I lastCut T (W.bundle Y A d).left

variable (U : Stream.Query (allocation N p t b) b l) (E : Streaming Y I T l)
    (norm : Port.Lists.Canonical T) (small : (W.meeting A d).cells ≤ bitReserve b)

def stream (norm : Port.Lists.Canonical T) (small : (W.meeting A d).cells ≤ bitReserve b) :
    Pairing Y I T large room (beginError N p t b (W.meeting A d)) (endError N p t b (W.meeting A d)) where
  old := E.entry.readout I (ready_initial _ _) frontier U
      (firstPerm (Y := Y) (A := A) (d := d) (fit := fit)) ++ (C.front m ht K P).gates
  new := E.exit.readout I (Slice.Place.end_ready _ _) lastCut U
      (Reserve.new W Y A d fit) ++ (C.back m ht K Q).gates
  oldForward := by
    intro x
    have good : (R).Fits (W.bundle Y A d) :=
      ⟨(W.packed_le Y A d).trans fit,enough W A d Y⟩
    rw [eval_append,firstPerm,E.entry.convert I (ready_initial _ _) frontier U T large norm good
      (Reserve.degree W Y A d) (show (W.bundle Y A d).sign = (Reserve.layout W A d).sign by
        funext e; cases e <;> rfl) _ E.before]
    exact C.oldForward m ht K P small x
  newForward := by
    intro x
    have good : (R).Fits (W.bundle Y A d) :=
      ⟨(W.packed_le Y A d).trans fit,enough W A d Y⟩
    rw [eval_append,Reserve.new,E.exit.convert I (Slice.Place.end_ready _ _) lastCut U T large norm good
      (Reserve.degree W Y A d) (show (W.bundle Y A d).sign = (Reserve.layout W A d).sign by
        funext e; cases e <;> rfl) _ E.after]
    exact C.newForward m ht K Q x

theorem stream_cost :
    (C.stream ht K P Q I T U E norm small).old.length +
      (C.stream ht K P Q I T U E norm small).new.length ≤
      E.entry.price (W.meeting A d).letters + E.exit.price (W.meeting A d).letters +
        (180*k + 45*carrier N b + (W.meeting A d).letters*(lineRate K j u v*unit N p b)) := by
  simp only [stream,List.length_append]
  rw [add_add_add_comm]
  apply Nat.add_le_add _ (C.gates m ht K P Q)
  apply (Nat.add_le_add (E.entry.readout_cost I (ready_initial _ _) frontier U _)
    (E.exit.readout_cost I (Slice.Place.end_ready _ _) lastCut U _)).trans
  rw [Reserve.volume_eq W A d (ready_initial _ _),Reserve.volume_eq W A d (Slice.Place.end_ready _ _)]

end Formats
end Fourier.Staircase.Profile.EdgeScan
