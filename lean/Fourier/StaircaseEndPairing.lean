import Fourier.StaircaseEndCost
import Fourier.StaircaseEndBridge

/-!
# The compact cached sweep with streaming endpoint readers

One change of format on each side links the compact cache to the
coordinate array with public reservations. The two circuits use the
same scratch as the profile formatter and crossing machine.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Sweep Sweep.Mobile Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

namespace Reserve

variable {b N p t n m h r q : ℕ} {g H : Geometry} {f : Frontier} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q}
    (I : Install m h R) (T : Port.Lists.Format N p t b)
    (room : Store.count H f ≤ 2*b) (D : Conversion m h R)

def Matches (g : Geometry) (cs : List Cell) :=
  ∀ x : g.Cut f cs, D.Links (cache room R I.script.fit T g.left (code H b x)) (code H b x)

theorem convert (av : Ready r q f cs) (limit : g.rank q ≤ b)
    (le : g.capacity ≤ H.capacity) (sgn : g.sign = H.sign) (small : Store.count g f ≤ 2*b)
    (ok : Matches I T room D g cs) (x : g.Cut f cs → ℂ) :
    eval (applyTo I D (perm le small room cs)) (I.state T x) = recorded b m x := by
  apply applied_state
  intro y
  rw [perm_code,← cache_at av limit room le R I.script.fit T sgn]
  exact ok y

end Reserve
namespace Formats

variable {N p t b n j k u v m h : ℕ} {s : Orientation} {W : Tile n} {Y : W.place.Exit s}
    {A : W.Shapes} {d : Orientation} {fit : n ≤ b} {large : b ≤ 2*N}
    (C : Formats W Y A d (W.roots Y) fit large p t k)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (I : Install (Profile.width N p b j k m) h (spec W A d fit N p t)) (T : Port.Lists.Format N p t b)

local notation "room" => outside N p t b j k m
local notation "size" => Profile.width N p b j k m
local notation "R" => spec W A d fit N p t

structure Boundary (Y : W.place.Exit s) (I : Install size h R)
    (T : Port.Lists.Format N p t b) where
  entry : Reserve.Conversion size h R
  exit : Reserve.Conversion size h R
  before : Reserve.Matches I T (Reserve.count W A d fit (ready_initial _ _))
    entry (W.bundle Y A d) (RectangleSchedule.cells (W.runs A d false) (W.runs A d true))
  after : Reserve.Matches I T (Reserve.count W A d fit (Slice.Place.end_ready _ _))
    exit (W.bundle Y A d) []

def firstPerm := Reserve.perm (Reserve.degree W Y A d) (Factor.bound W Y A d fit)
    (Reserve.count W A d fit (ready_initial _ _))
    (RectangleSchedule.cells (W.runs A d false) (W.runs A d true))

variable (E : Boundary Y I T) (small : (W.meeting A d).cells ≤ bitReserve b)

def pair (small : (W.meeting A d).cells ≤ bitReserve b) :
    Pairing Y I T large room (beginError N p t b (W.meeting A d)) (endError N p t b (W.meeting A d)) where
  old := Reserve.applyTo I E.entry (firstPerm (Y := Y) (A := A) (d := d) (fit := fit)) ++
    (C.front m ht K P).gates
  new := Reserve.applyTo I E.exit (Reserve.new W Y A d fit) ++ (C.back m ht K Q).gates
  oldForward := by
    intro x
    rw [eval_append,firstPerm,Reserve.convert I T _ _ (ready_initial _ _)
      ((W.packed_le Y A d).trans fit) (Reserve.degree W Y A d)
      (show (W.bundle Y A d).sign = (Reserve.layout W A d).sign by
        funext e;cases e <;> rfl) _ E.before]
    exact C.oldForward m ht K P small x
  newForward := by
    intro x
    rw [eval_append,Reserve.new,Reserve.convert I T _ _ (Slice.Place.end_ready _ _)
      ((W.packed_le Y A d).trans fit) (Reserve.degree W Y A d)
      (show (W.bundle Y A d).sign = (Reserve.layout W A d).sign by
        funext e;cases e <;> rfl) _ E.after]
    exact C.newForward m ht K Q x

theorem pair_cost :
    (C.pair ht K P Q I T E small).old.length + (C.pair ht K P Q I T E small).new.length ≤
      E.entry.cost + E.exit.cost + (180*k + 45*carrier N b +
        (W.meeting A d).letters*(lineRate K j u v*unit N p b)) := by
  simp only [pair,List.length_append]
  rw [add_add_add_comm]
  exact Nat.add_le_add (Nat.add_le_add (Reserve.apply_cost _ _ _) (Reserve.apply_cost _ _ _))
    (C.gates m ht K P Q)

end Formats
end Fourier.Staircase.Profile.EdgeScan
