import Fourier.StaircaseSweepAdapters

/-!
# A common reserve for the two packed sweeps

Only the slots of the current meeting need to be live. The exterior
ordinary assignment can remain in the singleton encoding throughout.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Strip CliffordT

def bitReserve (b : ℕ) := 12 * (2*M+1) * b
def storeSize (b : ℕ) := Store.wires b (bitReserve b)

variable {n b : ℕ} {s : Orientation}

theorem store_bound (b : ℕ) :
    storeSize b ≤ (12*(2*M+1)+4)*b*sizeBits b := by
  have p : 0 < sizeBits b := Nat.add_pos_left (by decide) _
  rw [storeSize,Store.wire_count,bitReserve,Nat.add_mul,Nat.add_mul]
  exact Nat.add_le_add_right (Nat.le_mul_of_pos_right _ p) _

namespace Layout
variable (D : Layout n b)

theorem individual {z : Meeting} (hz : z ∈ D.ledger) : z.cells ≤ bitReserve b := by
  apply le_trans _ D.cell_bound
  have one (xs : List Meeting) (h : z ∈ xs) : z.cells ≤ (xs.map Meeting.cells).sum := by
    induction xs with
    | nil => contradiction
    | cons x xs ih =>
      rw [List.map_cons,List.sum_cons]
      rcases List.mem_cons.mp h with rfl|h
      · exact Nat.le_add_right _ _
      · exact (ih h).trans (Nat.le_add_left _ _)
  exact one _ hz

variable (W : Tile n) (A : W.Shapes) (d : Orientation)
    (used : W.meeting A d ∈ D.ledger)
    {a : Frontier} {cs : List Cell} (av : Ready (W.runs A d false) (W.runs A d true) a cs)

include used av in
theorem fits : cs.length ≤ bitReserve b := by
  obtain ⟨done,h,_⟩ := av
  have l := congrArg List.length h
  rw [List.length_append,cell_count] at l
  exact (Nat.le_add_left _ _).trans (l.symm.trans_le (D.individual used))

def tape (Y : W.place.Exit s) (used : W.meeting A d ∈ D.ledger)
    (av : Ready (W.runs A d false) (W.runs A d true) a cs) :
    (W.bundle Y A d).Cut a cs ↪ Bits (storeSize b) where
  toFun := Store.code b (bitReserve b)
  inj' := Store.injective av ((W.packed_le Y A d).trans D.fit)
    (W.bundle_balance Y A d) (D.fits W A d used av)

def oldTape (Y : W.place.Exit s) (h : W.meeting A d ∈ D.ledger) :
    W.Packed Y A d ↪ Bits (storeSize b) :=
  D.tape W A d Y h (ready_initial _ _)

def newTape (Y : W.place.Exit s) (h : W.meeting A d ∈ D.ledger) :
    W.Crossed Y A d ↪ Bits (storeSize b) :=
  D.tape W A d Y h (Slice.Place.end_ready _ _)

end Layout
end Fourier.Staircase.Sweep
