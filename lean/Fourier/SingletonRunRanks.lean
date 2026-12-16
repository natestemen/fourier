import Fourier.SingletonRuns
import Fourier.SliceWord

/-!
# Contracted run capacities on an actual exterior assignment

The physical unit grid may have lost any subset of slots to exterior
matches. Contracting each signed line adds the surviving capacities
between its computed endpoints, leaving the two base diagrams unchanged.
The top ranks agree exactly, including zero-width bands.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Edge Geometry Young Strip Young.Cut.Panel Layout

variable {n b i a k : ℕ} {s : Orientation} (W : Window n b) (c : Bool)
    (Y : W.place.Exit s)

abbrev top := (W.place.active Y).rank W.colsN

theorem balance : W.top Y = rowRank (W.place.active Y) W.rowsN :=
  Slice.balance (W.place.innerEnd Y)

theorem thin (e : Edge) : (W.place.active Y).capacity e ≤ 1 := Nat.sub_le _ _

def legRank : ℕ → ℕ :=
  if c then (W.place.active Y).rank else rowRank (W.place.active Y)

theorem leg_mono : Monotone (W.legRank c Y) := by
  cases c
  · exact rowRank_mono _
  · exact rank_mono _

theorem leg_step (i : ℕ) : W.legRank c Y (i+1) ≤ W.legRank c Y i + 1 := by
  cases c
  · change rowRank _ (i+1) ≤ rowRank _ i + 1
    rw [rowRank];exact Nat.add_le_add_left (W.thin Y _) _
  · change (W.place.active Y).rank (i+1) ≤ (W.place.active Y).rank i + 1
    rw [Geometry.rank];exact Nat.add_le_add_left (W.thin Y _) _

theorem leg_top : W.legRank c Y (W.spanN c) = W.top Y := by
  cases c
  · exact (W.balance Y).symm
  · rfl

theorem leg_le (hi : i ≤ W.spanN c) : W.legRank c Y i ≤ W.top Y :=
  (W.leg_mono c Y hi).trans_eq (W.leg_top c Y)

def runRank (z : W.MemoryAt c) (a : ℕ) := W.legRank c Y (W.runPoint c z a)

theorem run_top (z : W.MemoryAt c) : W.runRank c Y z (W.runs c) = W.top Y := by
  rw [runRank,W.point_last,W.leg_top]

def runSize (z : W.MemoryAt c) (a : ℕ) :=
  W.runRank c Y z (a+1) - W.runRank c Y z a

variable (zR : W.MemoryAt false) (zC : W.MemoryAt true)

def contracted : Geometry where
  left := (W.place.active Y).left
  right := (W.place.active Y).right
  capacity
    | row i => W.runSize false Y zR i
    | col i => W.runSize true Y zC i
  sign
    | row _ => W.orient false
    | col _ => W.orient true

theorem contracted_signs : (W.contracted Y zR zC).Opposite (W.runs false) (W.runs true) :=
  fun _ _ _ _ => W.opposite_axes

variable (sch : Schedule b)
include sch

theorem run_mono (z : W.MemoryAt c) (hz : W.file (W.key c) = some z) :
    Monotone (W.runRank c Y z) :=
  (W.leg_mono c Y).comp (W.point_mono c z sch hz)

theorem contracted_rows (hr : W.file (W.key false) = some zR) (i : ℕ) :
    rowRank (W.contracted Y zR zC) i = W.runRank false Y zR i := by
  induction i with
  | zero => rw [runRank,W.point_zero false zR sch hr];rfl
  | succ i ih =>
    rw [rowRank,ih]
    exact Nat.add_sub_of_le (W.run_mono false Y sch zR hr (Nat.le_succ i))

theorem contracted_cols (hc : W.file (W.key true) = some zC) (i : ℕ) :
    (W.contracted Y zR zC).rank i = W.runRank true Y zC i := by
  induction i with
  | zero => rw [runRank,W.point_zero true zC sch hc];rfl
  | succ i ih =>
    rw [Geometry.rank,ih]
    exact Nat.add_sub_of_le (W.run_mono true Y sch zC hc (Nat.le_succ i))

theorem contracted_top (hc : W.file (W.key true) = some zC) :
    (W.contracted Y zR zC).rank (W.runs true) = (W.place.active Y).rank W.colsN :=
  (W.contracted_cols Y zR zC sch hc _).trans (W.run_top true Y zC)

theorem contracted_balance (hr : W.file (W.key false) = some zR)
    (hc : W.file (W.key true) = some zC) :
    (W.contracted Y zR zC).rank (W.runs true) =
      rowRank (W.contracted Y zR zC) (W.runs false) := by
  rw [W.contracted_top Y zR zC sch hc,W.contracted_rows Y zR zC sch hr,W.run_top]

omit sch in
def survivors (U : Slots n k) (h : W.Inside c U) : Retained k (W.top Y) where
  p t := W.legRank c Y (U.offset - (W.side c).lo + t)
  step t _ := by
    rw [← Nat.add_assoc]
    exact ⟨W.leg_mono c Y (Nat.le_succ _),W.leg_step c Y _⟩
  fit := W.leg_le c Y (by obtain ⟨a,b⟩ := h;unfold spanN;omega)

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
