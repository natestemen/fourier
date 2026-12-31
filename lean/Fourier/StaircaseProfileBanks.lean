import Fourier.StaircaseProfileTwin
import Fourier.StaircaseProfilePair

/-!
# Physical signed banks at each incoming tile

Full and unmatched sizes share exactly the same public plan. Their
header and digit strings depend on the packed edge state.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Synthesis Sweep Peel Strip
open RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

variable {N p t b q n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)

def banks : Pair (sizeBits N) (2*b) (W.runs A d) (W.reserved A d) where
  bank c := {
    toSlots := lane W A d fit c
    nonempty := fun i hi => (line_positive _ _ i).mp hi
    cap := by
      intro i _
      apply ((W.reserved_bound A d fit c i).trans large).trans_lt
      rw [sizeBits,pow_add,pow_add]
      have := Layout.ceilLog_cover (N+1)
      omega }
  apart := separate W A d fit

abbrev original := W.degree Y A d

variable (x : W.Packed Y A d)

def short : Bool → ℕ → ℕ
  | true => Inbound.old x
  | false => fun i => (EndSpace.inputRows x (i+1)).card - (EndSpace.inputRows x i).card

include fit in
theorem short_bound (c : Bool) (i : ℕ) (hi : i < W.runs A d c) :
    short W Y A d x c i ≤ W.reserved A d c i := by
  cases c
  · exact (W.old_rows Y A d fit x).active i hi
  · exact (W.old_cols Y A d fit x).active i hi

def prepare (K : Routine) (q p : ℕ) := (banks W A d fit large).pulse (sign d) K q p

variable (K : Routine) (q p : ℕ)

theorem cost :
    (prepare W A d fit large K q p).gates.length ≤
      (W.meeting A d).letters * unitCost K (sizeBits N) p := by
  rw [prepare,Pair.pulse,Pulse.length_then]
  refine (Nat.add_le_add (Lane.cost _ _ _ _ _) (Lane.cost _ _ _ _ _)).trans_eq ?_
  rw [← Nat.add_mul,volume,volume]
  rfl

theorem error :
    (prepare W A d fit large K q p).err = ((W.meeting A d).letters:ℝ) * tol p := by
  rw [prepare,Pair.pulse,Pulse.err_then,Lane.error,Lane.error,volume,volume,
    ← add_mul,← Nat.cast_add]
  rfl

end Fourier.Staircase.Profile.Factor
