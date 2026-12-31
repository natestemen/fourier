import Fourier.StaircaseProfileLanes

/-!
# The two tableau factors of each endpoint column

The old chains share the valley root. The new chains use their
respective prescribed prefixes. Only the newly added skew boxes
are written to the physical tapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip
open RectangleSchedule.Geometry RectangleSchedule.Geometry.Inbound

abbrev page (N p t b : ℕ) := Tape.words (2*b) (allocation N p t b).d
def empty (N p t b : ℕ) : page N p t b := fun _ _ => false

variable {N p t b q n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b)

theorem free (c : Bool) : (lane W A d fit c).Clear (empty N p t b) := fun _ _ _ => rfl

def oldInk (N p t : ℕ) (x : W.Packed Y A d) (P : Fill (W.place.active Y).left)
    (S : Fill (W.place.active Y).right) : page N p t b :=
  (lane W A d fit false).final (W.old_rows Y A d fit x) (row_top x)
    ((lane W A d fit true).final (W.old_cols Y A d fit x) (Inbound.final x)
      (empty N p t b) S) P

abbrev bothPeak (y : W.Crossed Y A d) := y.shape (W.runs A d true)

theorem reachPeak (y : W.Crossed Y A d) :
    W.up Y A d y (W.runs A d false) = bothPeak W Y A d y := by
  simp [Tile.up,bothPeak]

def newInk (N p t : ℕ) (y : W.Crossed Y A d) (P S : Fill (bothPeak W Y A d y)) :
    page N p t b :=
  (lane W A d fit false).final (W.new_rows Y A d fit y) (reachPeak W Y A d y)
    ((lane W A d fit true).final (W.new_cols Y A d fit y) rfl (empty N p t b) S) P

def exitWeight (z : (W.place.active Y).Ends) (y : W.Crossed Y A d)
    (P S : Fill (bothPeak W Y A d y)) :=
  (W.bundle Y A d).chainAmp (W.up Y A d y) (W.runs A d false) (singleRoot z.1) P *
    (W.bundle Y A d).byColumn.chainAmp y.shape (W.runs A d true) (singleRoot z.2) S

namespace Layers
variable {W A d} (D : Layers W A d N p t b q) (large : b ≤ 2*N)
    (tag : Bits q) (K : Routine)

def Old (x : W.Packed Y A d) :=
  D.col.Writes large tag (W.old_cols Y A d fit x) ∧
  D.row.Writes large tag (W.old_rows Y A d fit x)

def New (y : W.Crossed Y A d) :=
  D.col.Writes large tag (W.new_cols Y A d fit y) ∧
  D.row.Writes large tag (W.new_rows Y A d fit y)

variable {Y fit large tag}

theorem old_prepare {x : W.Packed Y A d} (ok : D.Old Y fit large tag x) :
    (D.both fit K).exactOp (neutral tag (empty N p t b)) =
      ∑ P, ∑ S, (rowState x (Packet.reference _) P * columnState x (Packet.reference _) S) •
        neutral tag (oldInk W Y A d fit N p t x P S) := by
  rw [both,Pulse.step,Trays.prepare K ok.1 (free W A d fit true)
    (Packet.reference (chain x 0)) rfl (Inbound.final x),map_sum,Finset.sum_comm]
  refine Finset.sum_congr rfl fun S _ => ?_
  have ready := (lane W A d fit true).preserve (W.old_cols Y A d fit x)
    (lane W A d fit false) (separate W A d fit)
    (free (N := N) (p := p) (t := t) W A d fit false) ((Inbound.final x).symm ▸ S)
  rw [map_smul]
  erw [Trays.prepare K ok.2 ready (Packet.reference (chain x 0)) rfl (row_top x),
    Finset.smul_sum]
  refine Finset.sum_congr rfl fun P _ => ?_
  rw [smul_smul,mul_comm (_ : ℂ) _]
  rfl

theorem new_prepare {y : W.Crossed Y A d} (ok : D.New Y fit large tag y)
    (z : (W.place.active Y).Ends) :
    (D.both fit K).exactOp (neutral tag (empty N p t b)) =
      ∑ P, ∑ S, exitWeight W Y A d z y P S • neutral tag (newInk W Y A d fit N p t y P S) := by
  rw [both,Pulse.step,Trays.prepare K ok.1 (free W A d fit true)
    z.2 y.start rfl,map_sum,Finset.sum_comm]
  refine Finset.sum_congr rfl fun S _ => ?_
  have ready := (lane W A d fit true).preserve (W.new_cols Y A d fit y)
    (lane W A d fit false) (separate W A d fit)
    (free (N := N) (p := p) (t := t) W A d fit false) S
  rw [map_smul]
  erw [Trays.prepare K ok.2 ready z.1 (W.up_zero Y A d y) (reachPeak W Y A d y),
    Finset.smul_sum]
  refine Finset.sum_congr rfl fun P _ => ?_
  rw [smul_smul,mul_comm (_ : ℂ) _]
  rfl

end Layers
end Fourier.Staircase.Profile
