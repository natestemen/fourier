import Fourier.StaircaseMeetingGather

/-!
# Ordinary address compiler with requests independent of the output

The fourth local conversion only needs a list of addresses computed
from the unchanged exterior tag. The two extension words may be in a
superposition when the shared gather is run.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Exchange.OpenRun.Padding.Active Chunks Strip Diagonal

variable {n b N p t u v k : ℕ} {s a : Orientation} {W : Tile n} {boundN : n ≤ b}

structure Requested (W : Tile n) (s a : Orientation) (boundN : n ≤ b) (d u v : ℕ) : Prop where
  firstForward : CanWrite u v (marked W (s := s) Sigma.fst b (early W b))
    (lowBoxes W boundN a d)
  firstBack : CanWrite u v (marked W (s := s) Sigma.fst b (lowBoxes W boundN a d))
    (early W b)
  lastForward : CanWrite u v (marked W (s := s) Sigma.fst b (late W b))
    (highBoxes W boundN a d)
  addresses : RequestJob W s b u v

theorem from_requests (pos : 0 < b) (large : b ≤ 2*N)
    (lib : Library (2*b) ((allocation N p t b).d+1) u)
    (ranks : Ranked (2*b) ((allocation N p t b).d+1) u)
    (fetch : Gather b (allocation N p t b).d u)
    (rows : Library b (sizeBits b) u) (width : Position.cutBits b ≤ u)
    (le : (v+65)*u ≤ k) (S : Requested W s a boundN (allocation N p t b).d u v) :
    Codec W s a N p t b k := by
  have room : b < 2^((allocation N p t b).d+1) := by
    have h : b+b+Nat.sqrt (2*b) < 2^(allocation N p t b).d := Word.room large
    rw [pow_succ]
    omega
  refine from_streams (v := v+2) pos large lib ranks rows width le
    ⟨S.firstForward.weaken (by omega),S.firstBack.weaken (by omega),
      S.lastForward.weaken (by omega),?_⟩
  exact (exit_job boundN pos rows room fetch S.addresses).weaken (by omega)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
