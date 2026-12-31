import Fourier.StaircaseMeetingDuo

/-!
# Reduction to local matching and ordinary box streams

No content conversion, sector extraction
or reconstruction of the global singleton register occurs among
the four remaining operations on the local cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Exchange.OpenRun.Padding.Active Chunks Strip Diagonal

variable {n b N p t u v k : ℕ} {s a : Orientation} {W : Tile n} {boundN : n ≤ b}

structure Streams (W : Tile n) (s a : Orientation) (boundN : n ≤ b) (d u v : ℕ) : Prop where
  firstForward : CanWrite u v (marked W (s := s) Sigma.fst b (early W b))
    (lowBoxes W boundN a d)
  firstBack : CanWrite u v (marked W (s := s) Sigma.fst b (lowBoxes W boundN a d))
    (early W b)
  lastForward : CanWrite u v (marked W (s := s) Sigma.fst b (late W b))
    (highBoxes W boundN a d)
  lastBack : CanWrite u v (marked W (s := s) Sigma.fst b (highBoxes W boundN a d))
    (late W b)



theorem payload (pos : 0 < b) (large : b ≤ 2*N)
    (lib : Library (2*b) ((allocation N p t b).d+1) u) (ranks : Ranked (2*b) ((allocation N p t b).d+1) u)
    (S : Streams W s a boundN (allocation N p t b).d u v) :
    Payload W s a N p t b u (v+20) := by
  have cap : 2*b < 2^(allocation N p t b).d :=
    (show 2*b ≤ b+b+Nat.sqrt (2*b) by omega).trans_lt (Word.room large)
  have lo : CanWrite u 8 (lowBoxes W (s := s) boundN a (allocation N p t b).d) (lowData W a N p t b) :=
    produce pos cap lib (sign a false) (sign a true) (rowTable W boundN)
      (colTable W boundN) (images W b)
  have hi : CanWrite u 8 (highBoxes W (s := s) boundN a (allocation N p t b).d) (highData W a N p t b) :=
    produce pos cap lib (sign a false) (sign a true) (finalTable W boundN true)
      (finalTable W boundN false) (fun _ => blank (b*sizeBits b))
  have old : CanWrite u 20 (lowData W a N p t b) (lowBoxes W (s := s) boundN a (allocation N p t b).d) :=
    restore pos cap lib ranks (sign a false) (sign a true) (rowTable W boundN)
      (colTable W boundN) (images W b)
  have new : CanWrite u 20 (highData W a N p t b) (highBoxes W (s := s) boundN a (allocation N p t b).d) :=
    restore pos cap lib ranks (sign a false) (sign a true) (finalTable W boundN true)
      (finalTable W boundN false) (fun _ => blank (b*sizeBits b))
  refine ⟨(S.firstForward.follow lo).weaken (by omega),?_,
    (S.lastForward.follow hi).weaken (by omega),?_⟩
  · have keep := CanWrite.refl (u := u) (x := fun z : First W s => tag W z.1 b)
    exact ((old.together keep).follow S.firstBack).weaken (by omega)
  · have keep := CanWrite.refl (u := u) (x := fun z : Last W s => tag W z.1 b)
    exact ((new.together keep).follow S.lastBack).weaken (by omega)

theorem from_streams (pos : 0 < b) (large : b ≤ 2*N)
    (lib : Library (2*b) ((allocation N p t b).d+1) u) (ranks : Ranked (2*b) ((allocation N p t b).d+1) u)
    (rows : Library b (sizeBits b) u) (width : Position.cutBits b ≤ u)
    (le : (v+63)*u ≤ k) (S : Streams W s a boundN (allocation N p t b).d u v) :
    Codec W s a N p t b k :=
  codec pos boundN rows width le (payload pos large lib ranks S)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
