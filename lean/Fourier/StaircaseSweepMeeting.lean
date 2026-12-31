import Fourier.StaircaseSweepCompiled
import Fourier.StaircaseSweepWiden
import Fourier.StaircaseProfileBill

/-!
# A meeting on one bank, with Boolean endpoint programs

All bounds refer to the same gate list. The width includes the shared
workspace for the three endpoint conversions. Erasing the input
profile uses the adjoint of its forward word on the signed image.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT CliffordT.Synthesis Profile Peel Strip Exchange.OpenRun

variable {N p t b m n j k : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}

def reserve (N p b j k m : ℕ) : m ≤ Profile.width N p b j k m :=
  Nat.le_add_left _ _

variable (K : Routine) (ht : t ≤ (N+1)^j)
    (F : Programs W Y A d z fit large p t k)
    {P : Processor b N p t m} {B : Alphabet P}
    (J : Journey (widen (reserve N p b j k m) B) (W.mixed Y A d))

def meeting := compiled K (F.install m ht) J

set_option maxHeartbeats 1400000 in
theorem accuracy {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval (meeting K ht F J)
      (W.oldState Y d fit large (outside N p t b j k m) (W.incoming Y v)))
      (W.newState Y d z fit large (outside N p t b j k m) (W.process Y A d z v)) ≤
        ((((W.meeting A d).letters + (W.meeting A d).cells : ℕ):ℝ) * tol (localBits N p t)) *
          amplitudeNorm (W.incoming Y v) := by
  unfold meeting
  exact forward K (F.install m ht) J ok

theorem budget {u v H L U : ℕ} (left : F.left.Counts u) (right : F.right.Counts v)
    (paid : J.Priced H L) (limit : P.word.length ≤ U) :
    (meeting K ht F J).length ≤
      180*k+33*carrier N b + (W.meeting A d).letters*(lineRate K j u v*unit N p b) +
        (W.meeting A d).cells*(L+U+2*H) := by
  rw [meeting,compiled,List.length_append,List.length_append,reverse_length,add_right_comm]
  exact Nat.add_le_add (F.endpoints ht K left right)
    (J.gates paid ((same_length P _).trans_le limit))

end Fourier.Staircase.Sweep.Mobile
