import Fourier.StaircaseSweepJourney
import Fourier.StaircaseProfileAdapter

/-!
# The profile and crossing words on one physical tape

All remaining site-specific data are Boolean programs, addresses,
and equations on basis strings. The middle sweep stores one vertex,
returns it to the public endpoint, and charges the exact edge travel.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT CliffordT.Synthesis Profile Strip Exchange.OpenRun

variable {N p t b m n : ℕ} {s : Orientation}
    {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}
    {room : externalBits N p t b ≤ Site.fullSize b m}
    (K : Routine) (D : Adapter W Y A d z fit large room)
    {P : Processor b N p t m} {B : Alphabet P} (J : Journey B (W.mixed Y A d))

def compiled : Circuit (Site.fullSize b m) :=
  reverse (D.old.pulse K).gates ++ J.grid.executed ++ (D.new.pulse K).gates

set_option maxHeartbeats 1600000 in
theorem forward {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval (compiled K D J) (W.oldState Y d fit large room (W.incoming Y v)))
      (W.newState Y d z fit large room (W.process Y A d z v)) ≤
        ((((W.meeting A d).letters + (W.meeting A d).cells : ℕ):ℝ) * tol (localBits N p t)) *
          amplitudeNorm (W.incoming Y v) := by
  have h := Tile.Assembly.through (W := W) (A := A) (Y := Y) (d := d) (z := z)
    (fit := fit) (large := large) (room := room)
    (D.old.pulse K).gates J.grid.executed (D.new.pulse K).gates
    (D.old.forward K J.room) J.rectangle (D.new.forward K) ok
  apply h.trans
  apply mul_le_mul_of_nonneg_right _ (Real.sqrt_nonneg _)
  exact le_trans (le_of_eq (by change _ = _ * tol (allocation N p t b).r; ring))
    (slot_rate N p t (W.meeting A d).letters (W.meeting A d).cells)

theorem price {k l H L U j : ℕ} (ht : t ≤ (N+1)^j)
    (oldPaid : D.left.Price (k*unit N p b)) (newPaid : D.right.Price (l*unit N p b))
    (paid : J.Priced H L) (limit : P.word.length ≤ U) :
    (compiled K D J).length ≤ D.cost + Adapter.overhead N b +
      (W.meeting A d).cells * (L+U+2*H) +
      (W.meeting A d).letters * (303*(sizeBits N+2) + (k+l+2*unitRate K j)*unit N p b) := by
  rw [compiled,List.length_append,List.length_append,reverse_length]
  refine (Nat.add_le_add (Nat.add_le_add (D.old.cost K (D.left.paid oldPaid)) (J.gates paid limit))
    (D.new.cost K (D.right.paid newPaid))).trans ?_
  have rate := Profile.charged (p := p) K large ht
  have e := Nat.mul_le_mul_left (2*(W.meeting A d).letters) rate
  have overhead := D.charge
  unfold Profile.charge at e
  unfold Profile.adapters at overhead
  change _ + (W.meeting A d).cells * (L+U+2*H) + _ ≤ _
  linarith only [e,overhead]

end Fourier.Staircase.Sweep.Mobile
