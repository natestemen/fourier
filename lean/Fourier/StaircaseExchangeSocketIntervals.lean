import Fourier.StaircaseExchangeSocketRates
import Fourier.StaircasePortExchange

/-!
# Cost of the complete interval-based open walk

The two bank masks, endpoint copy, selector scratch and the public
address array are included. The control label occupying d bits is
retained untouched through the walk.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Intervals
open CliffordT Port Budget Padding Primary

variable {N p r b m d j u : ℕ} (L : Synthesis.Routine)
    (big : M ≤ b) (wide : b ≤ m) (small : m ≤ 2*N) (poly : r ≤ (N+1)^j)

abbrev width (N p r b m d u : ℕ) :=
  Prefix.full m (Sweep.crossingWidth N p r m) (slots b m) (steps b m) d
    (scratchWidth m (Sweep.crossingWidth N p r m) N p u)

include L big wide small poly in
theorem space :
    width N p r b m d u ≤ d+records b m*(Padding.spaceRate u (wireRate j)*(sizeBits N+p)^5) :=
  total_space (u := u) (d := d) big wide small (processor_space (p := p) L ((positive big).trans_le wide) small poly)

variable (D : Port.Array.Data N p r m)
    (J : Arithmetic m (Sweep.crossingWidth N p r m) (slots b m) (steps b m) d
      (scratchWidth m (Sweep.crossingWidth N p r m) N p u))
    (size : J.Small (jobLimit m N p u))

def walk : Circuit (width N p r b m d u) :=
  Array.emit ((J.built (Port.Array.labels small L D) size).board.adapters.program
    (Port.Array.processor small L D)) (Array.order (slots b m) (steps b m))

include big wide poly in
theorem gates :
    (walk L small D J size).length ≤
      10*b*(ambient m*(Padding.gateRate (gateRate L j 0) u (wireRate j)*(sizeBits N+p)^7)) := by
  have pos := (positive big).trans_le wide
  have cost : (Port.Array.processor small L D).word.length ≤
      ambient m*(gateRate L j 0*(sizeBits N+p)^7) := by
    simpa only [Nat.add_zero] using processor_cost (k := 0) (u := 0) (L := L)
      (small := small) D poly pos (Nat.zero_le _)
  apply (Array.emit_length (J.total_gates (Port.Array.labels small L D) size small pos
    (processor_space L pos small poly) cost)).trans
  apply Nat.mul_le_mul_right
  rw [Array.order_length,Nat.mul_assoc]
  exact (Nat.mul_le_mul_left 2 (bits_fit big wide)).trans_eq (by ring)

end Fourier.Staircase.Exchange.OpenRun.Intervals
