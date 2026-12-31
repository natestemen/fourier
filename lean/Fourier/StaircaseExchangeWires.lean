import Fourier.StaircaseExchangeSwitch
import Fourier.StaircaseExchangeIdle
import Fourier.StaircaseExchangeLabel

/-!
# A physical forward and adjoint walk with a blank alternative

The idle port has an explicit bit string. Its preparation takes one
layer of X gates. The same enlarged plan covers ordinary ribbon
exchanges of different degrees and both orders of the two strips.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Exterior.Batch FiniteExterior Staircase.Cauchy

namespace Idle
open Far

variable {a : Plan} {q : ℕ}
    (e : Deck.width a + Cauchy.scratch (Particle.Tagged.guarded a) ≤ q)

def label : Bits (q+Deck.size a) :=
  encoded e (Deck.initial (single a)) (Star.cap (single a)) (Nat.zero_le _) zero

theorem basis : standby e = ket (label e) := encoded_at e _ _ _ zero

def init := Writer.literal (Function.Embedding.refl _) (label e)

theorem cost : (init e).length ≤ q+Deck.size a := Writer.length _ _

theorem start : eval (init e) (ket (fun _ => false)) = standby e := by
  rw [init,Writer.literal_eval,basis]
  apply congrArg ket
  funext i
  have h := fill_apply (Function.Embedding.refl _) (fun _ => false)
    (fun i => false ^^ label e i) i
  change (CliffordT.fill (Function.Embedding.refl _) (fun _ => false)
    (fun i => false ^^ label e i) i) = _
  exact h.trans (Bool.false_xor _)

theorem restore : eval (reverse (init e)) (standby e) = ket (fun _ => false) := by
  rw [eval_reverse,← start,LinearIsometryEquiv.symm_apply_apply]

end Idle

variable {a : Plan} (K : Synthesis.Routine)

theorem higher {p r : ℕ} (h : p ≤ r) : tol r ≤ tol p :=
  one_div_le_one_div_of_le (by positivity)
    (pow_le_pow_right₀ (by norm_num) h)

def signal (a : Plan) : Signal (Deck.physical K (enough a)) (tol a.r) where
  op := Event a
  unit := fun {x y} h => @Far.event_norm a _ (enough a) x y h
  error := fun h => direct_event K h
  placeholder := Idle.standby (enough a)
  normalized := Idle.norm (enough a)
  idle := (Idle.pass (enough a) K).trans (higher (Nat.le_succ a.r))

abbrev dualSize (a : Plan) := bank a + bank a

theorem dual_cost (a : Plan) (t : ℕ) :
    (Signal.machine (Deck.physical K (enough a)) t).length ≤
      2*(10^42*(K.factor+1)*a.K*a.D^7) := by
  rw [Signal.machine_cost]
  exact Nat.mul_le_mul_left _ (Far.resource a K).2

include K in
theorem dual_space (a : Plan) (t : ℕ) :
    dualSize a + t ≤ 2*(10^33*a.K*a.D^5)+t := by
  rw [two_mul]
  have h : bank a ≤ 10^33*a.K*a.D^5 := (Far.resource a K).1
  exact Nat.add_le_add_right (Nat.add_le_add h h) t

end Fourier.Staircase.Exchange.Hardware
