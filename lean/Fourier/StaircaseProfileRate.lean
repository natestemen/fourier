import Fourier.StaircaseProfileAssembly

/-!
# Joint gate and precision budget for one tile

The permutation and strip resources have the same sixth power of the
public precision parameter. The linear charges for reversible layout
work are separated explicitly from the cost of the crossing machine.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip

variable {N p t b m n j : ℕ} {s : Orientation} (K : Routine)

def unit (N p b : ℕ) := (Nat.sqrt (2*b)+1)*(sizeBits N+p)^6

def unitRate (j : ℕ) :=
  (1011000+K.slotCoefficient)*Public.scale j^6 + 2 + Public.rate K j

theorem charged (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    charge K N p t b ≤ unitRate K j * unit N p b := by
  let u := unit N p b
  have pos : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have pos' : 1 ≤ (sizeBits N+p)^6 := by change 0 < _; positivity
  have le : (sizeBits N+p)^6 ≤ u := Nat.le_mul_of_pos_left _ (Nat.succ_pos _)
  have step : Step.cost (allocation N p t b) K ≤ Public.rate K j * u :=
    (Public.letter K size ht).trans_eq (Nat.mul_assoc ..)
  have fac := Nat.pow_le_pow_left (precision (p := p) (b := b) ht) 6
  rw [mul_pow] at fac
  rw [charge,unitRate,Nat.add_mul,Nat.add_mul,Factor.unitCost]
  refine Nat.add_le_add (Nat.add_le_add ?_ (Nat.le_mul_of_pos_right _ (pos'.trans le))) step
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ (fac.trans (Nat.mul_le_mul_left _ le))

variable {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {z : (W.place.active Y).Ends} {fit : n ≤ b} {large : b ≤ 2*N}
    {ports : Particle.Tagged.data (allocation N p t b) ≤ m}
    {room : externalBits N p t b ≤ Site.fullSize b m}
    (D : Old W Y A d fit large room) (E : New W Y A d z fit large room)
    (C : Machine (W.mixed Y A d) large ports)

theorem price {k l L : ℕ} (ht : t ≤ (N+1)^j)
    (oldPaid : D.layout.Priced (k*unit N p b)) (newPaid : E.layout.Priced (l*unit N p b))
    (machinePaid : C.Bounded L) :
    (assemble K D E C).gates.length ≤ adapters D E + (W.meeting A d).cells * L +
      (W.meeting A d).letters * ((k + l + 2 * unitRate K j) * unit N p b) := by
  apply (gates K D E C oldPaid newPaid machinePaid).trans
  apply Nat.add_le_add_left
  apply Nat.mul_le_mul_left
  rw [Nat.add_mul,Nat.add_mul,Nat.mul_assoc]
  exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (charged K large ht)) _

theorem slot_rate (N p t letters cells : ℕ) :
    (4*(letters:ℝ) + cells) * (1 / 2^(localBits N p t+sizeBits N)) ≤
      ((letters + cells : ℕ):ℝ) * tol (localBits N p t) := by
  have four : (4:ℝ) ≤ 2^sizeBits N := by
    exact le_trans (le_of_eq (by norm_num : (4:ℝ) = 2^2))
      (pow_le_pow_right₀ (by norm_num) (Nat.le_add_right _ _ : 2 ≤ sizeBits N))
  rw [Nat.cast_add]
  change _ * (1/2^(localBits N p t+sizeBits N)) ≤ _ * (1 / 2 ^ localBits N p t)
  rw [pow_add,mul_one_div,mul_one_div,div_le_div_iff₀ (by positivity) (by positivity)]
  have pos := Nat.cast_nonneg (α := ℝ) cells
  apply le_trans _ (mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left four (by positivity : (0:ℝ) ≤ 2^localBits N p t)) (by positivity))
  linarith only [mul_nonneg pos (by positivity : (0:ℝ) ≤ 2^localBits N p t)]

theorem precision_slots {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval (assemble K D E C).gates (W.oldState Y d fit large room (W.incoming Y v)))
      (W.newState Y d z fit large room (W.process Y A d z v)) ≤
        ((((W.meeting A d).letters + (W.meeting A d).cells : ℕ):ℝ) * tol (localBits N p t)) *
          amplitudeNorm (W.incoming Y v) := by
  apply (close K D E C ok).trans
  exact mul_le_mul_of_nonneg_right (slot_rate N p t _ _) (Real.sqrt_nonneg _)

end Fourier.Staircase.Profile
