import Fourier.StaircasePortProcessor
import Fourier.StaircaseExchangeBankEngine

/-!
# Exchange rates with the profile-computing word

Count both preparation and erasure of the geometry, all auxiliary
registers and the bank of moving records on the same register.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Intervals
open CliffordT Port Budget

variable {m N p r k t j u : ℕ} {small : m ≤ 2*N} {L : Synthesis.Routine}
    (D : Port.Array.Data N p r m)

def gateRate (L : Synthesis.Routine) (j u : ℕ) :=
  3*10^39*(L.factor+1)*(8*(j+11))^7 + u

def wireRate (j : ℕ) := 3*10^31*(8*(j+11))^5

theorem processor_cost (poly : r ≤ (N+1)^j) (pos : 0 < m)
    (adapter : k ≤ ambient m*(u*(sizeBits N+p)^7)) :
    (Port.Array.processor small L D).word.length + k ≤
      ambient m*(gateRate L j u*(sizeBits N+p)^7) := by
  have g := Cross.length (Sweep.allocation N p r m) (2*m) (Sweep.depth N p r m) L
  apply (Nat.add_le_add (g.trans (Nat.mul_le_mul
    (Nat.mul_le_mul_left _ (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 7))) adapter).trans
  exact le_of_eq (by unfold gateRate;ring)

theorem processor_space (L : Synthesis.Routine) (pos : 0 < m) (small : m ≤ 2*N)
    (poly : r ≤ (N+1)^j) :
    Sweep.crossingWidth N p r m ≤ ambient m*(wireRate j*(sizeBits N+p)^5) := by
  apply (Cross.qubits _ (2*m) (Sweep.depth N p r m) L).trans
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left (10^31) (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 5)).trans
  exact le_of_eq (by unfold wireRate;ring)

theorem combined_space {b : ℕ} (L : Synthesis.Routine) (big : M ≤ b) (wide : b ≤ m)
    (small : m ≤ 2*N) (poly : r ≤ (N+1)^j) :
    Sweep.crossingWidth N p r m + (t+file m (slots b m) (Primary.steps b m)) ≤
      t+records b m*((wireRate j+44)*(sizeBits N+p)^5) := by
  have p1 : 1 ≤ Primary.steps b m := by
    have e : (1:ℝ) ≤ Primary.steps b m := (l_one big wide).trans (Nat.le_ceil _)
    exact_mod_cast e
  have am : ambient m ≤ records b m :=
    (Nat.le_mul_of_pos_left _ p1).trans (by unfold records;omega)
  have b5 : sizeBits N ≤ (sizeBits N+p)^5 := (Nat.le_add_right _ _).trans
    (Nat.le_self_pow (by decide) _)
  apply (Nat.add_le_add ((processor_space L ((positive big).trans_le wide) small poly).trans
    (Nat.mul_le_mul_right _ am)) (Nat.add_le_add_left ((file_bound big wide small).trans
      (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ b5))) t)).trans
  exact le_of_eq (by ring)

end Fourier.Staircase.Exchange.OpenRun.Intervals
