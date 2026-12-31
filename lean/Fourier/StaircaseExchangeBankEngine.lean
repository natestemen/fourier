import Fourier.StaircaseExchangeBankGrid
import Fourier.StaircasePortIdle

/-!
# The compact unsigned cell as the processor of the open array

The same numerical word handles the masked rows and both signs.
Only the occupancy and the compact geometry are presented to the
processor. All phase corrections are in its gate count.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Port Budget

variable {m N p r k t j u : ℕ} {small : m ≤ 2*N} {L : Synthesis.Routine}

def compact (small : m ≤ 2*N) (p r : ℕ) (L : Synthesis.Routine) :
    Alphabet (Phase.processor small p r L) where
  empty := Phase.blank _
  blank := rfl
  first S z i := Phase.codeIn (S.corners z) (S.cap_forced z) (S.board z small p r) i
  last S z i := Phase.codeOut (S.corners z) (S.cap_forced z) (S.board z small p r) i
  start S z x := S.compact_input z small p r L x
  finish S z x := S.compact_output z small p r L x

def gateRate (L : Synthesis.Routine) (j u : ℕ) :=
  3*10^38*(L.factor+1)*(8*(j+11))^7 + u

def wireRate (j : ℕ) := 3*10^30*(8*(j+11))^5

theorem processor_cost (poly : r ≤ (N+1)^j) (pos : 0 < m)
    (adapter : k ≤ ambient m*(u*(sizeBits N+p)^7)) :
    (Phase.processor small p r L).word.length + k ≤
      ambient m*(gateRate L j u*(sizeBits N+p)^7) := by
  have g := Phase.length (Sweep.allocation N p r m) L
  apply (Nat.add_le_add (g.trans (Nat.mul_le_mul
    (Nat.mul_le_mul_left _ (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 7))) adapter).trans
  exact le_of_eq (by unfold gateRate;ring)

theorem processor_space (L : Synthesis.Routine) (pos : 0 < m) (small : m ≤ 2*N)
    (poly : r ≤ (N+1)^j) :
    Phase.wires (Sweep.allocation N p r m) ≤ ambient m*(wireRate j*(sizeBits N+p)^5) := by
  apply (Phase.qubits _ L).trans
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left (10^30) (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 5)).trans
  exact le_of_eq (by unfold wireRate;ring)

theorem combined_space {b : ℕ} (L : Synthesis.Routine) (big : M ≤ b) (wide : b ≤ m)
    (small : m ≤ 2*N) (poly : r ≤ (N+1)^j) :
    Phase.wires (Sweep.allocation N p r m) + (t+file m (slots b m) (Primary.steps b m)) ≤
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

end Fourier.Staircase.Exchange.OpenRun
