import Fourier.StaircaseActiveCompiler
import Fourier.StaircaseActiveFromRuns

/-!
# Rates of the compiled crossing

The Boolean processor custom to the exchange is fully charged here.
The coefficient `u` below measures the cost of *one* generic operation
on arrays of at most six times the ambient square-root bound.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget Sweep Port CliffordT Primary

variable {m N p r j b u d : ℕ} (K : Synthesis.Routine) (small : m ≤ 2*N)
    (pos : 0 < m) (poly : r ≤ (N+1)^j) (big : M ≤ b) (wide : b ≤ m)

def kernelGate (K : Synthesis.Routine) (j : ℕ) := 3*10^40*(K.factor+1)*(8*(j+11))^7

def kernelWire (j : ℕ) := 3*10^32*(8*(j+11))^5

include pos poly in
theorem processor_cost (F : Lists.Format N p r m) :
    (Lists.processor small K F).word.length ≤
      ambient m*(kernelGate K j*(sizeBits N+p)^7) := by
  apply (Lists.gates small K F).trans
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left _ (rank_price pos))
    (Nat.pow_le_pow_left (allocation_root small poly) 7)).trans
  exact le_of_eq (by unfold kernelGate;ring)

include K pos small poly in
theorem processor_space :
    Lists.count N p r m ≤ ambient m*(kernelWire j*(sizeBits N+p)^5) := by
  apply (Lists.qubits _ (2*m) (depth N p r m) K).trans
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left (10^32) (rank_price pos))
    (Nat.pow_le_pow_left (allocation_root small poly) 5)).trans
  exact le_of_eq (by unfold kernelWire;ring)

abbrev Ops (N p r m u : ℕ) :=
  Library (6*ambient m) (allocation N p r m).d (jobLimit m N p u)

def format (small : m ≤ 2*N) (p r : ℕ) := (Lists.canonical small p r).choose

theorem normal : Lists.Canonical (format small p r) := (Lists.canonical small p r).choose_spec

variable (ops : Ops N p r m u)

def adapter := compiler pos small (format small p r) (normal small) ops

theorem budget : (adapter small pos ops).price ≤ jobLimit m N p (35988*u) := by
  apply (cost pos small (format small p r) (normal small) ops).trans
  exact le_of_eq (by unfold jobLimit;ring)

abbrev scratch (N p r m u : ℕ) := scratchWidth m (Lists.count N p r m) N p (35988*u)

abbrev width (N p r b m d u : ℕ) :=
  Prefix.full m (Lists.count N p r m) (Exchange.slots b m) (steps b m) (d+1) (scratch N p r m u)

include K big wide small poly in
theorem space :
    width N p r b m d u ≤
      d+1+records b m*(Padding.spaceRate (35988*u) (kernelWire j)*(sizeBits N+p)^5) :=
  total_space (u := 35988*u) (d := d+1) big wide small
    (processor_space (p := p) K small ((positive big).trans_le wide) poly)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
