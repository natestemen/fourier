import Fourier.StaircaseSweepInterface
import Fourier.StaircaseSweepBandCircuit

/-!
# Meeting costs on the common compressed register

The work bound includes the retained geometry record and the entire
spectator tag. The gate allowance for the walk excludes the two
encoders. The bound below adds their actual prices to each cell.
-/

noncomputable section
namespace Fourier.Staircase.Sweep
open CliffordT Cauchy RectangleSchedule RectangleSchedule.Geometry

def tagFactor := 12*(2*M+1)+6

theorem tag_space (b : ℕ) : Site.tagBits b ≤ tagFactor*b*sizeBits b := by
  unfold Site.tagBits RectangleSchedule.UnitGrid.Chunks.Binary.width tagFactor
  apply (Nat.add_le_add_right (store_bound b) _).trans
  exact le_of_eq (by ring)

variable {b N p t j r q : ℕ} {g : Geometry}

def coreBits (N p t b : ℕ) := Deck.qubits (allocation N p t b)

theorem space (small : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Site.fullSize b (coreBits N p t b) ≤
      10^28*(allocation N p t b).K*(8*(j+11))^5*(sizeBits N+p)^5 + tagFactor*b*sizeBits b := by
  apply Nat.add_le_add _ (tag_space b)
  refine (Deck.qubit_bound _).trans ?_
  apply (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (allocation_root small ht) 5)).trans
  exact le_of_eq (by ring)

def allowance (j : ℕ) (K : Synthesis.Routine) := 10^36*(K.factor+1)*(8*(j+11))^7

namespace Wiring
variable {signs : g.Opposite r q} {small : b ≤ 2*N} {K : Synthesis.Routine}
    (D : Wiring signs small p t K)

def Priced (L : ℕ) : Prop := ∀ {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (D.atSite av adj).enter.length + (D.atSite av adj).leave.length ≤ L

theorem bounded {L : ℕ} (h : D.Priced L) (ht : t ≤ (N+1)^j) :
    D.machine.Bounded (L + allowance j K * (allocation N p t b).K * (sizeBits N+p)^7) := by
  intro a f c cs av adj
  refine ((D.atSite av adj).cost small (Site.fits N p t b)).trans_le ?_
  rw [add_right_comm]
  apply Nat.add_le_add (h av adj)
  refine ((Site.mk g r q signs a f c cs av adj D.cap).physical_cost small p t K).trans ?_
  apply (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (allocation_root small ht) 7)).trans
  unfold allowance
  exact le_of_eq (by ring)

theorem budget {L : ℕ} (h : D.Priced L) (ht : t ≤ (N+1)^j) :
    D.machine.executed.length ≤
      r*q*(L + allowance j K * (allocation N p t b).K * (sizeBits N+p)^7) :=
  D.machine.gate_bound (D.bounded h ht)

end Wiring
end Fourier.Staircase.Sweep
