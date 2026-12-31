import Fourier.StaircaseExchangeGrid

/-!
# The ambient square-root charge of each open cell

The rank in the physical allocation is bounded before the precision
polynomial is applied. The tag bank is counted separately.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Staircase.Cauchy Budget

variable {m N t p r k j u : ℕ}

theorem rank_price (pos : 0 < m) :
    (Sweep.allocation N p r m).K ≤ 3*ambient m := by
  have e := Sweep.allocation_capacity (N := N) (p := p) (t := r) pos
  rw [← Real.sqrt_eq_rpow] at e
  have h := e.trans (mul_le_mul_of_nonneg_left (Nat.le_ceil (Real.sqrt m)) (by norm_num))
  exact_mod_cast h

def price (L : Synthesis.Routine) (j u : ℕ) :=
  3*10^36*(L.factor+1)*(8*(j+11))^7 + u

def space (j : ℕ) := 3*10^28*(8*(j+11))^5

abbrev width (N p r m t : ℕ) := capacity N p r m + t

variable {ι : Type} [Fintype ι] {c q : ℕ}
    {small : m ≤ 2*N} {L : Synthesis.Routine}
    {w : Array.Slot → Circuit (width N p r m t)}

def Processor.raw (small : m ≤ 2*N) (p r : ℕ) (L : Synthesis.Routine) :
    Processor m N p r (Deck.qubits (Sweep.allocation N p r m)) where
  word := Deck.word (Sweep.allocation N p r m) L
  engine S := S.physical small p r L
  common S := rfl
  blank := empty (Sweep.allocation N p r m) 1
  unit := (empty_norm (Sweep.allocation N p r m) 1).trans (norm_one)
  idle := by
    have e := empty_error (Sweep.allocation N p r m) L 1
    rw [empty_norm,norm_one,mul_one] at e
    exact e

theorem price_le (poly : r ≤ (N+1)^j) (pos : 0 < m)
    (adapter : k ≤ ambient m*(u*(sizeBits N+p)^7)) :
    (Processor.raw small p r L).word.length + k ≤ ambient m*(price L j u*(sizeBits N+p)^7) := by
  have g := (Deck.resource (Sweep.allocation N p r m) L).2
  apply (Nat.add_le_add (g.trans (Nat.mul_le_mul
    (Nat.mul_le_mul_left _ (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 7))) adapter).trans
  exact le_of_eq (by unfold price;ring)

theorem space_le (pos : 0 < m) (small : m ≤ 2*N) (poly : r ≤ (N+1)^j) :
    width N p r m t ≤ ambient m*(space j*(sizeBits N+p)^5)+t := by
  apply Nat.add_le_add_right
  apply (Deck.qubit_bound (Sweep.allocation N p r m)).trans
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left (10^28) (rank_price pos))
    (Nat.pow_le_pow_left (Sweep.allocation_root small poly) 5)).trans
  exact le_of_eq (by unfold space;ring)

theorem Grid.gates (D : Grid ι c q (Processor.raw small p r L) t k w) (poly : r ≤ (N+1)^j)
    (pos : 0 < m) (adapter : k ≤ ambient m*(u*(sizeBits N+p)^7)) :
    ∀ s ∈ Array.order c q, (w s).length ≤ ambient m*(price L j u*(sizeBits N+p)^7) :=
  fun s hs => (D.cost_each s hs).trans (price_le poly pos adapter)

end Fourier.Staircase.Exchange.OpenRun
