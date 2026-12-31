import Fourier.StaircaseExchangeWidth

/-!
# Precision and resource allowance for an ordinary cell

A quarter of the error may be used by each port encoder. The other
half covers both physical walks, even on a masked branch. These bounds
include both geometry records, the extra pole, the spectator wires
and the two direction banks.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Primary Staircase.Cauchy

variable {N p r b m j t u : ℕ}

theorem plan_capacity (big : M ≤ b) (wide : b ≤ m) :
    (plan N p r b m).K ≤ 4*cutWidth b m := by
  have := cut_positive big wide
  simp only [plan]
  omega

theorem plan_depth (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (cap : b ≤ N) (poly : r ≤ (N+1)^j) :
    (plan N p r b m).D ≤ 6*(j+11)*(sizeBits N+p) := by
  have bits : FiniteExterior.width (plan N p r b m).K ≤ sizeBits N := by
    apply Fourier.Layout.ceilLog_le_iff.mpr
    have fit := (cut_fit big wide dense).trans cap
    rw [sizeBits,pow_add]
    have := Fourier.Layout.ceilLog_cover (N+1)
    simp only [plan]
    omega
  have w := localBits_le (p := p) poly
  rw [Nat.mul_assoc]
  simp only [FiniteExterior.Plan.D,plan,sizeBits] at *
  omega

theorem quarters (δ : ℝ) (h : δ ≤ tol (plan N p r b m).r) :
    δ + (tol (plan N p r b m).r + tol (plan N p r b m).r) + δ ≤ tol (localBits N p r) := by
  have total : 4*tol (plan N p r b m).r = tol (localBits N p r) := by
    simp only [plan,tol,pow_add]
    ring
  linarith only [total,h]

def ordinaryPrice (L : Synthesis.Routine) (j u : ℕ) :=
  u+8*10^42*(L.factor+1)*(6*(j+11))^7

def ordinarySpace (j : ℕ) :=
  8*10^33*(6*(j+11))^5

variable (L : Synthesis.Routine) (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (cap : b ≤ N) (poly : r ≤ (N+1)^j)

include big wide dense cap poly in
theorem ordinary_gates (before after : Circuit (dualSize (plan N p r b m)+t))
    (ports : before.length+after.length ≤ cutWidth b m*(u*(sizeBits N+p)^7)) :
    (framed t (Signal.double (Deck.physical L (enough (plan N p r b m)))) before after).length ≤
      cutWidth b m*(ordinaryPrice L j u*(sizeBits N+p)^7) := by
  apply (Meeting.cost L before after).trans
  rw [add_right_comm]
  have K := plan_capacity (N := N) (p := p) (r := r) big wide
  have D := plan_depth (p := p) big wide dense cap poly
  apply (Nat.add_le_add ports (Nat.mul_le_mul_left 2 (Nat.mul_le_mul
    (Nat.mul_le_mul_left (10^42*(L.factor+1)) K) (Nat.pow_le_pow_left D 7)))).trans
  exact le_of_eq (by unfold ordinaryPrice;ring)

include L big wide dense cap poly in
theorem ordinary_qubits :
    dualSize (plan N p r b m)+t ≤
      cutWidth b m*(ordinarySpace j*(sizeBits N+p)^5)+t := by
  apply (dual_space L _ _).trans
  apply Nat.add_le_add_right
  have K := plan_capacity (N := N) (p := p) (r := r) big wide
  have D := plan_depth (p := p) big wide dense cap poly
  apply (Nat.mul_le_mul_left 2 (Nat.mul_le_mul (Nat.mul_le_mul_left (10^33) K)
    (Nat.pow_le_pow_left D 5))).trans
  exact le_of_eq (by unfold ordinarySpace;ring)

end Fourier.Staircase.Exchange.Hardware
