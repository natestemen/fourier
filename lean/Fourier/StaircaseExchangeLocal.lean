import Fourier.StaircaseExchangeWord
import Fourier.StaircaseExchangeCorners
import Fourier.StaircaseCharges

/-!
# Exchange words and the recursion's local charges

The gate count concerns the actual concatenated local words, with
child slots omitted. Space and generation time are charged separately.
Their hypotheses are record and generation budgets for a concrete
layout and word generator. No representation or physical synthesis
hypothesis is needed to compare their sizes with the recursion table.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget

variable {η : Type} {n b m u p g w t r s k : ℕ}

def rates (g w t r s : ℕ) : Rates where
  gates := fullFactor * g
  space := 32 * (w:ℝ)
  time := fullFactor * t
  degree := r
  slotDegree := s
  hg := by unfold fullFactor factor;positivity
  hs := by positivity
  ht := by unfold fullFactor factor;positivity

theorem price {x y a d : ℕ} {f z : ℝ} (h : x ≤ y*(a*d^r)) (hy : (y:ℝ) ≤ f*z) :
    (x:ℝ) ≤ z*((f*a)*(d:ℝ)^r) := by
  have hx : (x:ℝ) ≤ y*((a:ℝ)*(d:ℝ)^r) := by exact_mod_cast h
  apply (hx.trans (mul_le_mul_of_nonneg_right hy (by positivity))).trans_eq
  ring

theorem Program.localCost {o : Program η n b m} (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (positive : 0 < g)
    (a : o.Prices (g*(sizeBits u+p)^7))
    (space : n ≤ records b m*(w*(sizeBits u+p)^6))
    (time : k ≤ units b m*(t*(sizeBits u+p)^r)) :
    LocalCost (rates g w t r s) u p (call b m) o.word.length k n := by
  have hp : 0 < sizeBits u+p := by unfold sizeBits;omega
  have h := unit_bound big wide dense
  exact ⟨price (Program.gates a (show 0 < g*(sizeBits u+p)^7 by positivity)) h, price time h,
    price space (record_bound big wide)⟩

end Fourier.Staircase.Exchange.Budget
