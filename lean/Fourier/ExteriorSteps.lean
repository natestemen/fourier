import Fourier.ExteriorRates

/-!
# Exterior operations in the frame ledger

The intermediate circuit is the physical operation of the arithmetic
hybrid and the ideal operation of the synthesis hybrid. Every promise
required to identify the two is visible on the parent step.
-/

noncomputable section
namespace Fourier.ExteriorSteps

open Hybrid FiniteExterior ExteriorRates

/-- One invocation before assembly into a recursive frame. A physical
hybrid may absorb exact intervening gates into adjacent increments. -/
structure Invocation (E : Type*) [NormedAddCommGroup E] where
  plan : Plan
  clean : List (Step E)
  physical : List (Step E)
  bill : plan.Bill clean physical
  inverse : E → E

variable {E : Type*} [NormedAddCommGroup E]

namespace Invocation
variable (v : Invocation E)

def ready (x : E) :=
  Valid v.clean x ∧ Valid v.physical x ∧ spec v.physical x = run v.clean x

def forwardStep : Step E where
  promise := v.ready
  ideal := spec v.clean
  physical := run v.physical
  physical_zero := run_zero _
  ideal_norm _ h := spec_norm h.1
  tolerance := tol v.plan.r
  nonneg := tol_nonneg _
  accuracy _ h := (v.plan.accuracy v.bill h.1 h.2.1 h.2.2).1

/-- Run the literal adjoint, with the promise restricted to an ideal image. -/
def inverseStep : Step E where
  promise y := v.ready (v.inverse y) ∧ spec v.clean (v.inverse y) = y
  ideal := v.inverse
  physical := (run v.physical).symm
  physical_zero := by
    apply (run v.physical).injective
    rw [IsometryEquiv.apply_symm_apply, run_zero]
  ideal_norm y h := (spec_norm h.1.1).symm.trans (congrArg norm h.2)
  tolerance := tol v.plan.r
  nonneg := tol_nonneg _
  accuracy y h := by
    have hp := (v.plan.accuracy v.bill h.1.1 h.1.2.1 h.1.2.2).2
    have hn := (spec_norm h.1.1).symm.trans (congrArg norm h.2)
    rw [h.2, hn] at hp
    exact hp

end Invocation

def lower (v : Invocation E × Bool) : Step E :=
  if v.2 then v.1.inverseStep else v.1.forwardStep

theorem within {n p r : ℕ} (ops : List (Invocation E × Bool))
    (count : ops.length ≤ r)
    (precision : ∀ v ∈ ops, slotBits n p r ≤ v.1.plan.r) :
    Within n p (ops.map lower) r := by
  refine ⟨ops.map lower, [], ?_, ?_, ?_, by simp⟩
  · rw [List.append_nil]
  · simpa only [List.length_map] using count
  · intro z hz
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hz
    have h : tol v.1.plan.r ≤ tol (slotBits n p r) :=
      one_div_le_one_div_of_le (by positivity)
        (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (precision v hv))
    unfold lower
    split <;> exact h

/-- The two local premises of `Billed.node` for the exterior portion of
a frame. The price function can charge less for any individual word
schedule. Repeated calls keep separate chronological indices. -/
theorem frame_fields {n p r b N count : ℕ} (ops : Fin count → Invocation E × Bool)
    (kind : Kind) (c : Prices) (price : Step E → ℕ)
    (hb : 0 < b) (hN : N ≤ 2*n) (hr : r ≤ b^10) (hlen : count ≤ r)
    (prec : ∀ i, slotBits n p r ≤ (ops i).1.plan.r)
    (enc : ∀ i, Encoding n p r (ops i).1.plan)
    (hg : ∀ i, price (lower (ops i)) ≤ c.gates (ops i).1.plan)
    {A : ℝ} (hA : 0 ≤ A)
    (vol : Volume b N (A * layoutFactor b) Finset.univ (fun i => (ops i).1.plan)) :
    Local n p (A * c.G * 8^7) (A * c.M * 8^6) ⟨kind,b⟩ N r
      (cost price ((List.ofFn ops).map lower))
      (Finset.univ.sup (fun i => c.live (ops i).1.plan)) ∧
    Within n p ((List.ofFn ops).map lower) r := by
  constructor
  · have h := vol.localBill c kind hb hN hr (fun i _ => enc i) hA le_rfl
    refine ⟨h.positive, h.area, h.slots, ?_, h.live⟩
    apply le_trans _ h.gates
    apply Nat.cast_le.mpr
    rw [cost, List.map_ofFn, List.map_ofFn, List.sum_ofFn]
    exact Finset.sum_le_sum (fun i _ => hg i)
  · refine within _ (by simpa only [List.length_ofFn] using hlen) ?_
    intro v hv
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hv
    exact prec i

end Fourier.ExteriorSteps
