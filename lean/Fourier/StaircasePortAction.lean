import Fourier.StaircasePortTest

/-!
# The Boolean phase of each signed exterior column

The resulting physical scalar differs from the usual sign only by
the same unit scalar at the two ports. The circuit has no access to
the full forced alphabet, the occupied degree, or the permutation
that sorted the mask.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT DiagramWindow Exterior Cauchy Cauchy.Compact Cauchy.Compact.Form Particle Strip

variable {a : FiniteExterior.Plan} {R S : YoungDiagram} {k : ℕ} (c : Compatible R S)
    (v : Bool) (w : (window c).Placement a)

def surfaceIn (P : Basis (WithTop (window c).Y) k) :=
  flat c v w (occupied a (input_cap c w) P)

def surfaceOut (P : Basis (window c).X k) := flat c v w (occupied a w.size P)

theorem eval_in (P : Basis (WithTop (window c).Y) k) :
    sign ((test a false).eval (surfaceIn c v w P)) =
      (-1:ℂ)^fee v k * ∏ j, (-1:ℂ)^feeIn c v k (word P j) := by
  let x := occupied a (input_cap c w) P
  rw [test,surfaceIn,formula_eval (live a) _ _ _ (flat c v w x) _ (increasing a (input_cap c w) P)
    (fun i => mask_at c v w x i)]
  have e : (adjust a false).eval (flat c v w x) = v := orientation _ _ _ _
  rw [e]
  apply congrArg (_ * ·)
  refine Finset.prod_congr rfl fun i _ => ?_
  change sign ((cost a false (slot (input_cap c w) (word P i))).eval (flat c v w x)) *
    sign ((star a (slot (input_cap c w) (word P i))).eval (flat c v w x)) ^ fee v k = _
  rw [cost_in,star_at,individual]

theorem eval_out (P : Basis (window c).X k) :
    sign ((test a true).eval (surfaceOut c v w P)) =
      ∏ j, (-1:ℂ)^feeOut c v (word P j) := by
  let x := occupied a w.size P
  rw [test,surfaceOut,formula_eval (live a) _ _ _ (flat c v w x) _ (increasing a w.size P)
    (fun i => mask_at c v w x i)]
  simp only [adjust,↓reduceIte,eval_lit,fee,Bool.false_eq_true,pow_zero,one_mul,mul_one]
  refine Finset.prod_congr rfl fun i _ => ?_
  change sign ((cost a true (slot w.size (word P i))).eval (flat c v w x)) = _
  rw [cost_out,sign_bit]

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (d : Compatible (orient s R) (orient s S)) (le : Tail.fixed d ≤ h) (U : (window d).Placement a)

theorem input_sign (P : (window d).In h) :
    sign ((test a false).eval (surfaceIn d (vertical s) U (Tail.inSet d le P))) =
      gauge d (vertical s) (residual d h) * Sweep.Marks.phaseIn d (decoration d) le P := by
  rw [eval_in,left_cost,← mul_assoc,gauge_sq,one_mul]

theorem output_sign (Q : (window d).Out h) :
    sign ((test a true).eval (surfaceOut d (vertical s) U (Tail.outSet d le Q))) =
      gauge d (vertical s) (residual d h) * Sweep.Marks.phaseOut d (decoration d) le Q := by
  rw [eval_out,right_cost,← mul_assoc,gauge_sq,one_mul]

end Fourier.Staircase.Port.Phase
