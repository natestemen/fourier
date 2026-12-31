import Fourier.StaircaseStripCollect

/-!
# Correctness of the complete compact word circuit

The final sum runs over all permutations, including illegal orders
with coefficient zero. It retains the original lower endpoints, hence
no list of intermediate strip shapes is present in the answer.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Tape
open Equiv CliffordT CliffordT.Synthesis Strip FiniteExterior

variable {a : Plan} {h k b r : ℕ} (D : Stock a r) (p : Bits b) (s : Orientation)
  (w : words h a.d) (f : Fin k ↪ Fin h) {z : Fin k → ℕ}

def vector (o : ℕ) (z : Fin k → ℕ) : State (wires a b r h) :=
  ∑ τ : Perm (Fin k), (s.coeff (Lines.labels o z) τ : ℂ) •
    frame D.exhausted p s (write f w (z ∘ τ))

theorem complete (K : Routine) (o : ℕ) (ok : r ≤ a.K) (e : D.lines.Lists z)
    (free : ∀ j, w (f j) = fun _ => false) :
    ideal a b r ok f (frame D p s w) = vector D p s w f o z := by
  induction k generalizing D w with
  | zero =>
    rw [vector,ideal,Fintype.sum_unique,zero_coeff,zero,D.empty e]
    simp
  | succ k ih =>
    rw [vector,divide s e o,ideal,LinearIsometryEquiv.trans_apply,emit D p s w (f 0) (free 0) e K o ok,
      map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,ih (D.drop i) _ (rest f) (e.after i) (after w f free (D.upper i.val)),
      vector,D.end_drop]
    apply congrArg (_ • ·)
    refine Finset.sum_congr rfl fun τ _ => ?_
    rw [collect,e.at_rank]
    rfl

theorem column (K : Routine) (o : ℕ) (ok : r ≤ a.K) (e : D.lines.Lists z)
    (free : ∀ j, w (f j) = fun _ => false) :
    dist (eval (circuit a b r K ok f) (frame D p s w)) (vector D p s w f o z) ≤
      k*tol a.r := by
  have bound := accuracy a b r K ok f (frame D p s w)
  rw [complete D p s w f K o ok e free] at bound
  have norm : ‖frame D p s w‖ = 1 := Digit.ket_norm _ _ _
  rwa [norm,mul_one] at bound

end Fourier.Staircase.Peel.Tape
