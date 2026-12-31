import Fourier.StaircaseStripIdle
import Fourier.StaircaseStripWord

/-!
# A common circuit for every strip fitting in a public number of slots

Unused positions in the selected subsequence stay blank. The error is
charged at the public length even on branches that finish early.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Tape
open CliffordT CliffordT.Synthesis Strip FiniteExterior

variable {a : Plan} {b r h k l : ℕ} (D : Stock a r) (p : Bits b) (s : Orientation)
    (w : words h a.d) (K : Routine) (ok : r ≤ a.K) (safe : D.Safe)

include safe in
theorem idle (K : Routine) (j : Fin h) (free : w j = fun _ => false) :
    unit a b r ok j (frame D.exhausted p s w) = frame D.exhausted p s w := by
  have start := move j D.exhausted p s w (fun _ => false) free
  have unchanged : Function.update w j (fun _ => false) = w := by
    rw [← free,Function.update_eq_self]
  rw [unchanged] at start
  have initial : (block a b r j).move (frame D.exhausted p s w) =
      Pack.clean D.exhausted (header p w) s (fun _ : Fin (plan a).d => false) := start
  rw [unit,Ports.renamed,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    initial,Step.idle D _ _ K ok safe,← initial,LinearIsometryEquiv.symm_apply_apply]

include safe in
theorem exhausted (K : Routine) (f : Fin l ↪ Fin h) (free : ∀ j, w (f j) = fun _ => false) :
    ideal a b r ok f (frame D.exhausted p s w) = frame D.exhausted p s w := by
  induction l with
  | zero => rfl
  | succ l ih =>
    rw [ideal,LinearIsometryEquiv.trans_apply,idle D p s w ok safe K _ (free 0)]
    exact ih _ (fun i => free i.succ)

def take (f : Fin l ↪ Fin h) (le : k ≤ l) : Fin k ↪ Fin h where
  toFun i := f (i.castLE le)
  inj' _ _ e := Fin.castLE_injective le (f.injective e)

include safe in
theorem uniform (K : Routine) (o : ℕ) (f : Fin l ↪ Fin h) (le : k ≤ l)
    {z : Fin k → ℕ} (e : D.lines.Lists z) (free : ∀ j, w (f j) = fun _ => false) :
    ideal a b r ok f (frame D p s w) = vector D p s w (take f le) o z := by
  induction k generalizing D w l with
  | zero =>
    have endAt := exhausted D p s w ok safe K f free
    rw [D.empty e] at endAt
    rw [endAt,vector,Fintype.sum_unique,zero_coeff,zero,D.empty e]
    simp
  | succ k ih =>
    cases l with
    | zero => omega
    | succ l =>
      have smaller : k ≤ l := Nat.le_of_succ_le_succ le
      rw [vector,divide s e o,ideal,LinearIsometryEquiv.trans_apply,
        emit D p s w (f 0) (free 0) e K o ok,map_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [map_smul,ih (D.drop i) _ (D.safe_drop i safe) (rest f) smaller (e.after i)
        (after w f free (D.upper i.val)),vector,D.end_drop]
      apply congrArg (_ • ·)
      refine Finset.sum_congr rfl fun τ _ => ?_
      rw [collect,e.at_rank]
      rfl

end Fourier.Staircase.Peel.Tape
