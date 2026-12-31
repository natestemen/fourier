import Fourier.StaircaseStripLoad
import Fourier.StaircaseStripShift

/-!
# Complete one-letter circuit for a compact signed strip

One fixed word computes the unsorted charges, prepares the dictionary,
samples and signs the next coordinate, erases both forms of the table,
and decrements the appropriate upper endpoint. The ideal extension is
unitary on the same physical space. Error is global on that space.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Step
open CliffordT CliffordT.Synthesis CliffordT.Rotation Strip FiniteExterior

variable (a : Plan) (b r : ℕ) (ok : r ≤ a.K) (K : Routine)

theorem room (ok : r ≤ a.K) : Shift.room r a.d (Sample.work a) := by
  apply le_trans _ (Sample.available a)
  have e := Nat.mul_le_mul_right (a.d+1) ok
  have h := Nat.le_mul_of_pos_left (a.d+1) a.positive
  have p := a.positive
  unfold Delta.size Test.endAt Delta.stage
  linarith only [h,e,p,Nat.zero_le (a.K*(a.d+1))]

def adjust (ok : r ≤ a.K) : Circuit (Signed.wires a b r) :=
  Shift.circuit (Device.extent a) b r a.d (room a r ok)

def sample :=
  Pack.loader a b r ++ Signed.circuit a b r K ++ reverse (Pack.loader a b r)

def reference : Unitary (Signed.wires a b r) :=
  let U := eval (Pack.loader a b r)
  (U.trans (Signed.ideal a b r)).trans U.symm

def circuit (ok : r ≤ a.K) := sample a b r K ++ adjust a b r ok

def ideal (ok : r ≤ a.K) := (reference a b r).trans (eval (adjust a b r ok))

theorem conjugate {n : ℕ} {g : Circuit n} {U : Unitary n} {e : ℝ}
    (f : Circuit n) (h : Switch.Close g U e) :
    Switch.Close (f ++ g ++ reverse f) (((eval f).trans U).trans (eval f).symm) e := by
  intro ψ
  rw [eval_append,eval_append,eval_reverse,LinearIsometryEquiv.trans_apply,
    LinearIsometryEquiv.trans_apply,(eval f).symm.isometry.dist_eq,← (eval f).norm_map ψ]
  exact h _

theorem close (ok : r ≤ a.K) :
    Switch.Close (circuit a b r K ok) (ideal a b r ok) (tol a.r) :=
  Signed.after (adjust a b r ok)
    (conjugate (Pack.loader a b r) (Signed.close a b r K)) le_rfl

variable {a b r} (D : Stock a r) (p : Bits b) (s : Orientation)
    {k : ℕ} {w : Fin (k+1) → ℕ} (z : D.lines.Lists w)

theorem erase (v : Bits (plan a).d) :
    (eval (Pack.loader a b r)).symm (Signed.live D p s v) = Pack.clean D p s v := by
  rw [← Pack.load,(eval (Pack.loader a b r)).symm_apply_apply]

theorem transition (ok : r ≤ a.K) (i : D.lines.Active) :
    eval (adjust a b r ok) (Pack.clean D p s (D.upper i.val)) =
      Pack.clean (D.drop i) p s (D.upper i.val) :=
  Shift.apply (Device.extent a) D p s i (room a r ok)

theorem emit (K : Routine) (o : ℕ) (ok : r ≤ a.K) :
    ideal a b r ok (Pack.clean D p s (fun _ => false)) =
      ∑ i : D.lines.Active, (coefficient s (Lines.labels o w) (z.rank i) : ℂ) •
        Pack.clean (D.drop i) p s (D.upper i.val) := by
  rw [ideal,reference,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    LinearIsometryEquiv.trans_apply,Pack.load,Signed.emit D p s z K o,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,erase,map_smul,transition D p s ok i]

end Fourier.Staircase.Peel.Step
