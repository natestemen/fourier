import Fourier.FmmBinBit

/-!
# The expression for an actual dyadic box

The non-moment inputs are the low coordinate slice and the top bit of
its odd extension. Both are wire projections. The sign of the center
is public. The generated expression has no division before its single
final fixed-point rounding.
-/

namespace Fourier.Fmm.Integer.Expression
open FiniteExterior CliffordT.Boolean.Arithmetic.RingTape

inductive Field where
  | low | pivot | moment (r : ℕ)

variable {d : ℕ} (b : Band d)

def c : Term Field :=
  .add (.lit ((2*b.offset-1)*b.scale+1)) (.mul (.lit 2) (.var .low))

def extra : Term Field :=
  if b.1.val = 0 then .lit 1 else
  if b.offset = 2 then .var .pivot else
  if b.offset = -2 then .sub (.lit 1) (.var .pivot) else .lit 1

def binOffset := Term.add (.lit b.1.val) (extra b)
def absCenter := Term.mul (.lit b.centerSign) (c b)
def scaleBin := Term.mul (.lit (2*b.scale)) (.add (.lit 1) (extra b))
def lowRatio := Term.sub (absCenter b) (scaleBin b)
def highRatio := Term.add (absCenter b) (scaleBin b)
def moment (i : ℕ) : Term Field := .var (.moment i)

def formula (p : ℕ) := seriesTerm p (binOffset b) (lowRatio b) (highRatio b)
  (c b) b.centerSign moment

def division (p : ℕ) := shifted p (formula b p)

def labels (p z : ℕ) (M : ℕ → ℤ) : Field → ℤ
  | .low => (z % b.scale:ℕ)
  | .pivot => b.pivot z
  | .moment i => if i ≤ p then M i else 0

variable (p z : ℕ) (M : ℕ → ℤ)

theorem c_eval : (c b).eval (labels b p z M) = b.center z := by
  rw [c,Term.eval_add,Term.eval_mul,Term.eval,Term.eval,Term.eval,labels,Band.center,
    Band.localOffset]
  ring

theorem extra_eval : (extra b).eval (labels b p z M) = b.extra z := by
  have h := b.pivot_le z
  unfold extra Band.extra
  split_ifs <;> simp [Term.sub,Term.eval,Op.eval,labels]
  omega

theorem abs_eval : (absCenter b).eval (labels b p z M) = |b.center z| := by
  rw [absCenter,Term.eval_mul,c_eval,Term.eval,←Band.oriented]

theorem scale_eval : (scaleBin b).eval (labels b p z M) = 2^b.bin z := by
  rw [scaleBin,Term.eval_mul,Term.eval_add,extra_eval,Term.eval,Term.eval,Band.scale_bin]

theorem offset_eval : (binOffset b).eval (labels b p z M) = (b.bin z:ℤ)-1 := by
  rw [binOffset,Term.eval_add,extra_eval,Term.eval,Band.bin_eq]
  omega

theorem extra_ops : (extra b).ops ≤ 1 := by
  unfold extra
  split_ifs <;> simp [Term.sub,Term.ops]

theorem formula_price : (division b p).ops ≤ 400*(p+1) := by
  apply box_ops
  all_goals
    have he := extra_ops b
    simp only [binOffset,lowRatio,highRatio,absCenter,c,scaleBin,moment,
      Term.add,Term.sub,Term.mul,Term.ops]
    omega

theorem formula_realizes (hc : b.center z ≠ 0) :
    Realizes (formula b p) (labels b p z M) (series p (b.bin z) (b.center z) hc M) := by
  let s := labels b p z M
  have e : (c b).eval s = b.center z := c_eval _ _ _ _
  have h : (c b).eval s ≠ 0 := e.symm ▸ hc
  have f := series_realizes p (b.bin z) (binOffset b) (lowRatio b) (highRatio b)
    (c b) b.centerSign moment s h
    (by rw [e,Band.oriented])
    (offset_eval _ _ _ _)
    (by rw [lowRatio,Term.eval_sub,e]; exact congrArg₂ (· - ·) (abs_eval _ _ _ _) (scale_eval _ _ _ _))
    (by rw [highRatio,Term.eval_add,e]; exact congrArg₂ (· + ·) (abs_eval _ _ _ _) (scale_eval _ _ _ _))
  let L := fun i => (moment i).eval s
  have he (i : ℕ) (hi : i ≤ p) : L i = M i := by simp [L,moment,Term.eval,s,labels,hi]
  have ep : powers p (b.center z) hc L = powers p (b.center z) hc M := by
    unfold powers fixed
    congr 1
    exact Finset.sum_congr rfl (fun i hi => congrArg (· * _) (he (i+1) (Finset.mem_range.mp hi)))
  have es : series p (b.bin z) (b.center z) hc L = series p (b.bin z) (b.center z) hc M := by
    rw [series,series,ep,he _ (Nat.zero_le _)]
  rw [←es]
  simpa only [e] using f

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y) (g : Band a.d)

def boxLabels := labels g a.p z (Evaluator.moment S.x S.y a g z)

theorem actual : Realizes (formula g a.p) (boxLabels z S g) (boxSeries S.x S.y a g z) :=
  formula_realizes g a.p z _ (center_ne _ _ _)

end Fourier.Fmm.Integer.Expression
