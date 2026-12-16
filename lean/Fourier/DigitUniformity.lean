import Fourier.DigitCircuit

/-!
# Exact uniformity of one padded digit

An arbitrary input amplitude function may depend on all non-target
registers, including entangled size registers and spectators. Only the
chosen digit is required to start at zero. The result follows by a row
identity for every full assignment of the data wires.
-/

noncomputable section
namespace Fourier.CliffordT.Digit.Request
open Rotation

variable {n m : ℕ} (q : Request n m) (p : ℕ)

def initial (x : Bits n) : ℂ := if q.ready m x then 1 else 0
def uniform (x : Bits n) : ℂ :=
  if q.rank x < q.range x then 1/(Real.sqrt (q.range x:ℝ):ℂ) else 0

def suffix (r : ℕ) := product (q.goal p) ((List.finRange m).drop r)

theorem suffix_next (i : Fin m) :
    q.suffix p i.val = (q.suffix p (i.val+1)).trans (q.goal p i) := by
  have h : i.val < (List.finRange m).length := by simp
  have e : (List.finRange m)[i.val] = i := by rw [List.getElem_finRange]; rfl
  rw [suffix,suffix,List.drop_eq_getElem_cons h,e,product]

theorem suffix_last (ψ : State (n+scratch m p+1)) : q.suffix p m ψ = ψ := by
  rw [suffix,List.drop_eq_nil_of_le (by simp),product]
  rfl

def Independent (F : Bits n → ℂ) : Prop :=
  ∀ (x : Bits n) (i : Fin m), F (flip (q.digit i) x) = F x

variable (ψ : State (n+scratch m p+1)) (z : Bool) (F : Bits n → ℂ)
  (indep : q.Independent F)
  (start : ∀ x, sample (scratch m p) ψ x z = q.initial x * F x)

include indep start in
theorem prefix_stage (r : ℕ) (hr : r ≤ m) (x : Bits n) :
    sample (scratch m p) (q.suffix p r ψ) x z = (q.prefixWeight r x:ℂ) * F x := by
  induction hr using Nat.decreasingInduction generalizing x with
  | self =>
    rw [suffix_last,start,weight_start,initial]
    split <;> simp
  | of_succ r hr ih =>
    let i : Fin m := ⟨r,hr⟩
    change sample _ (q.suffix p i.val ψ) x z = _
    rw [suffix_next,LinearIsometryEquiv.trans_apply,level_row,ih,ih,indep]
    exact q.telescope i x (F x)

include indep start in
theorem exact_uniform (x : Bits n) :
    sample (scratch m p) (q.exactDigit p ψ) x z = q.uniform x * F x := by
  have h := q.prefix_stage p ψ z F indep start 0 (Nat.zero_le _) x
  rw [suffix,List.drop_zero,weight_end] at h
  refine h.trans ?_
  unfold uniform
  split <;> simp

end Fourier.CliffordT.Digit.Request
