import Fourier.StaircaseTree
import Fourier.StaircaseTreeLocal
import Fourier.StaircaseWeights
import Fourier.StaircasePrecision

/-!
# Two costs on the same recursion

The first account counts physical gates. The second counts classical
steps weighted by word size. Both use the same space, error, call
count and root list. Only the first account fixes a seventh power.
-/

noncomputable section
namespace Fourier.Staircase

structure Rates where
  gates : ℝ
  space : ℝ
  time : ℝ
  degree : ℕ
  slotDegree : ℕ
  hg : 0 ≤ gates
  hs : 0 ≤ space
  ht : 0 ≤ time

variable {n p g t s k g' t' s' k' : ℕ} {a b : ℝ} {c : Call} {cs : List Call}
    {R : Rates}

private theorem Forest.prepend {d : ℕ} {A B δ : ℝ}
    (x : Account Call.Budget n d A B δ c g s a k)
    (y : Forest Call.Budget n d A B δ cs g' s' b k') :
    Forest Call.Budget n d A B δ (c :: cs) (g + g') (max s s') (a + b) (k + k') := by
  cases x with
  | node valid rule smaller gate space err children siblings =>
    cases siblings
    simpa using Forest.node valid rule smaller gate space err children y

/-- All local budgets use D = 2 + ceil(log₂(n+1)) + p. -/
def Charges (R : Rates) (n p : ℕ) (cs : List Call) (g t s : ℕ) (a : ℝ) : Prop :=
  let d := sizeBits n + p
  ∃ k, Forest Call.Budget n d (100 * R.gates) R.space (tol (callBits n p)) cs g s a k ∧
       Forest Call.Budget n 1 (100 * R.time * (d : ℝ)^R.degree) (R.space * (d : ℝ)^6)
         (tol (callBits n p)) cs t s a k

theorem Charges.empty : Charges R n p [] 0 0 0 0 :=
  ⟨0, .nil, .nil⟩

theorem Charges.cons (x : Charges R n p [c] g t s a) (y : Charges R n p cs g' t' s' b) :
    Charges R n p (c :: cs) (g + g') (t + t') (max s s') (a + b) := by
  obtain ⟨i,xg,xt⟩ := x
  obtain ⟨j,yg,yt⟩ := y
  exact ⟨i+j, xg.prepend yg, xt.prepend yt⟩

/-- The local table excludes all child calls. -/
structure LocalCost (R : Rates) (n p : ℕ) (c : Call) (g t s : ℕ) : Prop where
  gate : (g : ℝ) ≤ c.work * (R.gates * ((sizeBits n + p : ℕ) : ℝ)^7)
  time : (t : ℝ) ≤ c.work * (R.time * ((sizeBits n + p : ℕ) : ℝ)^R.degree)
  space : (s : ℝ) ≤ c.live * (R.space * ((sizeBits n + p : ℕ) : ℝ)^6)

theorem Charges.node (hv : c.Valid) (ha : c.ambient ≤ 2*n) (rule : c.Budget cs)
    (bill : LocalCost R n p c g t s) (he : a ≤ tol (callBits n p))
    (kids : Charges R n p cs g' t' s' b) :
    Charges R n p [c] (g + g') (t + t') (s + s') (a + b) := by
  obtain ⟨i,cg,ct⟩ := kids
  let D : ℝ := ((sizeBits n + p : ℕ) : ℝ)
  have D0 : 0 ≤ D := Nat.cast_nonneg _
  have toWeight {x : ℕ} {u : ℝ} (hu : 0 ≤ u) (h : (x : ℝ) ≤ c.work * u) :
      (x : ℝ) ≤ c.weight * (100 * u) :=
    h.trans ((mul_le_mul_of_nonneg_right (Call.work_le hv) hu).trans_eq (by ring))
  have hg : (g : ℝ) ≤ c.weight * (100 * R.gates * D^7) := by
    rw [mul_assoc 100]
    exact toWeight (mul_nonneg R.hg (pow_nonneg D0 _)) bill.gate
  have ht : (t : ℝ) ≤ c.weight * (100 * R.time * D^R.degree * ((1:ℕ):ℝ)^7) := by
    simp only [Nat.cast_one,one_pow,mul_one,mul_assoc]
    exact toWeight (mul_nonneg R.ht (pow_nonneg D0 _)) bill.time
  have hs : (s : ℝ) ≤ spaceScale c.width * ((2*(n:ℝ))^(3/5:ℝ) * (R.space * D^6)) :=
    bill.space.trans ((mul_le_mul_of_nonneg_right (Call.live_le hv ha)
      (mul_nonneg R.hs (pow_nonneg D0 _))).trans_eq (by rw [mul_assoc]))
  have hs' : (s : ℝ) ≤ spaceScale c.width *
      ((2*(n:ℝ))^(3/5:ℝ) * (R.space * D^6 * ((1:ℕ):ℝ)^6)) := by simpa using hs
  have smaller (d) (hd : d ∈ cs) := rule.child hd
  refine ⟨1+i, ?_, ?_⟩
  · simpa only [Nat.add_zero,max_eq_left (Nat.zero_le _),add_zero] using
      Forest.node hv rule smaller hg hs he cg .nil
  · simpa only [Nat.add_zero,max_eq_left (Nat.zero_le _),add_zero] using
      Forest.node hv rule smaller ht hs' he ct .nil

/-- There is no additional power of the size logarithm in either resource. -/
theorem Charges.root (h : Charges R n p [⟨.fourier,n,n⟩] g t s a) :
    let D : ℝ := ((sizeBits n + p : ℕ) : ℝ)
    (t : ℝ) ≤ (n : ℝ)^(3/2 : ℝ) * (16000 * R.time * D^R.degree) ∧
    (g : ℝ) ≤ (n : ℝ)^(3/2 : ℝ) * (16000 * R.gates * D^7) ∧
    (s : ℝ) ≤ n * (21 * R.space * D^6) ∧
    a ≤ tol p / 2 := by
  obtain ⟨i,gg,tt⟩ := h
  have hg := R.hg
  have hs := R.hs
  have ht := R.ht
  obtain ⟨gate,space,err,_⟩ := Account.bound gg Call.Budget.contract
    (by positivity) hs (tol_nonneg _)
  obtain ⟨time,_,_,_⟩ := Account.bound tt Call.Budget.contract
    (by positivity) (by positivity) (tol_nonneg _)
  dsimp only
  refine ⟨time.trans_eq ?_,gate.trans_eq ?_,space.trans_eq ?_,err.trans (global_sum n p)⟩
  all_goals push_cast; ring

end Fourier.Staircase
