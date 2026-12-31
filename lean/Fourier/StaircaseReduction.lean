import Fourier.StaircaseBody
import Fourier.StaircaseWeightSchedule

/-!
# Reduction of Theorem 1.1 to four local constructions

An expansion supplies the local circuit fragments and a request for
each child. It does not take solved recursive calls, an end-to-end
norm estimate, a global resource estimate, or a full execution trace
as hypotheses. Repeated calls must fit the public list with multiplicity.

The open problem is to construct a single program satisfying
`LocalCompiler`. The theorem at the end of this file is conditional.
-/

noncomputable section
namespace Fourier.Staircase
open Young CliffordT

variable {n p q w : ℕ} {P : Machine.Program} {R : Rates}
    {spec : Requests n q} {c : Call} {a b : Point n q}

/-- Any chronological ordering of a subset of the public occurrences.
In particular, removing a relabeling done on a permutation is allowed. -/
def FitsCalls (c : Call) (cs : List Call) : Prop :=
  ∃ ys : List Call, ys.Sublist (children c) ∧ ys.Perm cs

theorem FitsCalls.budget {cs : List Call} (fit : FitsCalls c cs) (hv : c.Valid) :
    c.Budget cs := by
  obtain ⟨_,sub,order⟩ := fit
  exact ((Call.children_budget hv).omit sub).reorder order

theorem FitsCalls.subset {cs : List Call} (fit : FitsCalls c cs) : cs ⊆ children c := by
  obtain ⟨_,sub,order⟩ := fit
  exact fun _ h => sub.subset (order.mem_iff.mpr h)

/-- All machine operations before, between, and after children count
against this invocation. Its reservation is the local allocation plus
the largest child reservation. -/
def Expansion (P : Machine.Program) (R : Rates) (spec : Requests n q) (p : ℕ)
    (c : Call) (a b : Point n q) (w : ℕ) : Prop :=
  ∃ (cs : List Call) (g t s m r peak : ℕ),
    FitsCalls c cs ∧ LocalCost R n p c g t s ∧ w = s + peak ∧
    m ≤ r ∧ 1 ≤ r ∧ r ≤ (n+1)^R.slotDegree ∧
    Body P spec p r a b cs g t m peak

/-- Compile a request by descending the public call order. -/
theorem realize
    (expand : ∀ d, d.Valid → d.width ≤ n → d.ambient ≤ 2*n →
      ∀ x y s, spec d x y s → Expansion P R spec p d x y s)
    (hv : c.Valid) (hw : c.width ≤ n) (ha : c.ambient ≤ 2*n)
    (req : spec c a b w) : Realized P R p c a b w := by
  refine Call.induct (motive := fun d => d.width ≤ n → d.ambient ≤ 2*n →
    ∀ x y s, spec d x y s → Realized P R p d x y s) ?_ hv hw ha a b w req
  intro d hd ih width cap x y s h
  obtain ⟨cs,g,t,u,m,r,peak,fit,bill,rfl,hm,_,_,body⟩ := expand d hd width cap x y s h
  obtain ⟨gc,tc,ec,kids,actual⟩ := body.resolve (R := R) (by
    intro f hf i o z need
    have mem := fit.subset hf
    obtain ⟨wf,af⟩ := (Call.children_budget hd).caps mem width cap
    exact ih f mem wf af i o z need)
  have e : (m : ℝ) * tol (localBits n p r) ≤ tol (callBits n p) :=
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hm) (tol_nonneg _)).trans (local_sum n p r)
  exact ⟨_,_,_,Charges.node hd cap (fit.budget hd) bill e kids,actual⟩

def entry (p : ℕ) (h : dataBits n ≤ q) : Point n q :=
  ⟨Machine.initial n p, start h⟩

def exit (t : Machine.Config) (h : dataBits n ≤ q) : Point n q :=
  ⟨t, (finish h).comp (Young.unitary (R := Unit) (canonical n)).toLinearIsometry⟩

/-- The program must start on just its public inputs. The root request
allocates all physical wires, including the input and output registers.
At its return the program must halt with the same wire count. -/
def Instance (P : Machine.Program) (R : Rates) (n p : ℕ) : Prop :=
  ∃ (q : ℕ) (h : dataBits n ≤ q) (spec : Requests n q) (endState : Machine.Config)
      (reserve : ℕ),
    Machine.Stops P endState q ∧ q ≤ reserve ∧
    spec ⟨.fourier,n,n⟩ (entry p h) (exit endState h) reserve ∧
    ∀ d, d.Valid → d.width ≤ n → d.ambient ≤ 2*n →
      ∀ x y s, spec d x y s → Expansion P R spec p d x y s

def LocalCompiler (P : Machine.Program) (R : Rates) : Prop :=
  ∀ (n p : ℕ), 1 ≤ n → 1 ≤ p → Instance P R n p

theorem Instance.result {ε : ℝ} (h : Instance P R n (bits ε)) (hn : 1 ≤ n)
    (he : 0 < ε) :
    Result P (16000 * R.gates) (21 * R.space) (16000 * R.time) R.degree n ε := by
  obtain ⟨q,fit,spec,last,w,halt,allocation,root,expand⟩ := h
  obtain ⟨g,t,e,bill,gs,rfl,run,err⟩ :=
    realize expand ⟨hn,le_rfl⟩ le_rfl (by change n ≤ 2*n; omega) root
  obtain ⟨time,gate,space,accuracy⟩ := bill.root
  refine ⟨q,fit,gs,t,⟨last,run,halt⟩,time,gate,(Nat.cast_le.mpr allocation).trans space,
    accurate he.le ?_⟩
  intro x
  have cap := accuracy.trans (div_le_div_of_nonneg_right (bits_sufficient he) (by norm_num))
  exact (err x).trans (mul_le_mul_of_nonneg_right cap (norm_nonneg _))

/-- The remaining construction obligation is explicit. -/
theorem LocalCompiler.main (compiler : LocalCompiler P R) : MainTheorem := by
  refine ⟨P,16000 * R.gates,21 * R.space,16000 * R.time,R.degree,
    mul_nonneg (by norm_num) R.hg,mul_nonneg (by norm_num) R.hs,
    mul_nonneg (by norm_num) R.ht,?_⟩
  intro n hn ε he hhalf
  have hp : 1 ≤ bits ε := by
    by_contra! bad
    have h := bits_sufficient he
    rw [show bits ε = 0 by omega, tol, pow_zero, div_one] at h
    linarith
  exact (compiler n (bits ε) hn hp).result hn he

end Fourier.Staircase
