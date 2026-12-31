import Fourier.StaircaseBisectTrace

/-!
# Reduction to Fourier calls and large exchanges

The parent supplies the loaded control tape, its endpoint encoding
and the classical trace. No permutation or gather correctness, error
bound, gate count, intermediate isometry or child order is required.
An arbitrary call site can use this reduction, including a recursive
site inside the large-exchange algorithm.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank Synthesis

variable {m n p q r N a b : ℕ} {P : Machine.Program} {R : Rates} {K : Routine}

theorem Prepared.body {A B : Boundary n m p r N} {ref : ℕ → Fin r}
    {fit : a+b ≤ N} {g : Bits r → GroupN b} {w : ℕ}
    {base : Requests m (width n m p r N)}
    (h : Prepared ref fit g A B) (hb : 0 < b) (cap : N ≤ n) (ambient : n ≤ 2*m)
    (run : Trace P R K n m p base (actionTree ref fit) A.pc B.pc 0 w) :
    Body P (Extend P R K m p base) p ((m+1)^2) A B [⟨.perm,b,N⟩] 0 0 0 w := by
  obtain ⟨ok,cs,k⟩ := action_legal ref fit hb
  have core := run.body cap ambient ok rfl rfl h.arrives
  have none : ((actionTree ref fit).localWord K n m p).length = 0 := by
    have bound := (actionTree ref fit).local_length (p := p) K ambient
    rw [k,Nat.zero_mul] at bound
    exact Nat.eq_zero_of_le_zero bound
  rwa [cs,none,k] at core

theorem Extend.expand {base : Requests m q} {c : Call} {A B : Point m q} {w : ℕ}
    (ok : RatesFit K R)
    (remaining : ∀ d, d.Valid → d.width ≤ m → d.ambient ≤ 2*m →
      ∀ x y s, base d x y s → Expansion P R (Extend P R K m p base) p d x y s)
    (h : Extend P R K m p base c A B w)
    (hv : c.Valid) (hw : c.width ≤ m) (ha : c.ambient ≤ 2*m) :
    Expansion P R (Extend P R K m p base) p c A B w := by
  cases h with
  | old need => exact remaining _ hv hw ha _ _ _ need
  | direct cap ambient small run time image =>
    exact direct_expansion K _ _ cap ambient hv.1 hw small (ok.leaf _ _ _) ok.tape ok.slots
      _ image run time
  | @frame n r N base A B c t u w cap ambient check legal run time image =>
    have slots : t.localCount ≤ (m+1)^2 :=
      check.slots.trans (Nat.pow_le_pow_left (by omega) _)
    exact ⟨_,_,_,_,_,(m+1)^2,w,check.fits,check.bill ok ambient hv time,rfl,
      slots,Nat.one_le_pow _ _ (by omega),Nat.pow_le_pow_right (by omega) ok.slots,
      run.body cap ambient legal rfl rfl image⟩

/-- A remaining request has one of the two genuinely two-dimensional
kinds. The direct exchange case is handled inside the extension. -/
def Remaining (c : Call) : Prop :=
  c.kind = .fourier ∨
    (c.kind = .exchange ∧ M ≤ c.width ∧ c.ambient^3 < c.width^8)

def Reduced (P : Machine.Program) (R : Rates) (K : Routine) (m p : ℕ) : Prop :=
  ∃ (q : ℕ) (h : dataBits m ≤ q) (base : Requests m q)
      (last : Machine.Config) (w : ℕ),
    Machine.Stops P last q ∧ q ≤ w ∧
    base ⟨.fourier,m,m⟩ (entry p h) (exit last h) w ∧
    (∀ d x y s, base d x y s → Remaining d) ∧
    ∀ d, d.Valid → d.width ≤ m → d.ambient ≤ 2*m → Remaining d →
      ∀ x y s, base d x y s → Expansion P R (Extend P R K m p base) p d x y s

theorem Reduced.instance_of (h : Reduced P R K m p) (ok : RatesFit K R) :
    Instance P R m p := by
  obtain ⟨q,fit,base,last,w,halt,reserve,root,kinds,expand⟩ := h
  refine ⟨q,fit,Extend P R K m p base,last,w,halt,reserve,.old root,?_⟩
  intro d valid width ambient A B s need
  exact need.expand ok (fun c hv hw ha x y u req =>
    expand c hv hw ha (kinds c x y u req) x y u req) valid width ambient

theorem main (ok : RatesFit K R)
    (remaining : ∀ m p, 1 ≤ m → 1 ≤ p → Reduced P R K m p) :
    MainTheorem :=
  LocalCompiler.main (P := P) (R := R) fun m p hm hp =>
    (remaining m p hm hp).instance_of ok

end Fourier.Staircase.Bisection
