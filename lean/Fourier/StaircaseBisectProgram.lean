import Fourier.StaircaseBisectCore

/-!
# An entire permutation call from a binary input

The outer expansion includes the control computation and its inverse.
Its child requests use the same program and rates as the caller.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open CliffordT Young Switch.Bank Synthesis

variable {ι : Type} {m p r b n a N C : ℕ} {X : ι → Bits r}
    {g : ι → GroupN b} {fit : a+b ≤ N} {R : Rates} {K : Routine}
    {P : Machine.Program} {S : Source X g fit}
    {base : Requests m (width n m p (r+S.file.size) N)}
    {A B : S.PointAt n m p} {π : Bits (r+S.file.size) → GroupN b}

theorem Source.expansion (ok : Prices K C R) (cap : N ≤ n) (ambient : n ≤ 2*m)
    (hb : 1 ≤ b) (hw : b ≤ m) (h : Sized S C m) (image : S.InputImage π A B)
    {i o : Machine.Config} {u v t w : ℕ}
    (before : Machine.Run P A.pc i ((S.Word n m p).map Machine.token) u)
    (run : Trace P R K n m p base (core S.ref fit) i o t w)
    (after : Machine.Run P o B.pc ((reverse (S.Word n m p)).map Machine.token) v)
    (time : Timely R m p (call b N) (u+t+v)) :
    Expansion P R (Extend P R K m p base) p (call b N) A B
      (S.file.size+tapeSize n m p+w) := by
  obtain ⟨check,legal⟩ := core_legal S.ref fit hb
  have ready := (image.prepared i o).arrives
  rw [action_frame S.ref fit hb] at ready
  have act := run.body cap ambient legal (A := S.convert A i) (B := S.convert B o)
    rfl rfl ready
  have body := act.wrap (S.beginBody A i before) (S.endBody B o after)
  have slots : (core S.ref fit).localCount ≤ (m+1)^2 :=
    check.slots.trans (Nat.pow_le_pow_left (by change b ≤ m+1; omega) _)
  refine ⟨_,_,_,_,_,(m+1)^2,w,check.fits,S.price ok ambient hb h time,rfl,
    slots,Nat.one_le_pow _ _ (by omega),Nat.pow_le_pow_right (by omega) ok.slots,?_⟩
  simpa only [Nat.zero_add,Nat.add_zero] using body

/-- Record the source chosen by the classical compiler. In particular
no bound on the Young action, and no correctness assertion for the
inner bisections, appears in this description. -/
inductive Request (P : Machine.Program) (R : Rates) (K : Routine) (C m p : ℕ) :
    {q : ℕ} → Requests m q → Call → Point m q → Point m q → ℕ → Prop where
  | action {ι : Type} {n r N a b : ℕ} {X : ι → Bits r} {g : ι → GroupN b}
      {fit : a+b ≤ N} {S : Source X g fit}
      {base : Requests m (width n m p (r+S.file.size) N)}
      {A B : S.PointAt n m p} {π : Bits (r+S.file.size) → GroupN b}
      {i o : Machine.Config} {u v t w : ℕ}
      (cap : N ≤ n) (ambient : n ≤ 2*m) (sized : Sized S C m) (image : S.InputImage π A B)
      (before : Machine.Run P A.pc i ((S.Word n m p).map Machine.token) u)
      (run : Trace P R K n m p base (core S.ref fit) i o t w)
      (after : Machine.Run P o B.pc ((reverse (S.Word n m p)).map Machine.token) v)
      (time : Timely R m p (call b N) (u+t+v)) :
      Request P R K C m p base (call b N) A B (S.file.size+tapeSize n m p+w)

theorem Request.expansion {q : ℕ} {req : Requests m q} {c : Call}
    {x y : Point m q} {s : ℕ} (ok : Prices K C R) (hv : c.Valid)
    (hw : c.width ≤ m) (h : Request P R K C m p req c x y s) :
    Expansion P R (Extend P R K m p req) p c x y s := by
  cases h with
  | action cap ambient sized image before run after time =>
    exact Source.expansion ok cap ambient hv.1 hw sized image before run after time

/-- A finite emitter still needs to lay out the requests, generate
their classical traces, and supply the two-dimensional expansions. -/
def Compiler (P : Machine.Program) (R : Rates) (K : Routine) (C m p : ℕ) : Prop :=
  ∃ (q : ℕ) (h : dataBits m ≤ q) (req : Requests m q)
      (last : Machine.Config) (w : ℕ),
    Machine.Stops P last q ∧ q ≤ w ∧
    req ⟨.fourier,m,m⟩ (entry p h) (exit last h) w ∧
    ∀ d, d.Valid → d.width ≤ m → d.ambient ≤ 2*m →
      ∀ x y s, req d x y s →
        Request P R K C m p req d x y s ∨
          (Remaining d ∧ Expansion P R (Extend P R K m p req) p d x y s)

theorem Compiler.instance_of (compiler : Compiler P R K C m p) (ok : Prices K C R) :
    Instance P R m p := by
  obtain ⟨q,h,req,last,w,halt,reserve,root,step⟩ := compiler
  refine ⟨q,h,Extend P R K m p req,last,w,halt,reserve,.old root,?_⟩
  intro c valid width cap x y s need
  refine need.expand ok.toRatesFit ?_ valid width cap
  intro d hv hw ha A B u pending
  rcases step d hv hw ha A B u pending with first|last
  · exact first.expansion ok hv hw
  exact last.2

theorem main (ok : Prices K C R)
    (compiler : ∀ m p, 1 ≤ m → 1 ≤ p → Compiler P R K C m p) :
    MainTheorem :=
  LocalCompiler.main (P := P) (R := R) fun m p hm hp =>
    (compiler m p hm hp).instance_of ok

end Fourier.Staircase.Bisection.Controls
