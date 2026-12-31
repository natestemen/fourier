import Fourier.StaircaseBisectPrice

/-!
# The remaining classical emission obligations

The trace refers to program counters and the literal switch words.
It does not specify any intermediate quantum image. A large exchange
refers back to the supplied request relation. The other cases, including
a direct panel, do not ask that relation to implement any operation.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank Synthesis

variable {m n p q r N a b : ℕ} {P : Machine.Program} {R : Rates} {K : Routine}

def directEmit (K : Routine) (c : Fin r) {x y : ℕ} (fit : a+(x+y) ≤ N)
    (back : Bool) (n m p : ℕ) :=
  if back then reverse (directWord K c fit n m p) else directWord K c fit n m p

inductive Trace (P : Machine.Program) (R : Rates) (K : Routine) (n m p : ℕ)
    {r N : ℕ} (base : Requests m (width n m p r N)) :
    Tree r N → Machine.Config → Machine.Config → ℕ → ℕ → Prop where
  | bank {ls i o t}
      (run : Machine.Run P i o ((program n (precision m p) K ls).map Machine.token) t) :
      Trace P R K n m p base (.bank ls) i o t 0
  | direct {c d x y fit back i o t}
      (small : (x+y)^8 ≤ N^3 ∨ x+y < M)
      (run : Machine.Run P i o ((directEmit K c fit back n m p).map Machine.token) t)
      (time : Timely R m p (exchangeCall x y N) t) :
      Trace P R K n m p base (.panel c d x y fit back) i o 0 (tapeSize n m p)
  | large {c d x y fit back i o w}
      (big : M ≤ x+y) (dense : N^3 < (x+y)^8)
      (need : ∀ A B : Boundary n m p r N, A.pc = i → B.pc = o →
        (if back then PanelImage c fit B A else PanelImage c fit A B) →
        base (exchangeCall x y N) A B w) :
      Trace P R K n m p base (.panel c d x y fit back) i o 0 w
  | seq {l t i j o s u v w}
      (left : Trace P R K n m p base l i j s v)
      (right : Trace P R K n m p base t j o u w) :
      Trace P R K n m p base (.seq l t) i o (s+u) (max v w)
  | delay {t i j h o k u v w}
      (before : Machine.Run P i j [] k)
      (inner : Trace P R K n m p base t j h u w)
      (after : Machine.Run P h o [] v) :
      Trace P R K n m p base t i o (k+u+v) w
  | frame {c t i o u w}
      (inner : Trace P R K n m p base t i o u w)
      (time : Timely R m p c u) :
      Trace P R K n m p base (.frame c t) i o 0 (tapeSize n m p+w)

/-- Extend a family of requests by the bisections implemented here.
The width of the global machine is an index, so different calls may
use different decompositions of the same physical wires. -/
inductive Extend (P : Machine.Program) (R : Rates) (K : Routine) (m p : ℕ) :
    {q : ℕ} → Requests m q → Call → Point m q → Point m q → ℕ → Prop where
  | old {q : ℕ} {base : Requests m q} {c A B w} (need : base c A B w) :
      Extend P R K m p base c A B w
  | direct {n r N d x y : ℕ} {base : Requests m (width n m p r N)}
      {A B : Boundary n m p r N} {c : Fin r} {fit : d+(x+y) ≤ N} {back : Bool} {u : ℕ}
      (cap : N ≤ n) (ambient : n ≤ 2*m)
      (small : (x+y)^8 ≤ N^3 ∨ x+y < M)
      (run : Machine.Run P A.pc B.pc ((directEmit K c fit back n m p).map Machine.token) u)
      (time : Timely R m p (exchangeCall x y N) u)
      (image : if back then PanelImage c fit B A else PanelImage c fit A B) :
      Extend P R K m p base (exchangeCall x y N) A B (tapeSize n m p)
  | frame {n r N : ℕ} {base : Requests m (width n m p r N)}
      {A B : Boundary n m p r N} {c t u w}
      (cap : N ≤ n) (ambient : n ≤ 2*m) (check : Check c t) (legal : t.Legal)
      (run : Trace P R K n m p base t A.pc B.pc u w)
      (time : Timely R m p c u) (image : Arrives t A B) :
      Extend P R K m p base c A B (tapeSize n m p+w)

variable {base : Requests m (width n m p r N)}

private theorem silent {A B : Point m q} {u : ℕ} {spec : Requests m q}
    (eq : A.view = B.view) (run : Machine.Run P A.pc B.pc [] u) :
    Body P spec p ((m+1)^2) A B [] 0 u 0 0 := by
  let job : Slot A.view B.view := ⟨[],0,le_rfl,by intro ξ; simp [eq]⟩
  have err : job.error ≤ ((0:ℕ):ℝ) * tol (localBits m p ((m+1)^2)) := by simp [job]
  exact Body.piece job run err (Body.done B)

theorem Trace.body {t : Tree r N} {i o : Machine.Config} {u w : ℕ}
    (h : Trace P R K n m p base t i o u w) (cap : N ≤ n) (ambient : n ≤ 2*m)
    (legal : t.Legal) {A B : Boundary n m p r N}
    (start : A.pc = i) (stop : B.pc = o) (image : Arrives t A B) :
    Body P (Extend P R K m p base) p ((m+1)^2) A B t.kids
      (t.localWord K n m p).length u t.localCount w := by
  induction h generalizing A B with
  | bank run =>
    obtain ⟨data⟩ := image.bank
    rw [← start,← stop] at run
    exact piece n K _ cap data run (.done B)
  | direct small run time =>
    rw [← start,← stop] at run
    simpa only [Tree.kids,Tree.localWord,Tree.localCount,List.length_nil,Nat.max_zero]
      using Body.invoke (Extend.direct (base := base) cap ambient small run time image.panel)
        (Body.done (P := P) (p := p) (r := (m+1)^2) B)
  | large _ _ need =>
    simpa only [Tree.kids,Tree.localWord,Tree.localCount,List.length_nil,Nat.max_zero]
      using Body.invoke (Extend.old (P := P) (R := R) (K := K) (p := p)
        (need A B start stop image.panel)) (Body.done (P := P) (p := p) (r := (m+1)^2) B)
  | @seq l t i j o s u v w _ _ hl ht =>
    obtain ⟨X,e,first,last⟩ := image.split K cap j
    rw [Tree.kids,Tree.localWord,List.length_append,Tree.localCount]
    exact (hl legal.1 start e first).append (ht legal.2 e stop last)
  | @delay t i j h o k u v w before _ after ih =>
    let J : Boundary n m p r N := ⟨j,A.view⟩
    let H : Boundary n m p r N := ⟨h,B.view⟩
    rw [← start] at before
    rw [← stop] at after
    have inner := ih legal (A := J) (B := H) rfl rfl image
    simpa using inner.wrap (silent (A := A) (B := J) rfl before)
      (silent (A := H) (B := B) rfl after)
  | frame inner time =>
    rw [← start,← stop] at inner
    simpa only [Tree.kids,Tree.localWord,Tree.localCount,List.length_nil,Nat.max_zero]
      using Body.invoke (Extend.frame cap ambient legal.1 legal.2 inner time image)
        (Body.done (P := P) (p := p) (r := (m+1)^2) B)

end Fourier.Staircase.Bisection
