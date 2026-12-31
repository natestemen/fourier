import Fourier.StaircaseFourierRequest
import Fourier.StaircaseFourierExchange

/-!
# Reducing the current manuscript to the remaining construction tasks

A site is either a Fourier device (or its bounded-width leaf), an
explicitly supplied permutation source, or a large exchange with
ordinary fragments and virtual cut data. No case of the interface
accepts an Expansion, a realized child, or an asymptotic bound on the
whole computation. The same finite program is required at every size
and precision. Existence of such a program remains open.
-/

noncomputable section
namespace Fourier.Staircase.Physical
open CliffordT Synthesis Bisection
open Exchange.OpenRun.Padding.Active

variable {m p q C w : ℕ} {P : Machine.Program} {R : Rates} {K : Routine}
    {base : Requests m q} {c : Call} {x y : Point m q}

def Site (P : Machine.Program) (R : Rates) (K : Routine) (C m p : ℕ)
    (base : Requests m q) (c : Call) (x y : Point m q) (w : ℕ) : Prop :=
  Controls.Request P R K C m p base c x y w ∨
  Transform.Timed.Request P R m p (Extend P R K m p base) c x y w ∨
  Rect.Request P R m p (Extend P R K m p base) c x y w

theorem Site.expansion (h : Site P R K C m p base c x y w)
    (ok : Controls.Prices K C R) (hv : c.Valid) (hw : c.width ≤ m) :
    Expansion P R (Extend P R K m p base) p c x y w := by
  rcases h with act | f | ex
  · exact act.expansion ok hv hw
  · exact f.expand.2
  · exact ex.expand.2

def Compiler (P : Machine.Program) (R : Rates) (K : Routine) (C m p : ℕ) : Prop :=
  ∃ (q : ℕ) (h : dataBits m ≤ q) (base : Requests m q) (last : Machine.Config) (w : ℕ),
    Machine.Stops P last q ∧ q ≤ w ∧
    base ⟨.fourier,m,m⟩ (entry p h) (exit last h) w ∧
    ∀ d, d.Valid → d.width ≤ m → d.ambient ≤ 2*m →
      ∀ x y s, base d x y s → Site P R K C m p base d x y s

theorem Compiler.lower (compiler : Compiler P R K C m p) :
    Controls.Compiler P R K C m p := by
  obtain ⟨q,h,req,last,w,halt,reserve,root,steps⟩ := compiler
  refine ⟨q,h,req,last,w,halt,reserve,root,?_⟩
  intro d valid width ambient x y s need
  rcases steps d valid width ambient x y s need with act | f | ex
  · exact Or.inl act
  · exact Or.inr f.expand
  · exact Or.inr ex.expand

theorem Compiler.instance_of (compiler : Compiler P R K C m p) (ok : Controls.Prices K C R) :
    Instance P R m p :=
  compiler.lower.instance_of ok

theorem main (ok : Controls.Prices K C R)
    (compiler : ∀ m p, 1 ≤ m → 1 ≤ p → Compiler P R K C m p) :
    MainTheorem :=
  Controls.main ok (fun m p hm hp => (compiler m p hm hp).lower)

end Fourier.Staircase.Physical
