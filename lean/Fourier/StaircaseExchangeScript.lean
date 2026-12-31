import Fourier.StaircaseExchangeBins

/-!
# Chronological jobs and whole-block turns

An orientation bit belongs to a block. The direction of each of its
bands is obtained by clamping the bit on the extreme bins. One Turn
therefore denotes a ranked pass through the bands of a single block.
-/

namespace Fourier.Staircase.Exchange
open Secondary

abbrev Name := Bool × ℕ
abbrev Profile := Name → Bool
abbrev Rule := ℕ → Bool → Bool

def owner (x : Slot) : Name := (x.side,x.chunk)
def direction (f : Rule) (p : Profile) (x : Slot) := f x.band (p (owner x))
def toggle (p : Profile) (k : Name) : Profile := Function.update p k (!p k)

theorem toggle_at (p : Profile) (k : Name) : toggle p k k = !p k := Function.update_self _ _ _
theorem toggle_off (p : Profile) {k i : Name} (ne : i ≠ k) : toggle p k i = p i :=
  Function.update_of_ne ne _ _

theorem toggle_twice (p : Profile) (k : Name) : toggle (toggle p k) k = p := by
  funext i
  by_cases e : i = k
  · subst i; rw [toggle_at,toggle_at,Bool.not_not]
  · rw [toggle_off _ e,toggle_off _ e]

inductive Step where
  | meet (t : Job)
  | turn (k : Name)

def Step.shift (p : List Slot) : Step → Step
  | .meet t => .meet (t.shift p)
  | .turn k => .turn k

def Step.flip : Step → Step
  | .meet t => .meet t.flip
  | .turn k => .turn k

def loop (ts : List Job) := ts.map Step.meet
def lift (xs : List Slot) (ts : List Step) := ts.map (Step.shift xs)
def adjoint (ts : List Step) := ts.reverse.map Step.flip
def forget (ts : List Step) := ts.filterMap fun
  | .meet t => some t
  | .turn _ => none

theorem forget_append (ts us : List Step) : forget (ts ++ us) = forget ts ++ forget us :=
  List.filterMap_append

theorem forget_loop (ts : List Job) : forget (loop ts) = ts := by
  induction ts with
  | nil => rfl
  | cons t ts ih => exact congrArg (List.cons t) ih

theorem forget_lift (p : List Slot) (ts : List Step) : forget (lift p ts) = shift p (forget ts) := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | meet t => exact congrArg (List.cons (t.shift p)) ih
    | turn => exact ih

theorem forget_adjoint (ts : List Step) : forget (adjoint ts) = back (forget ts) := by
  induction ts with
  | nil => rfl
  | cons a ts ih =>
    rw [show adjoint (a::ts) = adjoint ts ++ [a.flip] by simp [adjoint],
      forget_append,ih]
    cases a <;> simp [back,forget,Step.flip]

def Agrees (f : Rule) (p : Profile) (t : Job) : Prop :=
  (∀ x ∈ t.xs, direction f p x = t.left) ∧
  (∀ y ∈ t.ys, direction f p y = t.right)

inductive Styled (f : Rule) : Profile → List Step → Profile → Prop where
  | nil (p) : Styled f p [] p
  | meet {p q t ts} (ok : Agrees f p t) (rest : Styled f p ts q) :
      Styled f p (.meet t :: ts) q
  | turn {p q k ts} (rest : Styled f (toggle p k) ts q) :
      Styled f p (.turn k :: ts) q

variable {f : Rule} {p q r : Profile} {ts us : List Step}

theorem Styled.append (a : Styled f p ts q) (b : Styled f q us r) :
    Styled f p (ts ++ us) r := by
  induction a with
  | nil => exact b
  | meet ok _ ih => exact .meet ok (ih b)
  | turn _ ih => exact .turn (ih b)

theorem Styled.lift (a : Styled f p ts q) (xs : List Slot) :
    Styled f p (Exchange.lift xs ts) q := by
  induction a with
  | nil => exact .nil _
  | meet ok _ ih => exact .meet (t := Job.shift _ _) ok ih
  | turn _ ih => exact .turn ih

theorem Styled.adjoint (a : Styled f p ts q) : Styled f q (Exchange.adjoint ts) p := by
  have step (t : Step) (xs : List Step) :
      Exchange.adjoint (t::xs) = Exchange.adjoint xs ++ [t.flip] := by simp [Exchange.adjoint]
  induction a with
  | nil => exact .nil _
  | meet ok _ ih =>
    rw [step]
    exact ih.append (.meet (t := Job.flip _) ok.symm (.nil _))
  | @turn p q k ts _ ih =>
    rw [step]
    exact ih.append (.turn (by rw [toggle_twice]; exact .nil _))

theorem styled_jobs {js : List Job} (h : ∀ t ∈ js, Agrees f p t) :
    Styled f p (loop js) p := by
  induction js with
  | nil => exact .nil _
  | cons t js ih =>
    exact .meet (h _ List.mem_cons_self) (ih fun a ha => h _ (List.mem_cons_of_mem _ ha))

end Fourier.Staircase.Exchange
