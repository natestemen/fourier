import Fourier.StaircaseCauchyCompact
import Fourier.BooleanLoop

/-!
# Small bit formulas for building records

The records use the same handful of bit operations on every array
position. A formula can read constants and any available labels of
an earlier tape. Its expansion is an explicit list of Boolean
instructions charged by occurrences of binary gates.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean CliffordT.Boolean.Arithmetic

inductive Form (α : Type) where
  | pin (i : α)
  | lit (b : Bool)
  | join (product : Bool) (f g : Form α)

namespace Form
variable {α : Type} {n k : ℕ}

def plus (f g : Form α) := join false f g
def both (f g : Form α) := join true f g
def select (b u v : Form α) := plus v (both b (plus u v))
def op (product x y : Bool) := if product then x && y else x ^^ y

def eval (v : α → Bool) : Form α → Bool
  | pin i => v i
  | lit b => b
  | join t f g => op t (eval v f) (eval v g)

def gates : Form α → ℕ
  | pin _ | lit _ => 0
  | join _ f g => gates f + gates g + 1

@[simp] theorem eval_pin (v : α → Bool) (i : α) : eval v (pin i) = v i := rfl
@[simp] theorem eval_lit (v : α → Bool) (b : Bool) : eval v (lit b) = b := rfl
@[simp] theorem eval_plus (v : α → Bool) (f g : Form α) :
    eval v (plus f g) = (eval v f ^^ eval v g) := rfl
@[simp] theorem eval_both (v : α → Bool) (f g : Form α) :
    eval v (both f g) = (eval v f && eval v g) := rfl
@[simp] theorem eval_select (v : α → Bool) (b u w : Form α) :
    eval v (select b u w) = if eval v b then eval v u else eval v w := by
  rw [select,eval_plus,eval_both,eval_plus]
  cases eval v b <;> cases eval v u <;> cases eval v w <;> rfl

structure CircuitBit {n k : ℕ} (p : Program n k) (m : ℕ) (f : Bits n → Bool) where
  last : ℕ
  ge : k ≤ last
  price : last ≤ k + m
  tape : Program n last
  keeps : Keeps p tape
  out : Fin (n+last)
  correct : ∀ x, tape.values x out = f x

def wire (p : Program n k) (i : Fin (n+k)) :
    CircuitBit p 0 (fun x => p.values x i) :=
  ⟨k,le_rfl,le_rfl,p,keeps_refl p,i,fun _ => rfl⟩

def combine {m l : ℕ} {p : Program n k} {f g : Bits n → Bool}
    (t : Bool) (u : CircuitBit p m f) (v : CircuitBit u.tape l g) :
    CircuitBit p (m+l+1) (fun x => op t (f x) (g x)) where
  last := v.last + 1
  ge := u.ge.trans (v.ge.trans (Nat.le_succ _))
  price := by have := u.price; have := v.price; omega
  tape := v.tape.snoc (if t then .and (lift v.ge u.out) v.out else .xor (lift v.ge u.out) v.out)
  keeps := (u.keeps.trans v.keeps u.ge).trans (keeps_snoc _ _) (u.ge.trans v.ge)
  out := Fin.last (n+v.last)
  correct x := by
    rw [Program.values_new]
    cases t <;> simp only [Bool.false_eq_true,if_false,if_true,Op.read,op,
      v.keeps.use,u.correct,v.correct]

structure Env (α : Type) {n k : ℕ} (p : Program n k) where
  source : α → Fin (n+k)
  const : Bool → Fin (n+k)
  valid : ∀ x b, p.values x (const b) = b

def Env.atBits {p : Program n k} (r : Env α p) (x : Bits n) := p.values x ∘ r.source

def Env.move {p : Program n k} (r : Env α p) {l : ℕ} (q : Program n l)
    (le : k ≤ l) (h : Keeps p q) : Env α q where
  source := lift le ∘ r.source
  const := lift le ∘ r.const
  valid x b := (h.use le x _).trans (r.valid x b)

theorem Env.old {p : Program n k} (r : Env α p) {l : ℕ} (q : Program n l)
    (le : k ≤ l) (h : Keeps p q) (x : Bits n) :
    (r.move q le h).atBits x = r.atBits x :=
  funext fun _ => h.use le x _

def emit (f : Form α) {k : ℕ} (p : Program n k) (r : Env α p) :
    CircuitBit p f.gates (fun x => f.eval (r.atBits x)) :=
  match f with
  | pin i => wire p (r.source i)
  | lit b => ⟨k,le_rfl,le_rfl,p,keeps_refl p,r.const b,fun x => r.valid x b⟩
  | join t f g =>
    let u := emit f p r
    let z := r.move u.tape u.ge u.keeps
    let v := emit g u.tape z
    let a : CircuitBit u.tape g.gates (fun x => g.eval (r.atBits x)) :=
      ⟨v.last,v.ge,v.price,v.tape,v.keeps,v.out,fun x =>
        (v.correct x).trans (congrArg (fun y => g.eval y) (r.old _ _ _ x))⟩
    combine t u a

end Form
end Compact
end Fourier.Staircase.Cauchy
