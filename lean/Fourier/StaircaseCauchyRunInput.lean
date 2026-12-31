import Fourier.StaircaseCauchyRunCuts

/-!
# The input word of two independent run lists

One orientation bit precedes two identically laid out banks. Each
bank has a diagram-area header and a rectangular array of paired
heights and widths. The only arithmetic before the merge sort is
one ripple adding the areas to produce the terminal key.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow

def one (a : Plan) := a.d + (a.K-1)*(2*a.d)
def bits (a : Plan) := 1 + (one a + one a)

def fields (a : Plan) : (Fin (a.K-1) × Bool × Fin a.d) ≃ Fin ((a.K-1)*(2*a.d)) :=
  (Equiv.prodCongr (Equiv.refl _) ((Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans
    finProdFinEquiv)).trans finProdFinEquiv

def number (z : Run) (w : Bool) := if w then z.width else z.height

def code (a : Plan) (D : YoungDiagram) (A : ListAt a) : Bits (one a) :=
  Fin.append (Digit.binary a.d D.card)
    ((fun t : Fin (a.K-1) × Bool × Fin a.d => Digit.binary a.d (number (A t.1) t.2.1) t.2.2) ∘
      (fields a).symm)

def input (a : Plan) (v : Bool) (R S : YoungDiagram) (A B : ListAt a) : Bits (bits a) :=
  Fin.append (fun _ : Fin 1 => v) (Fin.append (code a R A) (code a S B))

def marker (a : Plan) : Fin (bits a) := (0 : Fin 1).castAdd _
def side (a : Plan) (b : Bool) (i : Fin (one a)) : Fin (bits a) :=
  Fin.natAdd 1 (if b then Fin.natAdd (one a) i else i.castAdd (one a))

def header (a : Plan) (b : Bool) (i : Fin a.d) := side a b (i.castAdd _)
def source (a : Plan) (b : Bool) (k : Fin (a.K-1)) (w : Bool) (i : Fin a.d) :=
  side a b (Fin.natAdd a.d (fields a (k,w,i)))

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a} (v : Bool)

theorem orientation : input a v R S A B (marker a) = v := Fin.append_left _ _ _

theorem get_header (b : Bool) :
    input a v R S A B ∘ header a b = Digit.binary a.d (if b then S.card else R.card) := by
  funext i
  cases b <;> simp only [Function.comp_apply,header,side,input,Fin.append_right,Bool.false_eq_true,
    ↓reduceIte,Fin.append_left,code]

theorem get_source (b : Bool) (k : Fin (a.K-1)) (w : Bool) :
    input a v R S A B ∘ source a b k w =
      Digit.binary a.d (number ((if b then B else A) k) w) := by
  funext i
  cases b <;> simp only [Function.comp_apply,source,side,input,Fin.append_right,Bool.false_eq_true,
    ↓reduceIte,Fin.append_left,code,Equiv.symm_apply_apply]

def init (a : Plan) := Compact.Sheet.start (marker a)

def add (a : Plan) : Arithmetic.Result (bits a) (2+5*a.d) a.d :=
  ripple false (init a).tape ((init a).env.const false) a.d
    ((init a).env.source ∘ header a false) ((init a).env.source ∘ header a true)

theorem kept (a : Plan) : Keeps (init a).tape (add a).program :=
  ripple_keeps false (init a).tape _ _ _

def lit (a : Plan) (b : Bool) :=
  lift (n := bits a) (show (init a).size ≤ 2+5*a.d from Nat.le_add_right _ _) ((init a).env.const b)

theorem lit_ok (a : Plan) (x : Bits (bits a)) (b : Bool) :
    (add a).program.values x (lit a b) = b :=
  ((kept a).use (Nat.le_add_right _ _) x _).trans ((init a).env.valid _ _)

theorem add_ok {o : ℕ} (fit : Fits R S a.d o) :
    (add a).low (input a v R S A B) = R.card + S.card := by
  let x := input a v R S A B
  have := fit.1
  have := fit.2
  have read (b : Bool) :
      Arithmetic.read (init a).tape ((init a).env.source ∘ header a b) x =
      if b then S.card else R.card := by
    change Compare.value ((init a).read x ∘ header a b) = _
    rw [init,Compact.Sheet.start_read,get_header,Digit.binary_value _ _ (by split <;> omega)]
  have e := ripple_mod (init a).tape ((init a).env.const false)
    ((init a).env.source ∘ header a false) ((init a).env.source ∘ header a true) x
  rw [read,read,(init a).env.valid] at e
  exact Nat.ModEq.eq_of_lt_of_lt e (Compare.value_lt _) (by omega)

def pin (a : Plan) (b : Bool) (k : Fin (a.K-1)) (w : Bool) : Word a.d (bits a+(2+5*a.d)) :=
  fun i => (source a b k w i).castAdd _

theorem pin_ok (b : Bool) (k : Fin (a.K-1)) (w : Bool) :
    (add a).program.values (input a v R S A B) ∘ pin a b k w =
      Digit.binary a.d (number ((if b then B else A) k) w) := by
  rw [← get_source (R := R) (S := S) v]
  exact funext fun _ => Compare.input_value _ _ _

end Runs
end Cuts
end Fourier.Staircase.Cauchy
