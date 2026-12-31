import Fourier.StaircaseCauchyRunInput

/-!
# Fixed records for the common-refinement sort

A record has three d-bit fields. In order they are the height,
the first multiplicity and the second multiplicity. Only one of
the last two fields can be nonzero before sorting.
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

def record (a : Plan) := a.d + (a.d+a.d)
def head (a : Plan) : Fin a.d → Fin (record a) := Fin.castAdd _
def tail (a : Plan) : Fin (a.d+a.d) → Fin (record a) := Fin.natAdd a.d

def keys (a : Plan) : Slot a → Word a.d (bits a+(2+5*a.d))
  | .first i => pin a false i false
  | .second i => pin a true i false
  | .stop => (add a).digits
  | .blank => fun _ => lit a false

def counts (a : Plan) (b : Bool) : Slot a → Word a.d (bits a+(2+5*a.d))
  | .first i => if b then (fun _ => lit a false) else pin a false i true
  | .second i => if b then pin a true i true else (fun _ => lit a false)
  | .stop | .blank => fun _ => lit a false

def raw (a : Plan) : Arithmetic.Frame (bits a) (2+5*a.d) (record a) :=
  ⟨(add a).program,fun j =>
    let k := which a j
    Fin.append (keys a k) (Fin.append (counts a false k) (counts a true k))⟩

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B) {o : ℕ} (fit : Fits R S a.d o)
    (v : Bool)

include ha hb fit in
theorem key_num (k : Slot a) :
    Arithmetic.read (add a).program (keys a k) (input a v R S A B) =
      tall (R.card+S.card) A B k := by
  have := fit.1
  have := fit.2
  cases k with
  | first j =>
    have := ha.small j
    rw [keys,Arithmetic.read,pin_ok]
    simp only [number,Bool.false_eq_true,↓reduceIte,tall]
    exact Digit.binary_value _ _ (by omega)
  | second j =>
    have := hb.small j
    rw [keys,Arithmetic.read,pin_ok]
    simp only [number,Bool.false_eq_true,↓reduceIte,tall]
    exact Digit.binary_value _ _ (by omega)
  | stop => exact add_ok v fit
  | blank => exact read_zeros _ _ _ (lit_ok a _ _) _

include ha hb fit in
theorem charge_num (k : Slot a) (b : Bool) :
    Arithmetic.read (add a).program (counts a b k) (input a v R S A B) =
      weight A B b k := by
  have := fit.1
  have := fit.2
  have z := read_zeros _ (input a v R S A B) _ (lit_ok a _ false) a.d
  cases k with
  | first j =>
    have := ha.small j
    cases b with
    | true => exact z
    | false =>
      simp only [counts,Bool.false_eq_true,↓reduceIte,Arithmetic.read,pin_ok,number,weight]
      exact Digit.binary_value _ _ (by omega)
  | second j =>
    have := hb.small j
    cases b with
    | false => exact z
    | true =>
      simp only [counts,↓reduceIte,Arithmetic.read,pin_ok,number,weight]
      exact Digit.binary_value _ _ (by omega)
  | stop | blank => exact z

include ha hb fit in
theorem raw_key (i : ℕ) :
    Arithmetic.Frame.key (head a) ((raw a).bits (input a v R S A B) i) =
      (tall (R.card+S.card) A B (which a i) : ℤ) := by
  have e : (raw a).bits (input a v R S A B) i ∘ head a =
      (add a).program.values (input a v R S A B) ∘ keys a (which a i) := by
    funext j
    simp only [Function.comp_apply,Arithmetic.Frame.bits,raw,head,Fin.append_left]
  rw [Arithmetic.Frame.key,e,← key_num ha hb fit v]
  rfl

include ha hb fit in
theorem raw_pay (i : ℕ) :
    Arithmetic.Frame.payload (tail a) ((raw a).bits (input a v R S A B) i) =
      pay A B (which a i) := by
  let k := which a i
  have e : (raw a).bits (input a v R S A B) i ∘ tail a =
      (add a).program.values (input a v R S A B) ∘
        Fin.append (counts a false k) (counts a true k) := by
    funext j
    simp only [Function.comp_apply,Arithmetic.Frame.bits,raw,tail,Fin.append_right,k]
  rw [Arithmetic.Frame.payload,e]
  change Arithmetic.read _ (Fin.append _ _) _ = _
  rw [read_append,charge_num ha hb fit v,charge_num ha hb fit v]
  rfl

end Runs
end Cuts
end Fourier.Staircase.Cauchy
