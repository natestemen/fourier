import Fourier.StaircaseCauchyRunPayload

/-!
# Discarding equal-height intervals

A borrow compares adjacent sorted heights. Its output gates all
four fields, turning each pair of equal heights into the unique
zero sentinel. The comparison tape keeps every old digit accessible.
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
open Rows (extend ordinal)

def ref (a : Plan) (b : Bool) := lift (n := bits a) (scan_ge a) (constant a b)

theorem ref_ok (a : Plan) (x : Bits (bits a)) (b : Bool) :
    (scan a).tape.values x (ref a b) = b :=
  ((scan_kept a).use (scan_ge a) x _).trans (constant_ok a x b)

def test (a : Plan) : Arithmetic.Batch Unit (bits a) (scanEnd a) where
  endAt _ k := k + 5*a.d
  ge _ _ := Nat.le_add_right _ _
  make j {_} h p :=
    let i := ordinal a j
    let op := ripple true p (lift h (ref a false)) a.d
      (lift h ∘ digit a (lower a i)) (lift h ∘ digit a (extend a i))
    ⟨op.program,fun _ => op.flag⟩
  keeps _ {_} _ _ := ripple_keeps _ _ _ _ _

def switches (a : Plan) := (test a).compile (scan a).tape (ref a false) (2*a.K)

theorem keep (a : Plan) : Keeps (scan a).tape (switches a).tape :=
  (test a).compile_keeps _ _ _

abbrev Wires (a : Plan) := Fin (2*a.K) ⊕ Fin (width a)

def original (a : Plan) (j : Fin (width a)) : Fin (bits a + scanEnd a) :=
  let t := (alphabet a).symm j
  field a t.1 t.2.1 t.2.2

def page (a : Plan) : Compact.Sheet (bits a) (Wires a) :=
  let e := (test a).size_ge (2*a.K)
  ⟨_, (switches a).tape,
    ⟨Sum.elim (fun i => (switches a).output (i.val,())) (lift e ∘ original a),
      lift e ∘ ref a, fun x b => ((keep a).use e x _).trans (ref_ok a x b)⟩⟩

theorem page_size (a : Plan) : (page a).size ≤ scanEnd a + 2*a.K*(5*a.d) :=
  (test a).size_le fun _ _ _ => le_rfl

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B) {o : ℕ} (fit : Fits R S a.d o)
    (v : Bool)

include ha hb fit in
theorem test_read (i : Fin (2*a.K)) :
    (page a).read (input a v R S A B) (.inl i) =
      decide (key a v R S A B (lower a i) < key a v R S A B (extend a i)) := by
  let x := input a v R S A B
  let spec (j : ℕ) (out : Unit → Bool) := out () =
    decide (key a v R S A B (lower a (ordinal a j)) < key a v R S A B (extend a (ordinal a j)))
  have step : ∀ j < 2*a.K, ∀ {l} (e : scanEnd a ≤ l) (Q : Program (bits a) l),
      Keeps (scan a).tape Q → spec j (((test a).make j e Q).bits x) := by
    intro j _ l e Q hold
    have z : Q.values x (lift e (ref a false)) = false :=
      (hold.use e x _).trans (ref_ok a x _)
    have u := borrow_lt Q _ (lift e ∘ digit a (lower a (ordinal a j)))
      (lift e ∘ digit a (extend a (ordinal a j))) x z
    dsimp only at u
    unfold x at u
    rw [hold.read,hold.read,read_digit ha hb fit v,read_digit ha hb fit v] at u
    exact u
  have e := (test a).compile_correct (scan a).tape (ref a false) x spec step i.val i.isLt
  unfold spec at e
  rw [ordinal,dif_pos i.isLt,Fin.eta] at e
  exact e

theorem source_read (x : Bits (bits a)) (i : Fin (2*a.K)) (b : Fin 4) (j : Fin a.d) :
    (page a).read x (.inr (alphabet a (i,b,j))) = (scan a).tape.values x (field a i b j) := by
  change (switches a).tape.values x
    (lift ((test a).size_ge (2*a.K)) (original a (alphabet a (i,b,j)))) = _
  rw [(keep a).use,original,Equiv.symm_apply_apply]

def rule (a : Plan) (j : Fin (width a)) : Compact.Form (Wires a) :=
  Compact.Form.both (.pin (.inl ((alphabet a).symm j).1)) (.pin (.inr j))

def emit (a : Plan) := (page a).step (Equiv.refl _) (rule a)

theorem emit_size (a : Plan) : (emit a).size ≤ (page a).size + width a*1 :=
  (page a).step_cost (Equiv.refl _) (rule a) 1 (fun _ => le_rfl)

include ha hb fit in
theorem emit_ok : (emit a).read (input a v R S A B) = words a (common a v R S A B) := by
  funext j
  obtain ⟨⟨i,b,t⟩,rfl⟩ := (alphabet a).surjective j
  simp only [emit,Compact.Sheet.step_read,rule,Compact.Form.eval_both,Compact.Form.eval_pin,
    Equiv.symm_apply_apply,words,Function.comp_apply,test_read ha hb fit v,source_read]
  by_cases good : key a v R S A B (lower a i) < key a v R S A B (extend a i)
  · rw [decide_eq_true good,Bool.true_and]
    exact congrFun (read_field ha hb fit v i good b) t
  · have e : common a v R S A B i = empty := by
      unfold common table
      unfold key at good
      simp only [if_neg good]
    have z : letter empty b = 0 := by fin_cases b <;> rfl
    rw [decide_eq_false good,Bool.false_and,e,z,Compact.binary_zero]

end Runs
end Cuts
end Fourier.Staircase.Cauchy
