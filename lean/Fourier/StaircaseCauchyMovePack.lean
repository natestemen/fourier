import Fourier.StaircaseCauchyMoveFlags

/-!
# Zeroing discarded records and sorting the surviving heights

The second sort gives a deterministic decreasing order of positive
heights even if the input representation included repeated heights.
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
namespace Move

def cleanRow (E : YoungDiagram) (u : Lane a → ℕ) (i : Lane a) : Run :=
  if Last u i ∧ Survives E (u i) then ⟨u i,drop E (u i)⟩ else ⟨0,0⟩

def positions (a : Plan) : Data a ≃ Fin (bins a * (2*a.d)) :=
  (Equiv.prodCongr (Equiv.refl _) ((Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans
    finProdFinEquiv)).trans finProdFinEquiv

def rule (a : Plan) (u : Data a) := Compact.Form.both (gate a u.1) (.pin u)
def stage (a : Plan) (hd : 0 < a.d) := (page a hd).step (positions a) (rule a)

theorem stage_cost (a : Plan) (hd : 0 < a.d) :
    (stage a hd).size ≤ endAt a + bins a*(2*a.d)*(9*a.d+6) := by
  refine (page a hd).step_cost (positions a) (rule a) _ ?_
  intro i
  rw [rule,Compact.Form.both,Compact.Form.gates,Compact.Form.gates]
  have := price a i.1
  omega

theorem stage_kept (a : Plan) (hd : 0 < a.d) :
    Keeps (scan a hd).tape (stage a hd).tape :=
  ((page a hd).layer (positions a) (rule a) _).kept

def stage_ge (a : Plan) (hd : 0 < a.d) : endAt a ≤ (stage a hd).size :=
  ((page a hd).layer (positions a) (rule a) _).ge

def point (a : Plan) (j : ℕ) : Lane a :=
  if h : j < bins a then ⟨_,h⟩ else ⟨0,by have := (capacity a).1; have := a.positive; omega⟩

def frame (a : Plan) (hd : 0 < a.d) : Arithmetic.Frame (bits a) (stage a hd).size (a.d+a.d) :=
  let p := stage a hd
  ⟨p.tape,fun j => Fin.append (fun i => p.env.source (point a j,false,i))
      (fun i => p.env.source (point a j,true,i))⟩

def finish (a : Plan) (hd : 0 < a.d) := Arithmetic.Frame.forward (keyField a)
  (Comparator.sort (depth a) id) (frame a hd) ((stage a hd).env.const false)

def rev (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) : Equiv.Perm (Lane a) :=
  Fin.revPerm.trans (Comparator.finiteRoute (key a) ((frame a hd).bits x)
    (Comparator.sort_support (depth a) id))

theorem action (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) :
    (finish a hd).bits x = Comparator.run (key a) (Comparator.sort (depth a) id)
      ((frame a hd).bits x) :=
  Arithmetic.Frame.forward_action _ _ _ _ _ ((stage a hd).env.valid _ _)

def out (a : Plan) (hd : 0 < a.d) (D E : YoungDiagram) (A : ListAt a) (inc : ℕ) (P : Changes a) :=
  cleanRow E (keys a hd D A inc P) ∘ rev a hd (input a D A inc P)

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include ha hp small endFit in
theorem unplaced (i : Lane a) (b : Bool) :
    let x := input a D A inc P
    let r := cleanRow E (keys a hd D A inc P) i
    Compare.value ((frame a hd).bits x i ∘ (if b then payField a else keyField a)) =
      number r b := by
  let x := input a D A inc P
  let l := keys a hd D A inc P
  have e : (frame a hd).bits x i ∘ (if b then payField a else keyField a) =
      fun j => (stage a hd).read x (i,b,j) := by
    funext j
    cases b <;> simp only [frame,point,dif_pos i.isLt,Fin.eta,Arithmetic.Frame.bits,
      Function.comp_apply,Bool.false_eq_true,↓reduceIte,keyField,payField,
      Fin.append_left,Fin.append_right] <;> rfl
  have h : (gate a i).eval ((page a hd).read x) = true ↔ Last l i ∧ Survives E (l i) :=
    gate_correct hd ha hp small endFit i
  dsimp only
  rw [e]
  by_cases good : Last l i ∧ Survives E (l i)
  · have g := h.mpr good
    have eq : (fun j => (stage a hd).read x (i,b,j)) =
        fun j => (page a hd).read x (i,b,j) := by
      funext j
      simp only [stage,Compact.Sheet.step_read,rule,Compact.Form.eval_both,
        Compact.Form.eval_pin,g,Bool.true_and]
    rw [eq,cleanRow,if_pos good]
    cases b
    · exact key_read hd ha hp small i
    · exact payload_read hd ha hp small endFit i good.1 good.2.1
  · have g := Bool.eq_false_iff.mpr (mt h.mp good)
    have eq : (fun j => (stage a hd).read x (i,b,j)) = fun _ => false := by
      funext j
      simp only [stage,Compact.Sheet.step_read,rule,Compact.Form.eval_both,g,Bool.false_and]
    rw [eq,cleanRow,if_neg good]
    cases b <;> simp [value_sum,number]

include ha hp small endFit in
theorem emitted (i : Lane a) (b : Bool) :
    Compare.value ((finish a hd).bits (input a D A inc P) (Fin.rev i) ∘
      (if b then payField a else keyField a)) = number (out a hd D E A inc P i) b := by
  rw [action,Comparator.routed]
  exact unplaced hd ha hp small endFit (rev a hd (input a D A inc P) i) b

include ha hp small endFit in
theorem descending : Antitone (fun i => (out a hd D E A inc P i).height) := by
  let x := input a D A inc P
  have ord : Comparator.Ordered (key a) id ((finish a hd).bits x) (bins a) := by
    rw [action]
    exact Comparator.sort_sorted _ _ Function.injective_id _
  have e (i : Lane a) : key a ((finish a hd).bits x (Fin.rev i)) =
      ((out a hd D E A inc P i).height:ℤ) :=
    congrArg Nat.cast (emitted (inc := inc) hd ha hp small endFit i false)
  intro i j le
  rcases le.eq_or_lt with eq|lt
  · rw [eq]
  dsimp only
  rw [← Int.ofNat_le,← e,← e]
  exact ord _ _ (Fin.rev_lt_rev.mpr lt) (Fin.rev i).isLt

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
