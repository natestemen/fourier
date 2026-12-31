import Fourier.StaircaseProfileStart

/-!
# Conditional updates to a private length field

A nonzero row coordinate marks a live slot. One ripple comparison
against zero controls the XOR of any fixed word into a size field.
The comparison and the difference register are both uncomputed.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Toggle
open CliffordT CliffordT.Reversible CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Compare Peel

variable {n w d k : ℕ} (z : Fin n) (a : Fin w → Fin n) (mask : Bits d)

def cmp := ripple true (.nil : Program n 0) z w (fun _ => z) a
def out : Fin d → Fin (n+(0+5*w)) :=
  fun i => if mask i then (cmp z a).flag else lift (Nat.zero_le _) z

def gates := lower ((cmp z a).program.oracle le_rfl (out z a mask))

theorem gates_length :
    (gates z a mask).length ≤ 150*w + d := by
  rw [gates,Program.oracle_gates]
  have := (cmp z a).program.cost_le
  omega

theorem zero_bits (d : ℕ) : Digit.binary d 0 = blank d := by
  induction d with
  | zero => funext i; exact Fin.elim0 i
  | succ d ih =>
    funext i
    cases i using Fin.cases <;> simp [Digit.binary,ih,blank]

theorem zero_value (d : ℕ) : value (blank d) = 0 := by
  rw [← zero_bits]
  exact Digit.binary_value _ _ (by positivity)

def val (x : Bits n) : Bits d :=
  if 0 < value (x ∘ a) then mask else blank _

theorem apply (x : Bits n) (hz : x z = false) :
    eval (gates z a mask) (Mutation.ket (0+5*w) x (blank d)) =
      Mutation.ket (0+5*w) x (val a mask x) := by
  rw [gates,Mutation.ket,Mutation.ket,Program.oracle_basis]
  have first : read (.nil : Program n 0) (fun _ : Fin w => z) x = 0 := by
    change value (fun _ : Fin w => x z) = 0
    rw [hz]; exact zero_value w
  have pos : (cmp z a).program.values x (cmp z a).flag = decide (0 < value (x ∘ a)) := by
    have e := borrow_lt (.nil : Program n 0) z (fun _ => z) a x hz
    rw [first] at e
    exact e
  have low : (cmp z a).program.values x (lift (Nat.zero_le _) z) = false :=
    ((ripple_keeps _ _ _ _ _).use (Nat.zero_le _) x z).trans hz
  have eq : (cmp z a).program.addAnswer (out z a mask) x (blank d) = val a mask x := by
    funext i
    by_cases h : 0 < value (x ∘ a) <;> cases e : mask i <;>
      simp only [Program.addAnswer,Program.answer,blank,out,e,Bool.false_eq_true,if_false,
        if_true,low,pos,h,decide_true,decide_false,Bool.false_xor,val]
  rw [eq]

variable (e : Fin d ↪ Fin n) (fit : n + (0+5*w) + d ≤ n+k+1)

def circuit (fit : n + (0+5*w) + d ≤ n+k+1) :=
  Mutation.circuit e (gates z a mask) (gates z a mask) fit

theorem price :
    (circuit z a mask e fit).length ≤ 300*w + 3*d := by
  rw [circuit,Mutation.count]
  have := gates_length z a mask
  omega

theorem update (x y : Bits n) (old : x z = false) (new : y z = false)
    (read : x ∘ a = y ∘ a) (outside : SameOutside e x y)
    (diff : ∀ i, (x (e i) ^^ val a mask x i) = y (e i)) :
    eval (circuit z a mask e fit) (Digit.ket k x false) = Digit.ket k y false := by
  refine Mutation.apply e x y _ outside diff _ _ _ (apply z a mask x old) ?_
  have h := apply z a mask y new
  unfold val at *
  rw [read]
  exact h

end Fourier.Staircase.Profile.Toggle
