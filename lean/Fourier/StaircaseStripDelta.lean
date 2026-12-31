import Fourier.StaircaseStripPack

/-!
# Forward and reverse comparisons for an emitted coordinate

The forward mask tests for an upper endpoint t. The return mask tests
for t-1. In either direction the two payloads XOR to the same string.
The masks also work when the selected interval becomes empty.
-/

namespace Fourier.Staircase.Peel.Delta
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Cordic Compare

variable {n w : ℕ} (z : Fin n) (u v : Word w n)
def stage (w : ℕ) := 0+2+5*w
def size (w : ℕ) := Test.endAt (stage w) w+w
theorem ge (w : ℕ) : 0 ≤ stage w := Nat.zero_le _

def pred : Result n (stage w) w :=
  ripple true (seed .nil z) (oneRef n) w
    (lift (show 0 ≤ 0+2 by decide) ∘ v) (fun _ => zeroRef n)

theorem keeps : Keeps (.nil : Program n 0) (pred z v).program :=
  (seed_keeps _ _).trans (ripple_keeps _ _ _ _ _) (Nat.zero_le _)

theorem decrement (x : Bits n) (t : ℕ) (big : 0 < t)
    (src : value (x ∘ v) = t) : (pred z v).low x = t-1 := by
  let p := seed (.nil : Program n 0) z
  let a := lift (show 0 ≤ 0+2 by decide) ∘ v
  let b : Word w (n+(0+2)) := fun _ => zeroRef n
  have left : read p a x = t := ((seed_keeps (.nil : Program n 0) z).read (Nat.zero_le _) x v).trans src
  have right : read p b x = 0 := by
    have e : p.values x ∘ b = Digit.binary w 0 := by
      rw [Pack.zero]
      exact funext fun _ => seed_zero _ _ _
    change value (p.values x ∘ b) = 0
    rw [e,Digit.binary_value _ _ (by positivity)]
  have eq : read p a x + 2^w * (pred z v).high x =
      (pred z v).low x + read p b x + (p.values x (oneRef n)).toNat := ripple_sub _ _ _ _ _
  have hi : (pred z v).low x < 2^w := value_lt _
  have one : (p.values x (oneRef n)).toNat = 1 := by rw [show p.values x (oneRef n) = true from seed_one _ _ _]; rfl
  rw [left,right,one,Result.high] at eq
  cases e : (pred z v).program.values x (pred z v).flag <;> rw [e] at eq <;>
    simp only [Bool.toNat_false,Bool.toNat_true,mul_zero,mul_one] at eq <;> omega

def variant (after : Bool) : Word w (n+stage w) :=
  if after then (pred z v).digits else lift (ge w) ∘ v

def job (after low : Bool) : Job n w :=
  let q := Test.same (pred z v).program (lift (ge w) z) (lift (ge w) ∘ u) (variant z v after)
  let o := mask q (Test.flag _ _ _) w (lift (Test.ge (stage w) w) ∘ variant z v low)
  ⟨size w,o.program,o.digits⟩

variable (x : Bits n) (t : ℕ) (big : 0 < t) (src : value (x ∘ v) = t)

include big src in
theorem variant_ok (after : Bool) :
    (pred z v).program.values x ∘ variant z v after =
      Digit.binary w (if after then t-1 else t) := by
  have lt : t < 2^w := src ▸ value_lt _
  apply Digit.value_injective
  cases after
  · exact (((keeps z v).read (ge w) x v).trans src).trans (Digit.binary_value w t lt).symm
  · exact (decrement z v x t big src).trans (Digit.binary_value w (t-1) (by omega)).symm

include big src in
theorem output (hz : x z = false) (after low : Bool) :
    (job z u v after low).program.answer (job z u v after low).output x =
      if value (x ∘ u) = (if after then t-1 else t)
      then Digit.binary w (if low then t-1 else t) else fun _ => false := by
  let p := (pred z v).program
  let ref := lift (ge w) z
  let hi := lift (ge w) ∘ u
  let g := variant z v after
  let q := Test.same p ref hi g
  have zero : p.values x ref = false := ((keeps z v).use _ x z).trans hz
  have eq : p.values x ∘ hi = x ∘ u := funext fun j => (keeps z v).use _ x (u j)
  have flags : q.values x (Test.flag n (stage w) w) = true ↔
      value (x ∘ u) = (if after then t-1 else t) := by
    rw [show q = Test.same p ref hi g by rfl,Test.correct _ _ _ _ x zero,eq,
      show p.values x ∘ g = _ from variant_ok z v x t big src after,
      ← Digit.value_injective.eq_iff,Digit.binary_value]
    have lt : t < 2^w := src ▸ value_lt _
    split <;> omega
  funext j
  have bit : q.values x (lift (Test.ge (stage w) w) (variant z v low j)) =
      Digit.binary w (if low then t-1 else t) j :=
    ((Test.keeps p ref hi g).use _ x _).trans (congrFun (variant_ok z v x t big src low) j)
  have action := mask_at q (Test.flag n (stage w) w)
    (lift (Test.ge (stage w) w) ∘ variant z v low) x j
  rw [Function.comp_apply,bit] at action
  refine action.trans ?_
  by_cases e : value (x ∘ u) = (if after then t-1 else t)
  · rw [flags.mpr e,Bool.true_and,if_pos e]
  · rw [Bool.eq_false_iff.mpr (mt flags.mp e),Bool.false_and,if_neg e]

end Fourier.Staircase.Peel.Delta
