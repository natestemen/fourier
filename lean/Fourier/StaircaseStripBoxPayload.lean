import Fourier.StaircaseStripBoxTest

/-!
# Compute and mask a row number and a difference

When a comparison fails, both answers vanish, even if the subtraction
underflows. The second answer alone suffices in the inverse direction.
-/

namespace Fourier.Staircase.Peel.Box
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare

def cost (w : ℕ) := Test.endAt 0 w+5*w+(w+w)
def pair (w r c : ℕ) : Bits (w+w) := Fin.append (Digit.binary w r) (Digit.binary w c)

variable {n w : ℕ} (P : Program n (Test.endAt 0 w)) (z : Fin n) (u a b : Word w n)

def payload : Job n (w+w) :=
  let e := Nat.zero_le (Test.endAt 0 w)
  let f := ripple true P (lift e z) w (lift e ∘ a) (lift e ∘ b)
  let j := Nat.le_add_right (Test.endAt 0 w) (5*w)
  let g := mask f.program (lift j (Test.flag n 0 w)) (w+w)
    (Fin.append (lift (e.trans j) ∘ u) f.digits)
  ⟨cost w,g.program,g.digits⟩

theorem payload_at (keep : Keeps (.nil : Program n 0) P) (x : Bits n) (hz : x z = false)
    (r c : ℕ) (E : Prop) [Decidable E] (he : P.values x (Test.flag n 0 w) = true ↔ E)
    (hr : E → value (x ∘ u) = r) (hc : E → value (x ∘ a) = value (x ∘ b) + c) :
    (payload P z u a b).program.answer (payload P z u a b).output x =
      if E then pair w r c else fun _ => false := by
  let e := Nat.zero_le (Test.endAt 0 w)
  let f := ripple true P (lift e z) w (lift e ∘ a) (lift e ∘ b)
  let j := Nat.le_add_right (Test.endAt 0 w) (5*w)
  let v := Fin.append (lift (e.trans j) ∘ u) f.digits
  let flag := lift j (Test.flag n 0 w)
  have k : Keeps P f.program := ripple_keeps _ _ _ _ _
  have k' := keep.trans k e
  have on : f.program.values x flag = true ↔ E := by unfold flag; rw [k.use]; exact he
  by_cases H : E
  · have eq : value (x ∘ a) + 2^w * f.high x = f.low x + value (x ∘ b) + (x z).toNat := by
      have h := ripple_sub P (lift e z) (lift e ∘ a) (lift e ∘ b) x
      dsimp only at h
      rw [keep.read,keep.read,keep.use] at h
      exact h
    have col : f.program.values x ∘ f.digits = Digit.binary w c := by
      have hi : f.low x < 2^w := value_lt _
      have ha : value (x ∘ a) < 2^w := value_lt _
      rw [hz,Bool.toNat_false,hc H,Result.high] at eq
      rw [hc H] at ha
      apply Digit.value_injective
      rw [Digit.binary_value _ _ (by omega)]
      change f.low x = c
      cases hb : f.program.values x f.flag <;> rw [hb] at eq <;>
        simp only [Bool.toNat_true,Bool.toNat_false,mul_zero,mul_one] at eq <;> omega
    have row : f.program.values x ∘ (lift (e.trans j) ∘ u) = Digit.binary w r := by
      apply Digit.value_injective
      have bound : r < 2^w := (hr H) ▸ value_lt _
      exact (k'.read _ x u).trans ((hr H).trans (Digit.binary_value _ _ bound).symm)
    rw [if_pos H]
    funext i
    refine (mask_at f.program flag v x i).trans ?_
    rw [on.mpr H,Bool.true_and]
    cases i using Fin.addCases with
    | left i => simp only [v,pair,Fin.append_left]; exact congrFun row i
    | right i => simp only [v,pair,Fin.append_right]; exact congrFun col i
  · rw [if_neg H]
    funext i
    refine (mask_at f.program flag v x i).trans ?_
    rw [Bool.eq_false_iff.mpr (mt on.mp H),Bool.false_and]

end Fourier.Staircase.Peel.Box
