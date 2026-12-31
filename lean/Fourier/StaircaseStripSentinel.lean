import Fourier.StaircaseStripAdjust

/-!
# Blank letters do not mutate the register

The two comparison keys of a blank emission are zero and the largest
unsigned word. The latter is the exact modular underflow of the
subtractor. We reserve both values out of the endpoint range.
-/

namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Cordic Compare

namespace Delta
variable {n w : ℕ} (z : Fin n) (u v : Word w n) (x : Bits n)
    (src : value (x ∘ v) = 0)

include src in
theorem underflow : (pred z v).low x + 1 = 2^w := by
  let p := seed (.nil : Program n 0) z
  let a := lift (show 0 ≤ 0+2 by decide) ∘ v
  let b : Word w (n+(0+2)) := fun _ => zeroRef n
  have left : read p a x = 0 :=
    ((seed_keeps (.nil : Program n 0) z).read (Nat.zero_le _) x v).trans src
  have right : read p b x = 0 := by
    have e : p.values x ∘ b = Digit.binary w 0 := by
      rw [Pack.zero]
      exact funext fun _ => seed_zero _ _ _
    change value (p.values x ∘ b) = 0
    rw [e,Digit.binary_value _ _ (by positivity)]
  have eq : read p a x + 2^w * (pred z v).high x =
      (pred z v).low x + read p b x + (p.values x (oneRef n)).toNat := ripple_sub _ _ _ _ _
  have one : (p.values x (oneRef n)).toNat = 1 := by
    rw [show p.values x (oneRef n) = true from seed_one _ _ _]
    rfl
  rw [left,right,one,Result.high] at eq
  cases e : (pred z v).program.values x (pred z v).flag <;> rw [e] at eq <;>
    simp only [Bool.toNat_false,Bool.toNat_true,mul_zero,mul_one] at eq <;> omega

include src in
theorem mute (hz : x z = false) (lo : 0 < value (x ∘ u)) (hi : value (x ∘ u)+1 < 2^w)
    (after low : Bool) :
    (job z u v after low).program.answer (job z u v after low).output x = fun _ => false := by
  let p := (pred z v).program
  let ref := lift (ge w) z
  let word := lift (ge w) ∘ u
  let g := variant z v after
  let q := Test.same p ref word g
  have zero : p.values x ref = false := ((keeps z v).use _ x z).trans hz
  have diff : value (x ∘ u) ≠ value (p.values x ∘ g) := by
    cases after
    · have e : value (p.values x ∘ variant z v false) = 0 :=
        ((keeps z v).read (ge w) x v).trans src
      exact lo.ne'.trans_eq e.symm
    · have e : value (p.values x ∘ variant z v true)+1 = 2^w := underflow z v x src
      exact fun h => hi.ne ((congrArg (·+1) h).trans e)
  have flag : q.values x (Test.flag n (stage w) w) = false := by
    apply Bool.eq_false_iff.mpr
    intro e
    have eq : p.values x ∘ word = x ∘ u := funext fun j => (keeps z v).use _ x (u j)
    exact diff (congrArg value (eq.symm.trans ((Test.correct _ _ _ _ x zero).mp e)))
  funext j
  exact (mask_at q (Test.flag n (stage w) w)
    (lift (Test.ge (stage w) w) ∘ variant z v low) x j).trans (by rw [flag,Bool.false_and])

end Delta

namespace Adjust
variable {n r d : ℕ} (P : Sign.Bus n r d) (x : Bits n)
    (hz : x P.z = false) (src : value (x ∘ P.next) = 0)
    (lo : ∀ j, 0 < value (x ∘ P.hi j)) (hi : ∀ j, value (x ∘ P.hi j)+1 < 2^(d+1))

include hz src lo hi in
theorem inactive (after : Bool) :
    eval (gather P after) (Mutation.ket (Delta.size (d+1)) x (Mutation.blank (r*(d+1)))) =
      Mutation.ket (Delta.size (d+1)) x (Mutation.blank (r*(d+1))) := by
  have stay (low : Bool) :
      eval (pass P after low)
        (Mutation.ket (Delta.size (d+1)) x (Mutation.blank (r*(d+1)))) =
        Mutation.ket (Delta.size (d+1)) x (Mutation.blank (r*(d+1))) := by
    have e : Bank.answer (scan P after low) x (fun _ _ => false) = fun _ _ => false := by
      funext j l
      simp only [Bank.answer,Program.addAnswer,Bool.false_xor,scan,
        Delta.mute _ _ _ x src hz (lo j) (hi j)]
    have h := Bank.clean (scan P after low) (c := Delta.size (d+1))
      (fun _ => le_rfl) x (fun _ _ => false)
    rw [e] at h
    exact h
  rw [gather,eval_append,stay,stay]

end Adjust
end Fourier.Staircase.Peel
