import Fourier.StaircaseStripPhase
import Fourier.StaircaseStripBudget
import Fourier.StaircaseParticleMask

/-!
# Computing one factor of the column sign

Use a subtractor for the inclusive cutoff and an XOR of low bits for
length parity. The orientation may itself be in superposition.
-/

namespace Fourier.Staircase.Peel.Sign
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare
open Strip Particle

def vertical : Orientation → Bool
  | .vertical => true
  | .horizontal => false

structure Ports (n d : ℕ) where
  zero : Fin n
  flag : Fin n
  low : Fin n
  high : Word (d+1) n
  choice : Word (d+1) n

namespace Ports

variable {n d : ℕ} (p : Ports n d)
def size (d : ℕ) := 0+5*(d+1)+1+1+1+1

def test : Tests n (size d) 1 :=
  let a := ripple true (.nil : Program n 0) p.zero (d+1) p.choice p.high
  let u := a.program.snoc (.xor (lift (Nat.zero_le _) p.low) (lift (Nat.zero_le _) (p.high 0)))
  let v := u.snoc (.neg a.flag.castSucc)
  let b := v.snoc (.and (Fin.last (n+(0+5*(d+1)))).castSucc (Fin.last _))
  let c := b.snoc (.and (lift (Nat.zero_le _) p.flag) (Fin.last _))
  ⟨c,fun _ => Fin.last _⟩

theorem readout (x : Bits n) (hz : x p.zero = false) :
    p.test.tape.values x (p.test.out 0) =
      (x p.flag && ((x p.low ^^ x (p.high 0)) &&
        !decide (value (x ∘ p.choice) < value (x ∘ p.high)))) := by
  let a := ripple true (.nil : Program n 0) p.zero (d+1) p.choice p.high
  let u := a.program.snoc (.xor (lift (Nat.zero_le _) p.low) (lift (Nat.zero_le _) (p.high 0)))
  let v := u.snoc (.neg a.flag.castSucc)
  let b := v.snoc (.and (Fin.last (n+(0+5*(d+1)))).castSucc (Fin.last _))
  have h : Keeps (.nil : Program n 0) a.program := ripple_keeps _ _ _ _ _
  have ht : Keeps (.nil : Program n 0) b :=
    ((h.trans (keeps_snoc _ _) (Nat.zero_le _)).trans (keeps_snoc _ _)
      (Nat.zero_le _)).trans (keeps_snoc _ _) (Nat.zero_le _)
  have bit : a.program.values x a.flag =
      decide (value (x ∘ p.choice) < value (x ∘ p.high)) :=
    borrow_lt (.nil : Program n 0) p.zero p.choice p.high x hz
  refine (Program.values_new b (.and (lift (Nat.zero_le _) p.flag) (Fin.last _)) x).trans ?_
  change (b.values x (lift (Nat.zero_le _) p.flag) && b.values x (Fin.last _)) = _
  rw [ht.use]
  have hu : u.values x (Fin.last (n+(0+5*(d+1)))) = (x p.low ^^ x (p.high 0)) := by
    refine (Program.values_new _ _ _).trans ?_
    simp only [Op.read,h.use]
    rfl
  have hv : v.values x (Fin.last (n+(0+5*(d+1)+1))) =
      !decide (value (x ∘ p.choice) < value (x ∘ p.high)) := by
    refine (Program.values_new _ _ _).trans ?_
    exact congrArg (!·) ((Program.values_old _ _ _ _).trans bit)
  apply congrArg (x p.flag && ·)
  refine (Program.values_new _ _ _).trans ?_
  exact congrArg₂ (· && ·) ((Program.values_old _ _ _ _).trans hu) hv

theorem negative (j : ℕ) :
    (-1:ℝ)^j = if j%2 = 1 then -1 else 1 := by
  have eq := Nat.mod_add_div j 2
  conv => lhs; rw [← eq,pow_add,pow_mul]
  by_cases h : j%2 = 1
  · simp [h]
  · simp [show j%2 = 0 by omega]

theorem phase (s : Orientation) (l h t : ℕ) (le : l ≤ h) :
    sign (vertical s && ((decide ((l+2^d)%2 = 1) ^^ decide ((h+2^d)%2 = 1)) &&
      !decide (t+2^d < h+2^d))) = (Lines.factor s t l h : ℂ) := by
  cases s with
  | horizontal => simp [vertical,sign,Lines.factor,Orientation.phase]
  | vertical =>
    simp only [vertical,sign,Lines.factor,Orientation.phase,negative,
      Bool.true_and,Bool.and_eq_true,Bool.not_eq_true',decide_eq_false_iff_not,
      not_lt,Nat.add_le_add_iff_right]
    by_cases hit : h ≤ t
    · rcases (by omega : (l+2^d)%2 = 1 ∨ (l+2^d)%2 ≠ 1) with lo|lo <;>
        rcases (by omega : (h+2^d)%2 = 1 ∨ (h+2^d)%2 ≠ 1) with hi|hi
      all_goals first
        | simp [hit,lo,hi,show (h-l)%2 = 1 by omega]
        | simp [hit,lo,hi,show (h-l)%2 ≠ 1 by omega]
    · simp [hit]

theorem certified (x : Bits n) (s : Orientation) (l h t : ℕ) (le : l ≤ h)
    (hz : x p.zero = false) (vf : x p.flag = vertical s)
    (lo : x p.low = decide ((l+2^d)%2 = 1))
    (hi : x ∘ p.high = Digit.binary (d+1) (h+2^d))
    (choice : x ∘ p.choice = Digit.binary (d+1) (t+2^d))
    (hg : h < 2^d) (tg : t < 2^d) :
    sign (p.test.tape.values x (p.test.out 0)) = (Lines.factor s t l h : ℂ) := by
  have e : x (p.high 0) = decide ((h+2^d)%2 = 1) := by
    simpa [Digit.binary] using congrFun hi 0
  rw [p.readout x hz,vf,lo,e,choice,hi,
    Digit.binary_value _ _ (by rw [pow_succ]; omega),
    Digit.binary_value _ _ (by rw [pow_succ]; omega)]
  exact phase s l h t le

end Ports
end Fourier.Staircase.Peel.Sign
