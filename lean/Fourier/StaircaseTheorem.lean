import Fourier.StaircaseMachine
import Fourier.StaircaseFixed

/-!
# Theorem 1.1 of the current manuscript

This is the goal, with all quantifiers outside the construction. In
particular the program and constants are independent of both inputs.
The two norm guarantees refer to fixed physical encodings of Sₙ and
of the tableau pairs. The program receives a natural precision index,
never the real error tolerance.
-/

noncomputable section
namespace Fourier.Staircase
open CliffordT

def Result (P : Machine.Program) (G S T : ℝ) (k n : ℕ) (ε : ℝ) : Prop :=
  let p := bits ε
  let D := ((sizeBits n + p : ℕ) : ℝ)
  ∃ (q : ℕ) (h : dataBits n ≤ q) (gs : Circuit q) (time : ℕ),
    Machine.Generates P n p gs time ∧
    (time : ℝ) ≤ (n : ℝ)^(3/2 : ℝ) * (T * D^k) ∧
    (gs.length : ℝ) ≤ (n : ℝ)^(3/2 : ℝ) * (G * D^7) ∧
    (q : ℝ) ≤ n * (S * D^6) ∧
    Accurate h gs ε

def MainTheorem : Prop :=
  ∃ (P : Machine.Program) (G S T : ℝ) (k : ℕ),
    0 ≤ G ∧ 0 ≤ S ∧ 0 ≤ T ∧
    ∀ (n : ℕ), 1 ≤ n → ∀ (ε : ℝ), 0 < ε → ε ≤ 1/2 → Result P G S T k n ε

end Fourier.Staircase
