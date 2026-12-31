import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Public call parameters and weights for the recursion in the current paper. -/

namespace Fourier.Staircase

inductive Kind where
  | fourier | perm | gather | exchange
  deriving DecidableEq, Repr

structure Call where
  kind : Kind
  width : ℕ
  ambient : ℕ
  deriving DecidableEq, Repr

def M : ℕ := 2^70

def Call.Valid (c : Call) : Prop := 1 ≤ c.width ∧ c.width ≤ c.ambient

noncomputable def Call.weight (c : Call) : ℝ :=
  match c.kind with
  | .fourier => 4 * (c.width : ℝ) ^ (3/2 : ℝ)
  | .perm => (c.ambient : ℝ) ^ (3/10 : ℝ) * (c.width : ℝ) ^ (6/5 : ℝ)
  | .gather => (c.ambient : ℝ) ^ (3/10 : ℝ) * (c.width : ℝ) ^ (6/5 : ℝ) / 20
  | .exchange => (c.ambient : ℝ) ^ (3/10 : ℝ) * (c.width : ℝ) ^ (6/5 : ℝ) / 100

end Fourier.Staircase
