import Fourier.StaircaseExchangeStation
import Fourier.StaircaseSweepWalk

/-!
# The shared open processor

Only the numerical walk and a normalized standby state are shared.
Each active geometry supplies its own packed inputs and outputs. In
particular the same schedule accepts profile-only record encodings.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Staircase.Cauchy

structure Processor (m N p r q : ℕ) where
  word : Circuit q
  engine : ∀ S : Sweep.Site m, S.Engine N p r q
  common : ∀ S, (engine S).program = word
  blank : State q
  unit : ‖blank‖ = 1
  idle : dist (eval word blank) blank ≤ tol (Sweep.allocation N p r m).r

namespace Processor

variable {m N p r q : ℕ} {a b : Frame} (D : Processor m N p r q)

def input : (w : Tick m a b) → a.Data → w.Sector → State q
  | .cell S, x, i => (D.engine S).input i x
  | .idle _, x, i => x i • D.blank

def output : (w : Tick m a b) → b.Data → w.Sector → State q
  | .cell S, y, i => (D.engine S).output i y
  | .idle _, y, i => y i • D.blank

theorem mass (w : Tick m a b) (x : a.Data) :
    (∑ i, ‖D.input w x i‖^2) = a.mass x := by
  cases w with
  | cell S =>
    refine Eq.trans ?_ (S.start_mass x)
    exact Finset.sum_congr rfl (fun i _ => congrArg (· ^ 2) ((D.engine S).norm i x))
  | idle =>
    exact Finset.sum_congr rfl (fun i _ => by simp [input,norm_smul,D.unit])

theorem accuracy (w : Tick m a b) (x : a.Data) (i : w.Sector) :
    dist (eval D.word (D.input w x i)) (D.output w (w.step x) i) ≤
      precision N p r m * ‖D.input w x i‖ := by
  cases w with
  | cell S =>
    rw [input,output,Tick.step,← D.common S]
    exact (D.engine S).acts i x
  | idle =>
    rw [input,output,Tick.step,id_eq,map_smul,dist_eq_norm_sub,← smul_sub,norm_smul,
      ← dist_eq_norm_sub,norm_smul,D.unit,mul_one,mul_comm (precision ..)]
    exact mul_le_mul_of_nonneg_left D.idle (norm_nonneg _)

variable {ι : Type} [Fintype ι] {U V : ι → Frame}

def build (T : Row m U V) : Station T q (precision N p r m) where
  word := D.word
  input x i := D.input (T i.1) (x i.1) i.2
  output y i := D.output (T i.1) (y i.1) i.2
  norm tag E x := by
    apply norm_of_sq (norm_nonneg _) (norm_nonneg _)
    rw [Hardware.pack,Control.norm_sum,measure,Fintype.sum_sigma]
    exact Finset.sum_congr rfl fun i _ => D.mass (T i) (x i)
  step x i := D.accuracy (T i.1) (x i.1) i.2

end Processor
end Fourier.Staircase.Exchange.OpenRun
