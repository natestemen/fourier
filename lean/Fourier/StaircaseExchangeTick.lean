import Fourier.StaircaseExchangeFrame

/-!
# One signed walk for every live and idle sector of a step

An occupied crossing uses the actual two diagrams, the degree
inferred from the outside assignment, and its forced-mode signs.
An idle step keeps each logical basis label as an independent tag.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Tick
open Staircase.Cauchy CliffordT

variable {N m : ℕ} {u v : Frame} (small : m ≤ 2*N) (p r : ℕ)

def enter : (w : Tick m u v) → u.Data → w.Sector → State (capacity N p r m)
  | .cell S, x, i => S.sourceState i small p r x
  | .idle _, x, i => empty (Sweep.allocation N p r m) (x i)

def leave : (w : Tick m u v) → v.Data → w.Sector → State (capacity N p r m)
  | .cell S, y, i => S.targetState i small p r y
  | .idle _, y, i => empty (Sweep.allocation N p r m) (y i)

theorem mass (w : Tick m u v) (x : u.Data) :
    (∑ i, ‖w.enter small p r x i‖^2) = u.mass x := by
  cases w with
  | cell S =>
    refine Eq.trans ?_ (S.start_mass x)
    exact Finset.sum_congr rfl fun i _ =>
      congrArg (· ^ 2) (S.source_norm i small p r x)
  | idle =>
    exact Finset.sum_congr rfl fun i _ =>
      congrArg (· ^ 2) (empty_norm _ _)

theorem accuracy (L : Synthesis.Routine) (w : Tick m u v) (x : u.Data) (i : w.Sector) :
    dist (eval (Deck.word (Sweep.allocation N p r m) L) (w.enter small p r x i))
      (w.leave small p r (w.step x) i) ≤
        tol (Sweep.allocation N p r m).r * ‖w.enter small p r x i‖ := by
  cases w with
  | cell S =>
    rw [enter,leave,step]
    exact S.deck_step i small p r L x
  | idle =>
    rw [enter,leave,step]
    exact empty_error _ L _

end Fourier.Staircase.Exchange.OpenRun.Tick
