import Fourier.StaircaseSweepSections

/-!
# From shared physical section words to a registered sweep

All register-layout hypotheses below are exact. Loading may permute
the pending addresses into the order requested by the next band pair.
The common physical word must act as each of the small section words.
The error is summed over the actual ledger, once per meeting.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open Young Strip CliffordT Particle.Tagged

variable {n b N m p t Q : ℕ} {s d : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}

structure TapeMap (n : ℕ) (s : Orientation) (Q : ℕ) where
  encode : ∀ {u : Frontier} {cs : List Cell}, Reachable n u cs → (grid s).Cut u cs ↪ Bits Q

namespace TapeMap
variable (E : TapeMap n s Q)
def atCut {a : Frontier} {cs : List Cell} (av : Reachable n a cs) (x : Space s a cs) :=
  Code.encode (E.encode av) (WithLp.toLp 2 x)

def placed (reach : Reachable n a xs) (v : GroupN n → ℂ) :=
  E.atCut reach (anyCut s reach v)

variable (W : Tile n) (order : xs.Perm (W.cells ++ W.rest)) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (ports : data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)
    (ε δ : ℝ)

structure Shared where
  words : W.Sections A d fit large ports room s ε δ
  load : Circuit Q
  core : Circuit Q
  unload : Circuit Q
  join : PiLp 2 (fun _ : W.Segment s => State (Site.fullSize b m)) → State Q
  isometry : Isometry join
  starts : ∀ (av : Reachable n W.entry xs) (x : Space s W.entry xs), eval load (E.atCut av x) =
    join (W.leftSide d fit large room (wire s W.entry order x))
  runs : ∀ u, eval core (join u) = join (words.apply u)
  stops : ∀ y : W.Target s, eval unload (E.atCut W.finish y) = join (W.rightSide d fit large room y)

variable {E W order A d fit large ports room ε δ}

def Shared.gates (D : E.Shared W order A d fit large ports room ε δ) :=
  D.load ++ D.core ++ reverse D.unload

theorem physical_norm (av : Reachable n a xs) (s : Orientation) (v : GroupN n → ℂ) :
    amplitudeNorm (anyCut s av v) = amplitudeNorm v := by
  apply congrArg Real.sqrt
  apply Complex.ofReal_injective
  rw [Complex.ofReal_sum,Complex.ofReal_sum]
  have eq (x : ℂ) : ((‖x‖^2:ℝ):ℂ) = conj x * x := by
    rw [mul_comm,Complex.mul_conj,Complex.normSq_eq_norm_sq]
  simp only [eq,anyCut_unitary]

private theorem undo_dist {j : ℕ} (U : Circuit j) (x y : State j) :
    dist (eval (reverse U) x) y = dist x (eval U y) := by
  rw [eval_reverse,← (eval U).isometry.dist_eq ((eval U).symm x) y,
    LinearIsometryEquiv.apply_symm_apply]

theorem Shared.close (D : E.Shared W order A d fit large ports room ε δ)
    (eps : 0 ≤ ε) (del : 0 ≤ δ) (av : Reachable n W.entry xs) {v : GroupN n → ℂ}
    (ok : W.AllLines A s d (anyCut s W.reach v)) :
    dist (eval D.gates (E.placed av v)) (E.placed W.finish v) ≤
      W.errorBudget A d N p t b ε δ * amplitudeNorm v := by
  have h : W.ordinary s (anyCut s W.reach v) = anyCut s W.finish v :=
    transfer_apply s W.reach W.route (List.Perm.refl _) v
  have result := D.words.close eps del ok
  rw [h,physical_norm] at result
  rw [gates,placed,placed,eval_append,undo_dist,eval_append,D.starts,D.stops,
    relist av W.reach order v,D.runs,D.isometry.dist_eq]
  exact result

end TapeMap
end Fourier.Staircase.Sweep
