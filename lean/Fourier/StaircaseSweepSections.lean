import Fourier.StaircaseSweepCover

/-!
# Simultaneous error on the whole signed input of a band pair

The controls here record only the unchanged exterior, so the estimate
can be applied to arbitrary superpositions of different exterior cuts.
It concerns the direct sum of the physical words. A shared gate
implementation must still realize this controlled action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid Strip
open CliffordT Particle.Tagged

variable {n b N p t m : ℕ} {s : Orientation} (W : Tile n)
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (ports : data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)

def errorBudget (W : Tile n) (A : W.Shapes) (d : Orientation) (N p t b : ℕ) (ε δ : ℝ) :=
  ε + ((W.meeting A d).cells:ℝ)*tol (allocation N p t b).r + δ

/-- A segment may use either a cached or a stationary implementation.
Only the two endpoint encodings are visible to the surrounding cut. -/
structure Section (c : W.Segment s) (ε δ : ℝ) where
  gates : Circuit (Site.fullSize b m)
  close : ∀ {v : W.Source s}, W.AllLines A s d v →
    dist (eval gates (W.oldState (W.view c) d fit large room (W.incoming (W.view c) v)))
      (W.newState (W.view c) d (W.roots (W.view c)) fit large room (W.process (W.view c) A d
        (W.roots (W.view c)) v)) ≤
        W.errorBudget A d N p t b ε δ * amplitudeNorm (W.incoming (W.view c) v)

abbrev Sections (W : Tile n) (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (_ports : data (allocation N p t b) ≤ m) (room : externalBits N p t b ≤ Site.fullSize b m)
    (s : Orientation) (ε δ : ℝ) :=
  ∀ c : W.Segment s, W.Section A d fit large room c ε δ

def ofAssemblies {ε δ : ℝ}
    (D : ∀ c : W.Segment s,
      W.Assembly (W.view c) A d (W.roots (W.view c)) fit large ports room ε δ) :
    W.Sections A d fit large ports room s ε δ :=
  fun c => ⟨(D c).gates,fun h => (D c).close h⟩

def leftSide (v : W.Source s) : PiLp 2 (fun _ : W.Segment s => State (Site.fullSize b m)) :=
  WithLp.toLp 2 fun c =>
    W.oldState (W.view c) d fit large room (W.incoming (W.view c) v)

def rightSide (v : W.Target s) : PiLp 2 (fun _ : W.Segment s => State (Site.fullSize b m)) :=
  WithLp.toLp 2 fun c =>
    W.newState (W.view c) d (W.roots (W.view c)) fit large room (W.outgoing (W.view c) v)

theorem left_norm (v : W.Source s) :
    ‖W.leftSide d fit large room v‖ = amplitudeNorm v := by
  apply (sq_eq_sq₀ (norm_nonneg _) (show 0 ≤ amplitudeNorm v from Real.sqrt_nonneg _)).mp
  rw [PiLp.norm_sq_eq_of_L2,← W.before_mass s]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [leftSide,WithLp.ofLp_toLp,oldState,LinearIsometry.norm_map]
  rw [EuclideanSpace.norm_sq_eq,amplitudeNorm,Real.sq_sqrt (by positivity)]

theorem right_norm (v : W.Target s) :
    ‖W.rightSide d fit large room v‖ = amplitudeNorm v := by
  apply (sq_eq_sq₀ (norm_nonneg _) (show 0 ≤ amplitudeNorm v from Real.sqrt_nonneg _)).mp
  rw [PiLp.norm_sq_eq_of_L2,amplitudeNorm,Real.sq_sqrt (by positivity),
    ← Equiv.sum_comp (W.after s) (fun i => ‖v i‖^2),Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [rightSide,WithLp.ofLp_toLp,newState,LinearIsometry.norm_map]
  rw [EuclideanSpace.norm_sq_eq]
  rfl

variable {W A d fit large ports room} {ε δ : ℝ}
    (P : W.Sections A d fit large ports room s ε δ)

def Sections.words (c : W.Segment s) := (P c).gates

def Sections.apply := Site.act (q := Site.fullSize b m) (fun c => eval (P.words c))

theorem Sections.close (ep : 0 ≤ ε) (dp : 0 ≤ δ) {v : W.Source s}
    (ok : W.AllLines A s d v) :
    dist (P.apply (W.leftSide d fit large room v))
      (W.rightSide d fit large room (W.ordinary s v)) ≤
        W.errorBudget A d N p t b ε δ * amplitudeNorm v := by
  have e : 0 ≤ W.errorBudget A d N p t b ε δ :=
    add_nonneg (add_nonneg ep (mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _))) dp
  apply le_of_sq_le_sq _ (mul_nonneg e (show 0 ≤ amplitudeNorm v from Real.sqrt_nonneg _))
  rw [PiLp.dist_sq_eq_of_L2,mul_pow,← W.before_mass s,Finset.mul_sum]
  refine Finset.sum_le_sum fun c _ => ?_
  rw [← mul_pow]
  apply pow_le_pow_left₀ dist_nonneg
  have h := (P c).close ok
  rw [W.process_eq (W.view c) ok] at h
  exact h

end Fourier.Staircase.Sweep.Tile
