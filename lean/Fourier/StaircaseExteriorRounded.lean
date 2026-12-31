import Fourier.StaircaseExteriorTagged
import Fourier.StaircaseParticleRounded

/-!
# Exterior error with distinct arithmetic and synthesis promises

This version allows the one-lane reference to use rounded table entries.
Only the occupied source columns are compared to the exact mass formulas.
The synthesized word is compared to the tensor of the rounded references
on the entire joint bank. Four extra requested bits absorb both charges.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Tagged
open FiniteExterior CliffordT CliffordT.Antisym Exterior Exterior.Padding Exterior.Batch
open Fmm.Square.Pulse (atLabel isometry)
variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    {q t : ℕ} {a : Plan}

def guarded (a : Plan) := a.round.guarded.guarded.guarded
def arithmetic (a : Plan) : ℝ := ((a.d:ℝ)+2)*Fmm.Gate.allowance (guarded a)
def synthesis (a : Plan) : ℝ := a.round.K*arithmetic a

theorem final_depth (a : Plan) : (guarded a).D ≤ 16*a.D := by
  have := a.depth_round
  have := a.round.guard_depth
  have := a.round.guarded.guard_depth
  have := a.round.guarded.guarded.guard_depth
  unfold guarded
  omega

theorem arithmetic_nn (a : Plan) : 0 ≤ arithmetic a := by
  unfold arithmetic Fmm.Gate.allowance Plan.δ Plan.u tol
  positivity

private theorem guard_ratio (a : Plan) :
    15*Fmm.Gate.allowance a.guarded ≤ 8*Fmm.Gate.allowance a := by
  have h := a.guarded_level
  have t : 0 ≤ ((a.b:ℝ)+1)*a.δ := by unfold Plan.δ tol; positivity
  unfold Fmm.Gate.allowance at h ⊢
  linarith only [h,t]

theorem estimate (a : Plan) :
    a.launches*synthesis a + a.round.K*((8*(a.rounds:ℝ)+2)*arithmetic a) ≤
      particleBudget a := by
  have h : 3*Fmm.Gate.allowance (guarded a) ≤ Fmm.Gate.allowance a.round.guarded := by
    have nn : 0 ≤ Fmm.Gate.allowance (guarded a) := by
      unfold Fmm.Gate.allowance Plan.δ Plan.u tol
      positivity
    unfold guarded at nn ⊢
    linarith only [nn,guard_ratio a.round.guarded,guard_ratio a.round.guarded.guarded]
  have t := mul_le_mul_of_nonneg_left h
    (show 0 ≤ (a.launches:ℝ)*((a.d:ℝ)+2)*a.round.K by positivity)
  have s : 0 ≤ (a.round.K:ℝ)*arithmetic a :=
    mul_nonneg (Nat.cast_nonneg _) (arithmetic_nn a)
  apply le_trans _ a.round.guarded_walk
  change _ ≤ (a.launches:ℝ)*((a.d:ℝ)+2)*(a.round.K * Fmm.Gate.allowance a.round.guarded)
  unfold synthesis arithmetic Plan.launches at *
  push_cast at *
  linarith only [t,s]

variable (fit : data a ≤ q) (r l : Circuit q)

def Rounded (cap : t ≤ a.K) (w : Circuit q) (f : Y ↪ Lane a t)
    (target : Matrix (Lane a t) Y ℂ) : Prop :=
  ∃ U : Op (Lane a t), Uᴴ * U = 1 ∧
    (∀ x, dist ((U * atLabel f).toEuclideanLin x) (target.toEuclideanLin x) ≤
      arithmetic a * ‖x‖) ∧
    Runs (view fit cap) (view fit cap) w (extend (2^a.height) U) (synthesis a)

variable (G : Fmm.Geometry a.d X Y) (cx : Fintype.card X ≤ a.K) (cy : Fintype.card Y ≤ a.K)
    (same : Fintype.card Y = Fintype.card X)

def colLaunch := atLabel (signals a cx cy (Fintype.card X)) * Fmm.uniform a G.right
def rowLaunch := atLabel (signals a cx cy (Fintype.card X)) * Fmm.uniform a G.left

theorem overlap :
    (rowLaunch G cx cy)ᴴ * colLaunch G cx cy = (Real.sin (Fmm.angle a) : ℂ) • G.matrix := by
  rw [rowLaunch,colLaunch,Matrix.conjTranspose_mul,Matrix.mul_assoc,
    ← Matrix.mul_assoc (atLabel _)ᴴ,isometry _ (signals a cx cy _).injective,Matrix.one_mul]
  ext i j
  rw [Fmm.uniform_mul,Matrix.smul_apply]
  simp only [G.packet_overlap,Finset.sum_ite_eq,Finset.mem_univ,if_true,
    Fmm.Geometry.matrix,Matrix.of_apply,smul_eq_mul,← Complex.ofReal_mul]
  unfold Fmm.scale
  have := Fmm.J_pos a
  congr 1
  field_simp

variable {fit r l G cx cy}

theorem acts_rounded (orth : G.matrixᴴ * G.matrix = 1)
    (hr : Rounded fit cx r (source a same) (colLaunch G cx cy))
    (hl : Rounded fit cx l (source a (X := X) rfl) (rowLaunch G cx cy)) :
    Acts a fit cy cx (device a fit r l).particles G.matrix := by
  obtain ⟨U,hu,up,ur⟩ := hr
  obtain ⟨V,hv,vp,vl⟩ := hl
  have hs := isometry _ (signals a cx cy (Fintype.card X)).injective
  have hd : (colLaunch G cx cy)ᴴ * colLaunch G cx cy = 1 :=
    product_iso hs (Fmm.uniform_iso _ (G.right_dot orth))
  have hh : (rowLaunch G cx cy)ᴴ * rowLaunch G cx cy = 1 :=
    product_iso hs (Fmm.uniform_iso _ G.left_dot)
  have v : (device a fit r l).packet.Implements (view fit cx) U V
      (atLabel (source a same)) (atLabel (source a (X := X) rfl)) (synthesis a) :=
    ⟨hu,hv,isometry _ (source a same).injective,isometry _ (source a rfl).injective,
      ur,vl,(tests a false).padded _ fit fit _ false (fired a cx same false),
      (tests a true).padded _ fit fit _ true (fired a cx (X := X) rfl true)⟩
  have e := v.rounded_live hd hh a orth (overlap G cx cy) (arithmetic_nn a) up vp
    (I := tuples fit (labels a cy)) (O := tuples fit (labels a cx))
    (aligned_port a fit fit (bank a cx) cy _ (aligned a cx same cy fit))
    (aligned_port a fit fit (bank a cx) cx _ (aligned a cx rfl cx fit))
  exact e.weaken (estimate a)

open DiagramWindow

variable {R S : YoungDiagram} (c : Compatible R S) (w : (window c).Placement a)

set_option maxHeartbeats 800000 in
theorem placed_rounded
    (hr : Rounded fit w.size r (source a (count c)) (colLaunch (geometry c w) w.size (input_cap c w)))
    (hl : Rounded fit w.size l (source a (X := (window c).X) rfl)
      (rowLaunch (geometry c w) w.size (input_cap c w)))
    {h : ℕ} (le : Fintype.card (window c).Forced ≤ h) (hk : residual c h ≤ a.K)
    (x : Exterior.Space ((window c).In h)) :
    dist (eval (circuit fit r l) (entry c le w fit hk x))
      (exit c le w fit hk (((window c).block h).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have orth : (geometry c w).matrixᴴ * (geometry c w).matrix = 1 :=
    (w.strict (windowNodes c) (windowWeights c)).orthogonal.1
  exact placed_error c le w fit (acts_rounded (count c) orth hr hl) hk x

end Fourier.Staircase.Particle.Tagged
