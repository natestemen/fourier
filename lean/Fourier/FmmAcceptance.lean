import Fourier.FmmGeometry
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Transduction for the rectangular Cauchy walk

The common amplification angle has a constant nonzero scale even after
rounding the descriptor count up to a power of two. Every accepted pair
has a uniform slack in the rejection probability, proved from the
one-particle isometry and the descriptor partition.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior Real ExteriorAngles
open scoped Matrix

def angle (p : Plan) := π / (4 * (p.rounds:ℝ) + 2)
def scale (p : Plan) := (p.J:ℝ) * sin (angle p)

theorem J_one (p : Plan) : 1 ≤ p.J := by
  have h := slots p
  rw [card_tags] at h
  omega

theorem J_pos (p : Plan) : 0 < (p.J:ℝ) := by exact_mod_cast J_one p

theorem angle_eq (p : Plan) : angle p = π / (16 * (p.J:ℝ) + 2) := by
  simp only [angle, Plan.rounds, Nat.cast_mul,Nat.cast_ofNat]
  ring

theorem scale_bounds (p : Plan) : 1/9 ≤ scale p ∧ scale p ≤ 5/24 := by
  have hj : 1 ≤ (p.J:ℝ) := by exact_mod_cast J_one p
  have hs : angle p ≤ π / 2 := by
    rw [angle_eq]
    exact div_le_div_of_nonneg_left pi_pos.le (by norm_num) (by linarith)
  have hp : 0 ≤ angle p := by unfold angle; positivity
  constructor
  · apply le_trans _ (mul_le_mul_of_nonneg_left (mul_le_sin hp hs) (J_pos p).le)
    rw [angle_eq]
    field_simp
    linarith
  · apply (mul_le_mul_of_nonneg_left (sin_le hp) (J_pos p).le).trans
    rw [angle_eq,← mul_div_assoc,div_le_iff₀ (by positivity)]
    linarith [mul_le_mul_of_nonneg_left CliffordT.Boolean.Arithmetic.Cordic.pi_bound (J_pos p).le]

namespace Geometry
variable {p : Plan} {X Y : Type*} [Fintype X] [Fintype Y] (G : Geometry p.d X Y)

def accept (t : Tag p.d) (i : X) (j : Y) :=
  scale p * (√(G.rowMass t j) * √(G.colMass t i)) / |gap (G.x i) (G.y j)|

theorem accept_nonneg (t : Tag p.d) (i : X) (j : Y) : 0 ≤ G.accept t i j := by
  have hn : 0 ≤ scale p := le_trans (by norm_num) (scale_bounds p).1
  unfold accept
  positivity

theorem accept_sq (t : Tag p.d) (i : X) (j : Y) :
    G.accept t i j ^ 2 = scale p ^ 2 * G.rowMass t j * G.colMass t i *
      ((gap (G.x i) (G.y j) ^ 2)⁻¹) := by
  rw [accept,div_pow,mul_pow,mul_pow,Real.sq_sqrt (row_nonneg _ _ _),
    Real.sq_sqrt (col_nonneg _ _ _),sq_abs]
  ring

variable [DecidableEq Y] {t : Tag p.d} {i : X} {j : Y}

theorem accept_bound (orth : G.matrixᴴ * G.matrix = 1) (h : G.linked t i j) :
    G.accept t i j ≤ 5/8 := by
  rw [accept,div_le_iff₀ (gap_pos h)]
  calc
    _ ≤ 5/24 * (3*Tag.floorGap t) :=
      mul_le_mul (scale_bounds _).2 (G.rectangle_bound orth h) (by positivity) (by norm_num)
    _ = 5/8 * Tag.floorGap t := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (Tag.gap_range h).1 (by norm_num)

theorem acceptance_slack (orth : G.matrixᴴ * G.matrix = 1) (h : G.linked t i j) :
    G.accept t i j ^ 2 ≤ 1/2 := by
  nlinarith only [G.accept_nonneg t i j,G.accept_bound orth h]

/-- The relative-error hypotheses concern the two unnormalized masses.
The table rounding theorem supplies them before any division. -/
theorem stable (orth : G.matrixᴴ * G.matrix = 1) (h : G.linked t i j)
    {z r c : ℝ} (hz : |z - scale p ^ 2| ≤ tol (p.b+8))
    (hr : Rel (p.u/16) (G.rowMass t j) r) (hc : Rel (p.u/16) (G.colMass t i) c) :
    Split (4*p.u) (G.accept t i j ^ 2) (1-G.accept t i j ^ 2)
      (z*r*c*((gap (G.x i) (G.y j)^2)⁻¹)) (1-z*r*c*((gap (G.x i) (G.y j)^2)⁻¹)) := by
  have e := G.acceptance_slack orth h
  rw [accept_sq] at e ⊢
  exact flag p (public_factor p (scale_bounds p).1 hz) hr hc (by positivity) e

omit [DecidableEq Y] in
/-- Entry of the overlap matrix on the unique common descriptor. -/
theorem hit_overlap (h : G.linked t i j) :
    (G.b j / √(G.colMass t i)) *
      (G.a i / √(G.rowMass t j) * (Tag.sign t * G.accept t i j)) =
        scale p * G.coeff i j := by
  have h1 := sqrt_pos.mpr (col_pos h)
  have h2 := sqrt_pos.mpr (row_pos h)
  have h3 := gap_pos h
  rw [accept,show G.coeff i j =
      Tag.sign t * (G.a i * G.b j / |gap (G.x i) (G.y j)|) by
    rw [← sign_coeff h,← mul_assoc,←sq,Tag.sign_sq,one_mul]]
  field_simp

end Geometry
end Fourier.Fmm
