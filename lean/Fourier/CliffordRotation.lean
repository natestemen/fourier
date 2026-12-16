import Fourier.CliffordToffoli
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Tactic.Module

/-!
# One-qubit rotations and the phase-cancelling controlled template

Angles in `rot` are half angles, so `rot a` is the conventional Ry(2a).
If a synthesized word V represents Ry(a) up to a common phase and
operator error η, the active branch X V† X V has error at most 2η
against Ry(2a). The inactive branch is exactly V† V. Both uses of V
are the same literal word, with the second run in reverse.
-/

noncomputable section
namespace Fourier.CliffordT.Rotation
open scoped ComplexConjugate

abbrev Qubit := State 1
abbrev Unitary (n : ℕ) := State n ≃ₗᵢ[ℂ] State n

def op {n : ℕ} (U : Unitary n) : State n →L[ℂ] State n :=
  U.toLinearIsometry.toContinuousLinearMap

def X : Unitary 1 := (Gate.x 0).unitary

/-- The skew matrix with rows (0,−1) and (1,0). -/
def J : Unitary 1 := eval [.phase 0 .z,.x 0]

@[simp] theorem X_apply (x : Qubit) (b : Bits 1) : X x b = x (flip 0 b) :=
  Gate.x_apply _ _ _

theorem J_apply (x : Qubit) (b : Bits 1) :
    J x b = if b 0 then x (flip 0 b) else -x (flip 0 b) := by
  rw [J,eval_cons,eval_cons,eval_nil,Gate.x_apply,Gate.phase_apply]
  cases h : b 0 <;> simp [h,Phase.value]

@[simp] theorem X_sq (x : Qubit) : X (X x) = x := by
  ext b
  simp

@[simp] theorem J_sq (x : Qubit) : J (J x) = -x := by
  ext b
  simp only [J_apply,flip_flip,flip_self,PiLp.neg_apply]
  cases b 0 <;> simp

theorem X_J (x : Qubit) : X (J x) = -J (X x) := by
  ext b
  simp only [X_apply,J_apply,flip_flip,flip_self,PiLp.neg_apply]
  cases b 0 <;> simp

private theorem J_inner (x y : Qubit) : inner ℂ (J x) y = -inner ℂ x (J y) := by
  have h := J.inner_map_map x (J y)
  rw [J_sq,inner_neg_right] at h
  exact neg_eq_iff_eq_neg.mp h

def turn (a : ℝ) (x : Qubit) : Qubit :=
  (Real.cos a : ℂ) • x + (Real.sin a : ℂ) • J x

theorem turn_add (a b : ℝ) (x : Qubit) : turn a (turn b x) = turn (a+b) x := by
  simp only [turn,map_add,map_smul,J_sq,Real.cos_add,Real.sin_add,
    Complex.ofReal_add,Complex.ofReal_sub,Complex.ofReal_mul]
  module

@[simp] theorem turn_zero (x : Qubit) : turn 0 x = x := by simp [turn]

private theorem turn_inner (a : ℝ) (x y : Qubit) :
    inner ℂ (turn a x) (turn a y) = inner ℂ x y := by
  simp only [turn,inner_add_left,inner_add_right,inner_smul_left,inner_smul_right,
    Complex.conj_ofReal,LinearIsometryEquiv.inner_map_map,J_inner]
  calc
    _ = ((Real.cos a : ℂ)^2 + (Real.sin a : ℂ)^2) * inner ℂ x y := by ring
    _ = _ := by
      rw [← Complex.ofReal_pow,← Complex.ofReal_pow,← Complex.ofReal_add,
        Real.cos_sq_add_sin_sq,Complex.ofReal_one,one_mul]

private def turnEquiv (a : ℝ) : Qubit ≃ₗ[ℂ] Qubit where
  toFun := turn a
  invFun := turn (-a)
  left_inv x := by rw [turn_add,neg_add_cancel,turn_zero]
  right_inv x := by rw [turn_add,add_neg_cancel,turn_zero]
  map_add' x y := by simp only [turn,map_add]; module
  map_smul' c x := by simp only [turn,map_smul,RingHom.id_apply]; module

def rot (a : ℝ) : Unitary 1 := (turnEquiv a).isometryOfInner (turn_inner a)

theorem rot_apply (a : ℝ) (x : Qubit) : rot a x = turn a x := rfl

theorem rot_add (a b : ℝ) (x : Qubit) : rot a (rot b x) = rot (a+b) x := turn_add a b x

@[simp] theorem rot_zero (x : Qubit) : rot 0 x = x := turn_zero x

theorem X_rot (a : ℝ) (x : Qubit) : X (rot a x) = rot (-a) (X x) := by
  simp only [rot_apply,turn,map_add,map_smul,X_J,Real.sin_neg,Real.cos_neg,Complex.ofReal_neg]
  module

theorem rot_row (a : ℝ) (x : Qubit) (b : Bits 1) :
    rot a x b = (Real.cos a : ℂ) * x b +
      (Real.sin a : ℂ) * (if b 0 then x (flip 0 b) else -x (flip 0 b)) := by
  simp [rot_apply,turn,J_apply]

private theorem difference (a b : ℝ) (x : Qubit) :
    rot a x - rot b x = ((2 * Real.sin ((a-b)/2) : ℝ) : ℂ) • J (rot ((a+b)/2) x) := by
  calc
    _ = ((Real.cos a - Real.cos b : ℝ) : ℂ) • x +
        ((Real.sin a - Real.sin b : ℝ) : ℂ) • J x := by
      simp only [rot_apply,turn,Complex.ofReal_sub]
      module
    _ = _ := by
      simp only [Real.cos_sub_cos,Real.sin_sub_sin,rot_apply,turn,map_add,map_smul,J_sq,
        Complex.ofReal_mul,Complex.ofReal_neg]
      module

theorem rot_dist (a b : ℝ) (x : Qubit) :
    dist (rot a x) (rot b x) ≤ |a-b| * ‖x‖ := by
  rw [dist_eq_norm_sub,difference,norm_smul,LinearIsometryEquiv.norm_map,
    LinearIsometryEquiv.norm_map,Complex.norm_real,Real.norm_eq_abs,abs_mul,
    abs_of_pos (by norm_num : (0:ℝ) < 2)]
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  have hs := Real.abs_sin_le_abs (x := (a-b)/2)
  rw [abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)] at hs
  linarith

/-- A certificate is on the emitted single-wire word up to one common
phase. The desired public controlled rotation has half angle a. -/
structure Certified (V : Circuit 1) (a η : ℝ) (price : ℕ) : Prop where
  cost : V.length ≤ price
  nonneg : 0 ≤ η
  approx : ∃ z : ℂ, ‖z‖ = 1 ∧ ‖op (eval V) - z • op (rot (a/2))‖ ≤ η

def branch (V : Circuit 1) (enabled : Bool) : Unitary 1 :=
  let C := if enabled then X else LinearIsometryEquiv.refl ℂ Qubit
  (((eval V).trans C).trans (eval V).symm).trans C

@[simp] theorem branch_off (V : Circuit 1) (x : Qubit) : branch V false x = x :=
  (eval V).symm_apply_apply x

theorem branch_on (V : Circuit 1) (x : Qubit) :
    branch V true x = X ((eval V).symm (X (eval V x))) := rfl

theorem Certified.error {V : Circuit 1} {a η : ℝ} {price : ℕ}
    (h : Certified V a η price) (x : Qubit) :
    dist (branch V true x) (rot a x) ≤ 2 * η * ‖x‖ := by
  obtain ⟨z,_,hz⟩ := h.approx
  have bound (v : Qubit) : dist (eval V v) (z • rot (a/2) v) ≤ η * ‖v‖ := by
    rw [dist_eq_norm_sub]
    exact ContinuousLinearMap.le_of_opNorm_le _ hz v
  have phase : X (z • rot (a/2) x) = z • rot (a/2) (X (rot a x)) := by
    rw [map_smul,X_rot,X_rot,rot_add,show a / 2 + -a = -(a/2) by ring]
  rw [branch_on,← X.isometry.dist_eq,X_sq,← (eval V).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply]
  refine (dist_triangle _ (X (z • rot (a/2) x)) _).trans ?_
  rw [X.isometry.dist_eq,phase,dist_comm (z • _)]
  have h₂ := bound (X (rot a x))
  rw [LinearIsometryEquiv.norm_map,LinearIsometryEquiv.norm_map] at h₂
  exact (add_le_add (bound x) h₂).trans_eq (by ring)

end Fourier.CliffordT.Rotation
