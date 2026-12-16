import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Oblivious amplification with a clean-source error guarantee

All maps act on complex Hilbert spaces. A launch is the restriction of
a unitary to a clean isometric embedding of the input. Reflections below
are about the *whole* image of a launch, including any raw input labels
required by the physical source test.
-/

noncomputable section
open scoped InnerProduct
open ContinuousLinearMap

namespace Fourier.Amplification

variable {E F H : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℂ F] [CompleteSpace F]
  [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- Orthogonal projection onto the range of a launch. -/
def proj (A : E →ₗᵢ[ℂ] H) : H →L[ℂ] H :=
  A.toContinuousLinearMap ∘L (A.toContinuousLinearMap)†

/-- Positive on the image, negative on its orthogonal complement. -/
def refl (A : E →ₗᵢ[ℂ] H) : H →L[ℂ] H := proj A + proj A - 1

theorem proj_self (A : E →ₗᵢ[ℂ] H) : proj A ∘L proj A = proj A := by
  unfold proj
  rw [comp_assoc, ← comp_assoc ((A.toContinuousLinearMap)†), A.adjoint_comp_self,
    one_def, id_comp]

theorem refl_isometry (A : E →ₗᵢ[ℂ] H) : Isometry (refl A) := by
  apply (refl A).isometry_iff_adjoint_comp_self.mpr
  have hs : (proj A)† = proj A := by simp [proj]
  have hi : (1 : H →L[ℂ] H)† = 1 := adjoint_id
  have hp : proj A * proj A = proj A := proj_self A
  simp only [refl, map_sub, map_add, hs, hi, ← mul_def, sub_mul, add_mul, mul_sub, mul_add,
    hp, one_mul, mul_one]
  abel

/-- Neither the hypothesis nor the conclusion refers to any choice of
a unitary extension outside the launch domain. -/
theorem projector_error {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (h : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η) :
    ‖proj A - proj B‖ ≤ 2 * η := by
  let a := A.toContinuousLinearMap
  let b := B.toContinuousLinearMap
  have ha : ‖a‖ ≤ 1 := A.norm_toContinuousLinearMap_le
  have hb : ‖b†‖ ≤ 1 := by
    rw [LinearIsometryEquiv.norm_map]
    exact B.norm_toContinuousLinearMap_le
  have hab : ‖a† - b†‖ ≤ η := by
    rw [← map_sub, LinearIsometryEquiv.norm_map]
    exact h
  have split : proj A - proj B = a ∘L (a† - b†) + (a - b) ∘L b† := by
    change a ∘L a† - b ∘L b† = _
    rw [comp_sub, sub_comp, sub_add_sub_cancel]
  rw [split, two_mul]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · exact (opNorm_comp_le _ _).trans
      ((mul_le_of_le_one_left (norm_nonneg _) ha).trans hab)
  · exact (opNorm_comp_le _ _).trans
      ((mul_le_of_le_one_right (norm_nonneg _) hb).trans h)

theorem reflection_error {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (h : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η) :
    ‖refl A - refl B‖ ≤ 4 * η := by
  have split : refl A - refl B = (proj A - proj B) + (proj A - proj B) := by
    unfold refl
    abel
  rw [split, show 4 * η = 2 * η + 2 * η by ring]
  exact (norm_add_le _ _).trans (add_le_add (projector_error h) (projector_error h))

theorem refl_norm (A : E →ₗᵢ[ℂ] H) (y : H) : ‖refl A y‖ = ‖y‖ := by
  simpa using (refl_isometry A).dist_eq y 0

theorem reflect_step {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (h : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η) (z y : H) :
    dist (refl A z) (refl B y) ≤ dist z y + 4 * η * ‖y‖ := by
  refine (dist_triangle _ (refl A y) _).trans ?_
  rw [(refl_isometry A).dist_eq]
  apply add_le_add le_rfl
  rw [dist_eq_norm_sub]
  exact (refl A - refl B).le_of_opNorm_le (reflection_error h) y

/-- The leading minus sign fixes the final phase for superposed sizes. -/
def walk (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) : ℕ → H
  | 0 => A x
  | r + 1 => -(refl A (refl J (walk A J x r)))

theorem walk_norm (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) (r : ℕ) :
    ‖walk A J x r‖ = ‖x‖ := by
  induction r with
  | zero => exact A.norm_map x
  | succ r ih => rw [walk, norm_neg, refl_norm, refl_norm, ih]

/-- Simultaneously perturb both launches. Only errors on the two respective
source spaces occur, even though the reflections act on the entire space. -/
theorem walk_error {A B : E →ₗᵢ[ℂ] H} {J K : F →ₗᵢ[ℂ] H} {η δ : ℝ}
    (ha : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η)
    (hj : ‖J.toContinuousLinearMap - K.toContinuousLinearMap‖ ≤ δ)
    (x : E) (r : ℕ) :
    dist (walk A J x r) (walk B K x r) ≤ (η + 4 * r * (η + δ)) * ‖x‖ := by
  induction r with
  | zero =>
    simp only [walk, Nat.cast_zero, mul_zero, zero_mul, add_zero, dist_eq_norm_sub]
    exact (A.toContinuousLinearMap - B.toContinuousLinearMap).le_of_opNorm_le ha x
  | succ r ih =>
    rw [walk, walk, dist_neg_neg]
    refine (reflect_step ha _ _).trans ?_
    refine (add_le_add (reflect_step hj _ _) le_rfl).trans ?_
    rw [refl_norm, walk_norm, Nat.cast_succ]
    refine (add_le_add (add_le_add ih le_rfl) le_rfl).trans ?_
    exact le_of_eq (by ring)

/-- The source-only estimate in the two-promise OAA lemma of `paper.tex`.
The target reflection is the same in both circuits. -/
theorem source_only_error {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (ha : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η)
    (J : F →ₗᵢ[ℂ] H) (x : E) (r : ℕ) :
    dist (walk A J x r) (walk B J x r) ≤ (4 * r + 1) * η * ‖x‖ := by
  have hj : ‖J.toContinuousLinearMap - J.toContinuousLinearMap‖ ≤ (0 : ℝ) := by simp
  exact (walk_error ha hj x r).trans (le_of_eq (by ring))

/-- Restrict the unitary to the complete clean source before comparing it. -/
def launch (U : H ≃ₗᵢ[ℂ] H) (I : E →ₗᵢ[ℂ] H) : E →ₗᵢ[ℂ] H :=
  U.toLinearIsometry.comp I

/-- A physical launch, zero-test reflection and actual inverse implement
the reflection used above. The inverse is applied first in operator order. -/
theorem refl_launch (U : H ≃ₗᵢ[ℂ] H) (I : E →ₗᵢ[ℂ] H) (y : H) :
    refl (launch U I) y = U (refl I (U.symm y)) := by
  let u : H →L[ℂ] H := U.toContinuousLinearEquiv
  have hc : (launch U I).toContinuousLinearMap = u ∘L I.toContinuousLinearMap := by
    ext x
    rfl
  have hu : u† = (U.symm.toContinuousLinearEquiv : H →L[ℂ] H) := U.adjoint_eq_symm
  simp only [refl, proj, hc, adjoint_comp, hu, comp_apply, add_apply, sub_apply,
    one_apply, map_sub, map_add, LinearIsometryEquiv.apply_symm_apply]
  rfl

/-- A row and a column launch in the exterior algorithm may both have
clean error η. Undo the physical row launch on the output. The ideal
walk is only required to land in the intended row image on this input.
This allows the physical source tests to include unused raw labels. -/
theorem exterior_error {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (ha : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η)
    (U V : H ≃ₗᵢ[ℂ] H) (I : F →ₗᵢ[ℂ] H)
    (hj : ‖(launch U I).toContinuousLinearMap - (launch V I).toContinuousLinearMap‖ ≤ η)
    (x : E) (y : F) (r : ℕ)
    (ideal : walk B (launch V I) x r = launch V I y) :
    dist (U.symm (walk A (launch U I) x r)) (I y) ≤ (8 * r + 2) * η * ‖x‖ := by
  have hnorm : ‖x‖ = ‖y‖ :=
    (walk_norm B (launch V I) x r).symm.trans
      ((congrArg norm ideal).trans ((launch V I).norm_map y))
  rw [← U.isometry.dist_eq _ (I y), U.apply_symm_apply]
  refine (dist_triangle _ (walk B (launch V I) x r) _).trans ?_
  have hout : dist (walk B (launch V I) x r) (U (I y)) ≤ η * ‖x‖ := by
    rw [ideal, dist_comm, dist_eq_norm_sub, hnorm]
    exact ((launch U I).toContinuousLinearMap - (launch V I).toContinuousLinearMap).le_of_opNorm_le hj y
  exact (add_le_add (walk_error ha hj x r) hout).trans (le_of_eq (by ring))


theorem proj_apply_self (A : E →ₗᵢ[ℂ] H) (x : E) : proj A (A x) = A x := by
  have h : ((A.toContinuousLinearMap)†) (A x) = x := DFunLike.congr_fun A.adjoint_comp_self x
  exact congrArg A h

private theorem step_plane (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) (y : F)
    (s α β : ℂ) (hja : proj J (A x) = s • J y) (haj : proj A (J y) = s • A x) :
    -(refl A (refl J (α • A x + β • J y))) =
      (α - 2 * s * (β + 2 * s * α)) • A x + (β + 2 * s * α) • J y := by
  simp only [refl, add_apply, sub_apply, one_apply, map_add, map_sub, map_smul,
    hja, haj, proj_apply_self]
  module

/-- The two projected overlaps are promises only on the designated input
and output. No assumption on the other singular values is required. -/
theorem walk_plane (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) (y : F) (θ : ℝ)
    (hja : proj J (A x) = (Real.sin θ : ℂ) • J y)
    (haj : proj A (J y) = (Real.sin θ : ℂ) • A x) (k : ℕ) :
    (Real.cos θ : ℂ) • walk A J x k =
      (Real.cos ((2 * (k:ℝ) + 1) * θ) : ℂ) • A x +
      (Real.sin (2 * (k:ℝ) * θ) : ℂ) • J y := by
  induction k with
  | zero => simp [walk]
  | succ k ih =>
    rw [walk, smul_neg, ← map_smul, ← map_smul, ih, step_plane A J x y _ _ _ hja haj]
    have hsin : Real.sin (2 * (k:ℝ) * θ) + 2 * Real.sin θ * Real.cos ((2 * k + 1) * θ) =
        Real.sin (2 * (k + 1) * θ) := by
      rw [Real.two_mul_sin_mul_cos, show θ - (2 * k + 1) * θ = -(2 * k * θ) by ring,
        Real.sin_neg, show θ + (2 * k + 1) * θ = 2 * (k + 1) * θ by ring]
      ring
    have hcos : Real.cos ((2 * (k:ℝ) + 1) * θ) - 2 * Real.sin θ * Real.sin (2 * (k + 1) * θ) =
        Real.cos ((2 * (k + 1) + 1) * θ) := by
      rw [Real.two_mul_sin_mul_sin,
        show θ - 2 * (k + 1) * θ = -((2 * k + 1) * θ) by ring, Real.cos_neg,
        show θ + 2 * (k + 1) * θ = (2 * (k + 1) + 1) * θ by ring]
      ring
    have hs := congrArg Complex.ofReal hsin
    have hc := congrArg Complex.ofReal hcos
    simp only [Complex.ofReal_mul, Complex.ofReal_add, Complex.ofReal_sub,
      Complex.ofReal_ofNat] at hs hc
    rw [Nat.cast_succ, hs, hc]

theorem walk_exact (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) (y : F) (θ : ℝ)
    (hja : proj J (A x) = (Real.sin θ : ℂ) • J y)
    (haj : proj A (J y) = (Real.sin θ : ℂ) • A x) (r : ℕ)
    (hθ : (2 * (r:ℝ) + 1) * θ = Real.pi / 2) (hc : Real.cos θ ≠ 0) :
    walk A J x r = J y := by
  have hi := walk_plane A J x y θ hja haj r
  rw [hθ, Real.cos_pi_div_two, show 2 * (r:ℝ) * θ = Real.pi / 2 - θ by linarith,
    Real.sin_pi_div_two_sub, Complex.ofReal_zero, zero_smul, zero_add] at hi
  exact smul_right_injective H (Complex.ofReal_ne_zero.mpr hc) hi

/-- Exact two-promise OAA from the single block identity of the paper.
The other overlap follows by taking adjoints. -/
theorem exact_oaa (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (T : E ≃ₗᵢ[ℂ] F)
    (r : ℕ) (hr : 1 ≤ r) (θ : ℝ) (hθ : θ = Real.pi / (4 * r + 2))
    (h : (J.toContinuousLinearMap)† ∘L A.toContinuousLinearMap =
      (Real.sin θ : ℂ) • (T.toContinuousLinearEquiv : E →L[ℂ] F)) (x : E) :
    walk A J x r = J (T x) := by
  apply walk_exact A J x (T x) θ
  · have hf : ((J.toContinuousLinearMap)†) (A x) = (Real.sin θ : ℂ) • T x :=
      DFunLike.congr_fun h x
    exact (congrArg J hf).trans (map_smul J _ _)
  · have hd := congrArg (fun f : E →L[ℂ] F => f†) h
    simp only [adjoint_comp, adjoint_adjoint, map_smulₛₗ, Complex.conj_ofReal,
      T.adjoint_eq_symm] at hd
    have hb : ((A.toContinuousLinearMap)†) (J (T x)) = (Real.sin θ : ℂ) • T.symm (T x) :=
      DFunLike.congr_fun hd (T x)
    rw [T.symm_apply_apply] at hb
    exact (congrArg A hb).trans (map_smul A _ _)
  · rw [hθ]
    field_simp
    ring
  · apply ne_of_gt
    apply Real.cos_pos_of_mem_Ioo
    rw [hθ]
    have hr' : (1 : ℝ) ≤ r := by exact_mod_cast hr
    constructor
    · exact lt_trans (neg_lt_zero.mpr (by positivity)) (by positivity)
    · exact div_lt_div_of_pos_left Real.pi_pos (by norm_num) (by linarith)

/-- The output is compared directly to the clean target isometry. -/
theorem two_promise_oaa {A B : E →ₗᵢ[ℂ] H} {η : ℝ}
    (ha : ‖A.toContinuousLinearMap - B.toContinuousLinearMap‖ ≤ η)
    (J : F →ₗᵢ[ℂ] H) (T : E ≃ₗᵢ[ℂ] F)
    (r : ℕ) (hr : 1 ≤ r) (θ : ℝ) (hθ : θ = Real.pi / (4 * r + 2))
    (h : (J.toContinuousLinearMap)† ∘L B.toContinuousLinearMap =
      (Real.sin θ : ℂ) • (T.toContinuousLinearEquiv : E →L[ℂ] F)) (x : E) :
    dist (walk A J x r) (J (T x)) ≤ (4 * r + 1) * η * ‖x‖ := by
  rw [← exact_oaa B J T r hr θ hθ h x]
  exact source_only_error ha J x r

end Fourier.Amplification
