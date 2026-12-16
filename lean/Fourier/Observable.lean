import Fourier.Execution
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Output observables, with a finite work register discarded

The ambient complex inner product space may include an arbitrary reference.
The schedule guarantee and the promises must hold on that enlarged space.
A dyad `(x,y)` denotes |x⟩⟨y|, so its pairing with a bounded operator O is
⟪y, O x⟫. No self-adjointness or positivity assumption is required.

These are bounds on scalar readouts of specific finite decompositions.
Identifying the infimum of the decomposition masses with the trace norm,
proving duality, and packaging the result as a diamond norm for linear
channels are separate steps.
-/

noncomputable section
namespace Fourier

open Hybrid

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]

namespace Observable

/-- The usual operator pairing on a finite sum of dyads after a circuit. -/
def pairing (O : E →L[ℂ] E) (f : E → E) (pairs : List (E × E)) : ℂ :=
  (pairs.map fun p => inner ℂ (f p.2) (O (f p.1))).sum

/-- Cauchy–Schwarz gives exactly the bound required by the hybrid argument. -/
def readout (O : E →L[ℂ] E) (hO : ‖O‖ ≤ 1) : Readout E ℂ where
  out x y := inner ℂ y (O x)
  left x y z := by rw [map_sub, inner_sub_right]
  right x y z := inner_sub_left _ _ _
  bound x y := by
    refine (norm_inner_le_norm _ _).trans ?_
    rw [mul_comm ‖x‖]
    exact mul_le_mul_of_nonneg_left ((O.le_of_opNorm_le hO x).trans_eq (one_mul _))
      (norm_nonneg _)

theorem pairing_smul (a : ℂ) (O : E →L[ℂ] E) (f : E → E) (pairs : List (E × E)) :
    pairing (a • O) f pairs = a • pairing O f pairs := by
  unfold pairing
  rw [List.smul_sum]
  simp only [List.map_map, Function.comp_def,
    ContinuousLinearMap.smul_apply, inner_smul_right, smul_eq_mul]

private theorem factor (O : E →L[ℂ] E) :
    ∃ Q : E →L[ℂ] E, ‖Q‖ ≤ 1 ∧ O = (‖O‖ : ℂ) • Q := by
  by_cases hz : O = 0
  · subst O
    exact ⟨0, by simp, by simp⟩
  have h : ‖O‖ ≠ 0 := norm_ne_zero_iff.mpr hz
  refine ⟨(‖O‖ : ℂ)⁻¹ • O, ?_, (smul_inv_smul₀ (Complex.ofReal_ne_zero.mpr h) O).symm⟩
  rw [norm_smul, norm_inv, Complex.norm_of_nonneg (norm_nonneg _), inv_mul_cancel₀ h]

end Observable

open Observable

variable {n p peak calls : ℕ} {A B ε : ℝ} {price : Step E → ℕ} {ss : List (Step E)}

/-- A contraction has error at most ε in either direction, even on
nonsymmetric dyads. Inverse inputs are in the exact output image. -/
theorem Guarantee.observable_unit (h : Guarantee n p calls A B price ss peak ε)
    (O : E →L[ℂ] E) (hO : ‖O‖ ≤ 1) {pairs : List (E × E)}
    (hv : Supported ss pairs) (hm : Hybrid.mass pairs ≤ 1) :
    dist (pairing O (run ss) pairs) (pairing O (spec ss) pairs) ≤ ε ∧
    dist (pairing O ((run ss).symm ∘ spec ss) pairs) (pairing O id pairs) ≤ ε :=
  h.readout (Observable.readout O hO) hv hm

/-- The bound for an arbitrary bounded operator scales with its operator norm. -/
theorem Guarantee.observable (h : Guarantee n p calls A B price ss peak ε)
    (O : E →L[ℂ] E) {pairs : List (E × E)} (hv : Supported ss pairs)
    (hm : Hybrid.mass pairs ≤ 1) :
    dist (pairing O (run ss) pairs) (pairing O (spec ss) pairs) ≤ ‖O‖ * ε ∧
    dist (pairing O ((run ss).symm ∘ spec ss) pairs) (pairing O id pairs) ≤ ‖O‖ * ε := by
  obtain ⟨Q, hQ, eq⟩ := Observable.factor O
  obtain ⟨hf, hi⟩ := h.observable_unit Q hQ hv hm
  have scale (f : E → E) : pairing O f pairs = (‖O‖ : ℂ) • pairing Q f pairs :=
    (congrArg (fun L => pairing L f pairs) eq).trans (pairing_smul _ _ _ _)
  rw [scale, scale (spec ss), scale ((run ss).symm ∘ spec ss), scale id,
    dist_smul₀, dist_smul₀, Complex.norm_of_nonneg (norm_nonneg _)]
  exact ⟨mul_le_mul_of_nonneg_left hf (norm_nonneg _),
    mul_le_mul_of_nonneg_left hi (norm_nonneg _)⟩

/-- Forward and inverse expectations on a normalized promised state. -/
theorem Guarantee.expectation (h : Guarantee n p calls A B price ss peak ε)
    (O : E →L[ℂ] E) {x : E} (hv : Valid ss x) (hx : ‖x‖ = 1) :
    dist (inner ℂ (run ss x) (O (run ss x)))
      (inner ℂ (spec ss x) (O (spec ss x))) ≤ ‖O‖ * ε ∧
    dist (inner ℂ ((run ss).symm (spec ss x)) (O ((run ss).symm (spec ss x))))
      (inner ℂ x (O x)) ≤ ‖O‖ * ε := by
  have hs : Supported ss [(x, x)] := by simp [Supported, hv]
  have hm : Hybrid.mass [(x, x)] ≤ 1 := by simp [Hybrid.mass, hx]
  simpa only [pairing, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, Function.comp_apply, id_eq] using h.observable O hs hm

namespace Observable

/-- Expand the discarded register in an orthonormal basis indexed by ι.
The retained system E may include any reference. -/
abbrev WithWork (ι E : Type*) := PiLp 2 (fun _ : ι => E)

variable (ι : Type*) [Fintype ι]

private def workMap (O : E →L[ℂ] E) : WithWork ι E →ₗ[ℂ] WithWork ι E where
  toFun x := WithLp.toLp 2 fun i => O (x i)
  map_add' x y := by
    ext i
    exact map_add O (x i) (y i)
  map_smul' a x := by
    ext i
    exact map_smul O a (x i)

private theorem workMap_bound (O : E →L[ℂ] E) (x : WithWork ι E) :
    ‖workMap ι O x‖ ≤ ‖O‖ * ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (norm_nonneg _) (norm_nonneg _))).mp
  rw [PiLp.norm_sq_eq_of_L2, mul_pow, PiLp.norm_sq_eq_of_L2, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (O.le_opNorm (x i)) 2

/-- Apply O on the retained system and identity on the work register. -/
def lift (O : E →L[ℂ] E) : WithWork ι E →L[ℂ] WithWork ι E :=
  (workMap ι O).mkContinuous ‖O‖ (workMap_bound ι O)

theorem lift_norm_le (O : E →L[ℂ] E) : ‖lift ι O‖ ≤ ‖O‖ :=
  (lift ι O).opNorm_le_bound (norm_nonneg _) (workMap_bound ι O)

/-- Discarding work sums over matching work labels on the bra and ket. -/
theorem lift_inner (O : E →L[ℂ] E) (x y : WithWork ι E) :
    inner ℂ y (lift ι O x) = ∑ i, inner ℂ (y i) (O (x i)) :=
  PiLp.inner_apply y (lift ι O x)

variable {ι}

/-- The readout after discarding work, written entirely in coordinates of
the work basis. The retained vectors may be entangled with work. -/
def discard (O : E →L[ℂ] E) (f : WithWork ι E → WithWork ι E)
    (pairs : List (WithWork ι E × WithWork ι E)) : ℂ :=
  (pairs.map fun p => ∑ i, inner ℂ (f p.2 i) (O (f p.1 i))).sum

theorem discard_eq (O : E →L[ℂ] E) (f : WithWork ι E → WithWork ι E)
    (pairs : List (WithWork ι E × WithWork ι E)) :
    discard O f pairs = pairing (lift ι O) f pairs := by
  simp only [discard, pairing, lift_inner]

end Observable

variable {ι : Type*} [Fintype ι] {pw : Step (WithWork ι E) → ℕ}
    {sw : List (Step (WithWork ι E))}

/-- Ignoring a finite work register costs no factor depending on its dimension. -/
theorem Guarantee.discard (h : Guarantee n p calls A B pw sw peak ε)
    (O : E →L[ℂ] E) {pairs : List (WithWork ι E × WithWork ι E)}
    (hv : Supported sw pairs) (hm : Hybrid.mass pairs ≤ 1) :
    dist (Observable.discard O (run sw) pairs) (Observable.discard O (spec sw) pairs) ≤ ‖O‖ * ε ∧
    dist (Observable.discard O ((run sw).symm ∘ spec sw) pairs)
      (Observable.discard O id pairs) ≤ ‖O‖ * ε := by
  have he : 0 ≤ ε := by linarith only [h.error, budget_nonneg sw]
  have he' := mul_le_mul_of_nonneg_right (lift_norm_le ι O) he
  obtain ⟨hf, hi⟩ := h.observable (Observable.lift ι O) hv hm
  simp only [discard_eq]
  exact ⟨hf.trans he', hi.trans he'⟩

/-- The expectation of O on a pure state after discarding work. -/
def Observable.reducedExpectation (O : E →L[ℂ] E) (x : WithWork ι E) : ℂ :=
  ∑ i, inner ℂ (x i) (O (x i))

/-- The work state need not be clean in the physical output. -/
theorem Guarantee.reduced_expectation (h : Guarantee n p calls A B pw sw peak ε)
    (O : E →L[ℂ] E) {x : WithWork ι E} (hv : Valid sw x) (hx : ‖x‖ = 1) :
    dist (reducedExpectation O (run sw x)) (reducedExpectation O (spec sw x)) ≤ ‖O‖ * ε ∧
    dist (reducedExpectation O ((run sw).symm (spec sw x)))
      (reducedExpectation O x) ≤ ‖O‖ * ε := by
  have hs : Supported sw [(x, x)] := by simp [Supported, hv]
  have hm : Hybrid.mass [(x, x)] ≤ 1 := by simp [Hybrid.mass, hx]
  simpa only [Observable.discard, reducedExpectation, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, add_zero, Function.comp_apply, id_eq] using h.discard O hs hm

end Fourier
