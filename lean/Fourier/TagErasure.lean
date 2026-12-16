import Fourier.OneBox
import Fourier.Amplification

/-!
# Coherent tag erasure for a one-box induction block

The retained-tag launch correlates a tag with the corresponding columns
of the one-box unitary. Projecting onto a uniform tag gives the whole
unitary at a common scale. A second flag adjusts the overlap to the
exact angle required by oblivious amplification.
-/

noncomputable section
namespace Fourier.Young.OneBox
open Contents ContinuousLinearMap
open scoped Classical ComplexConjugate Matrix InnerProduct

variable {n : ℕ} (μ : Shape n)

abbrev Tagged := Fin (n+1) × Destination μ
abbrev InSpace := EuclideanSpace ℂ (Source μ)
abbrev OutSpace := EuclideanSpace ℂ (Destination μ)
abbrev TagSpace := EuclideanSpace ℂ (Tagged μ)

/-- Preserve the incoming tag through the controlled change of basis. -/
def retained : Matrix (Tagged μ) (Source μ) ℂ :=
  Matrix.of fun a u => if a.1 = u.1 then matrix μ a.2 u else 0

def amplitude (n : ℕ) : ℝ := (Real.sqrt ((n:ℝ) + 1))⁻¹

/-- Ideal target with the uniform tag prepared. -/
def uniform : Matrix (Tagged μ) (Destination μ) ℂ :=
  Matrix.of fun a b => if a.2 = b then (amplitude n : ℂ) else 0

theorem retained_columns : (retained μ)ᴴ * retained μ = 1 := by
  ext u v
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  have h := congrArg (fun m => m u v) (columns μ)
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply] at h
  by_cases htag : u.1 = v.1
  · simpa [retained, Matrix.conjTranspose_apply, ite_mul, mul_ite, htag,
      Finset.sum_ite_irrel] using h
  · have hne : u ≠ v := by rintro rfl; exact htag rfl
    simp [retained, Matrix.conjTranspose_apply, mul_ite, Ne.symm htag,
      Finset.sum_ite_irrel, hne]

private theorem normalization :
    ((n:ℂ) + 1) * ((amplitude n : ℂ) * (amplitude n : ℂ)) = 1 := by
  have h : ((n:ℝ) + 1) * (amplitude n * amplitude n) = 1 := by
    rw [amplitude, ← sq, inv_pow, Real.sq_sqrt (by positivity), mul_inv_cancel₀ (by positivity)]
  exact_mod_cast h

theorem uniform_columns : (uniform μ)ᴴ * uniform μ = 1 := by
  ext a b
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  by_cases h : a = b
  · subst b
    simpa [uniform, Matrix.conjTranspose_apply, ite_mul, mul_ite,
      Complex.star_def, Matrix.one_apply] using normalization (n := n)
  · simp [uniform, Matrix.conjTranspose_apply, mul_ite, h, Ne.symm h]

/-- The scaled block identity, before adding the attenuation flag. -/
theorem uniform_retained : (uniform μ)ᴴ * retained μ = (amplitude n : ℂ) • matrix μ := by
  ext b u
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  simp [uniform, retained, Matrix.conjTranspose_apply, apply_ite (starRingEnd ℂ),
    ite_mul, mul_ite, Finset.sum_ite_irrel]

variable {ι κ σ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]

private theorem matrix_comp (B : Matrix σ κ ℂ) (A : Matrix κ ι ℂ)
    (x : EuclideanSpace ℂ ι) :
    B.toEuclideanLin (A.toEuclideanLin x) = (B * A).toEuclideanLin x := by
  simp [Matrix.toEuclideanLin, Matrix.toLpLin_apply, Matrix.mulVec_mulVec]

private def iso (A : Matrix κ ι ℂ) (h : Aᴴ * A = 1) :
    EuclideanSpace ℂ ι →ₗᵢ[ℂ] EuclideanSpace ℂ κ :=
  A.toEuclideanLin.isometryOfInner (by
    intro x y
    rw [← LinearMap.adjoint_inner_right, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
      matrix_comp, h]
    simp [Matrix.toEuclideanLin])

/-- The full induction transform on complex amplitudes. -/
def unitary : InSpace μ ≃ₗᵢ[ℂ] OutSpace μ :=
  LinearIsometryEquiv.ofSurjective (iso _ (columns μ)) (by
    intro y
    refine ⟨(matrix μ)ᴴ.toEuclideanLin y, ?_⟩
    change (matrix μ).toEuclideanLin _ = _
    rw [matrix_comp, rows]
    simp [Matrix.toEuclideanLin])

theorem unitary_apply (x : InSpace μ) :
    unitary μ x = WithLp.toLp 2 (matrix μ *ᵥ x.ofLp) :=
  Matrix.toLpLin_apply 2 2 (matrix μ) x

def launch : InSpace μ →ₗᵢ[ℂ] TagSpace μ := iso _ (retained_columns μ)
def readout : OutSpace μ →ₗᵢ[ℂ] TagSpace μ := iso _ (uniform_columns μ)

/-- The i-th retained slice acts only on input amplitudes with tag i. -/
theorem launch_apply (x : InSpace μ) (i : Fin (n+1)) (a : Destination μ) :
    launch μ x (i,a) = ∑ P : Tableau μ, matrix μ a (i,P) * x (i,P) := by
  change (retained μ *ᵥ x.ofLp) (i,a) = _
  rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
  simp [retained, ite_mul, Finset.sum_ite_irrel]

theorem readout_apply (y : OutSpace μ) (i : Fin (n+1)) (a : Destination μ) :
    readout μ y (i,a) = (amplitude n : ℂ) * y a := by
  change (uniform μ *ᵥ y.ofLp) (i,a) = _
  rw [Matrix.mulVec, dotProduct]
  simp [uniform, ite_mul]

/-- The adjoint of the uniform readout erases all tags with the same
amplitude. This equality of linear maps applies to arbitrary inputs. -/
theorem overlap :
    ((readout μ).toContinuousLinearMap)† ∘L (launch μ).toContinuousLinearMap =
      (amplitude n : ℂ) • ((unitary μ).toContinuousLinearEquiv : InSpace μ →L[ℂ] OutSpace μ) := by
  apply ContinuousLinearMap.ext
  intro x
  change (((uniform μ).toEuclideanLin.toContinuousLinearMap)†) ((retained μ).toEuclideanLin x) =
    (amplitude n : ℂ) • (matrix μ).toEuclideanLin x
  rw [← LinearMap.adjoint_toContinuousLinearMap,
    ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
  change (uniform μ)ᴴ.toEuclideanLin ((retained μ).toEuclideanLin x) = _
  rw [matrix_comp, uniform_retained, map_smul]
  rfl

/-! ## The public angle and attenuation -/

def rounds (n : ℕ) := ⌈Real.sqrt ((n:ℝ) + 1)⌉₊
def angle (n : ℕ) := Real.pi / (4 * (rounds n : ℝ) + 2)
def attenuation (n : ℕ) := Real.sqrt ((n:ℝ) + 1) * Real.sin (angle n)

theorem rounds_bounds (n : ℕ) :
    Real.sqrt ((n:ℝ) + 1) ≤ (rounds n : ℝ) ∧
    (rounds n : ℝ) < Real.sqrt ((n:ℝ) + 1) + 1 :=
  ⟨Nat.le_ceil _, Nat.ceil_lt_add_one (by positivity)⟩

theorem rounds_pos (n : ℕ) : 1 ≤ rounds n := by
  have h : (0:ℝ) < rounds n := lt_of_lt_of_le (by positivity) (rounds_bounds n).1
  exact_mod_cast h

private theorem sin_small {x : ℝ} (hx : 0 ≤ x) (h : x ≤ 1) : Real.sin x ≤ x := by
  have e := le_of_abs_le (Real.sin_bound (show |x| ≤ 1 by rwa [abs_of_nonneg hx]))
  rw [abs_of_nonneg hx] at e
  have hp : x ^ 4 ≤ x ^ 3 := pow_le_pow_of_le_one hx h (by decide)
  linarith only [e, hp, pow_nonneg hx 3]

theorem attenuation_bounds (n : ℕ) : 0 ≤ attenuation n ∧ attenuation n ≤ 1 := by
  have hc := (rounds_bounds n).1
  have hr : (1:ℝ) ≤ rounds n := by exact_mod_cast rounds_pos n
  have hpos : 0 < 4 * (rounds n : ℝ) + 2 := by positivity
  have hθ : 0 ≤ angle n := by unfold angle; positivity
  have hπ : angle n ≤ Real.pi := div_le_self Real.pi_pos.le (by linarith)
  have hone : angle n ≤ 1 := (div_le_iff₀ hpos).mpr (by linarith [Real.pi_le_four])
  unfold attenuation
  refine ⟨mul_nonneg (by positivity) (Real.sin_nonneg_of_nonneg_of_le_pi hθ hπ), ?_⟩
  refine (mul_le_mul_of_nonneg_left (sin_small hθ hone) (Real.sqrt_nonneg _)).trans ?_
  unfold angle
  rw [← mul_div_assoc, div_le_iff₀ hpos]
  linarith only [hc, mul_le_mul_of_nonneg_left Real.pi_le_four (Real.sqrt_nonneg ((n:ℝ)+1))]

theorem attenuation_scale (n : ℕ) : attenuation n * amplitude n = Real.sin (angle n) := by
  have h : Real.sqrt ((n:ℝ)+1) ≠ 0 := by positivity
  rw [attenuation, amplitude, mul_right_comm, mul_inv_cancel₀ h, one_mul]

/-! ## Overlap after attenuation and the amplified map -/

abbrev WithFlag := PiLp 2 (fun _ : Bool => TagSpace μ)

private def flagMap (a b : ℝ) : TagSpace μ →ₗ[ℂ] WithFlag μ where
  toFun x := WithLp.toLp 2 fun z => if z then (a : ℂ) • x else (b : ℂ) • x
  map_add' x y := by
    ext z
    cases z <;> simp [smul_add]
  map_smul' c x := by
    ext z
    cases z <;> simp [smul_comm _ c]

private theorem flag_inner (a b c d : ℝ) (x y : TagSpace μ) :
    inner ℂ (flagMap μ a b x) (flagMap μ c d y) =
      ((a*c + b*d : ℝ) : ℂ) * inner ℂ x y := by
  rw [PiLp.inner_apply, Fintype.sum_bool]
  change inner ℂ ((a : ℂ) • x) ((c : ℂ) • y) +
    inner ℂ ((b : ℂ) • x) ((d : ℂ) • y) = _
  simp only [inner_smul_left, inner_smul_right, Complex.conj_ofReal,
    Complex.ofReal_add, Complex.ofReal_mul]
  ring

private def flag (a b : ℝ) (h : a^2 + b^2 = 1) : TagSpace μ →ₗᵢ[ℂ] WithFlag μ :=
  (flagMap μ a b).isometryOfInner (fun x y => by
    rw [flag_inner, ← sq, ← sq, h, Complex.ofReal_one, one_mul])

private theorem flag_norm (n : ℕ) :
    attenuation n ^ 2 + Real.sqrt (1 - attenuation n ^ 2) ^ 2 = 1 := by
  obtain ⟨ha, hb⟩ := attenuation_bounds n
  have hs : attenuation n ^ 2 ≤ 1 := by
    simpa using pow_le_pow_left₀ ha hb 2
  rw [Real.sq_sqrt (sub_nonneg.mpr hs), add_sub_cancel]

/-- Give the successful flag the amplitude a = √(n+1) sin θ. -/
def flaggedLaunch : InSpace μ →ₗᵢ[ℂ] WithFlag μ :=
  (flag μ (attenuation n) (Real.sqrt (1 - attenuation n ^ 2)) (flag_norm n)).comp
    (launch μ)

/-- The successful subspace has flag true and the uniform tag. -/
def flaggedReadout : OutSpace μ →ₗᵢ[ℂ] WithFlag μ :=
  (flag μ 1 0 (by norm_num)).comp (readout μ)

private theorem flagged_inner (x : InSpace μ) (y : OutSpace μ) :
    inner ℂ (flaggedReadout μ y) (flaggedLaunch μ x) =
      (attenuation n : ℂ) * inner ℂ (readout μ y) (launch μ x) := by
  change inner ℂ (flagMap μ 1 0 (readout μ y))
    (flagMap μ (attenuation n) (Real.sqrt (1 - attenuation n ^ 2)) (launch μ x)) = _
  rw [flag_inner, one_mul, zero_mul, add_zero]

/-- The overlap used by the two-promise amplification theorem. -/
theorem attenuated_overlap :
    ((flaggedReadout μ).toContinuousLinearMap)† ∘L (flaggedLaunch μ).toContinuousLinearMap =
      (Real.sin (angle n) : ℂ) •
        ((unitary μ).toContinuousLinearEquiv : InSpace μ →L[ℂ] OutSpace μ) := by
  apply ContinuousLinearMap.ext
  intro x
  apply ext_inner_left ℂ
  intro y
  rw [comp_apply, adjoint_inner_right, smul_apply, inner_smul_right]
  change inner ℂ (flaggedReadout μ y) (flaggedLaunch μ x) =
    _ * inner ℂ y (unitary μ x)
  have base : (((readout μ).toContinuousLinearMap)†) (launch μ x) =
      (amplitude n : ℂ) • unitary μ x := DFunLike.congr_fun (overlap μ) x
  rw [flagged_inner, ← attenuation_scale, Complex.ofReal_mul, mul_assoc,
    ← inner_smul_right y (unitary μ x) (amplitude n : ℂ), ← base, adjoint_inner_right]
  rfl

/-- Exact ideal one-box induction after a public square-root number of rounds.
This is an identity of vectors and fixes the coherent output phase. -/
theorem erase (x : InSpace μ) :
    Amplification.walk (flaggedLaunch μ) (flaggedReadout μ) x (rounds n) =
      flaggedReadout μ (unitary μ x) :=
  Amplification.exact_oaa _ _ _ _ (rounds_pos n) _ rfl (attenuated_overlap μ) x

/-- A launch with operator error η on its clean domain incurs at most
(4r+1)η after amplification, including on superpositions of the tags. -/
theorem erase_error {A : InSpace μ →ₗᵢ[ℂ] WithFlag μ} {η : ℝ}
    (h : ‖A.toContinuousLinearMap - (flaggedLaunch μ).toContinuousLinearMap‖ ≤ η)
    (x : InSpace μ) :
    dist (Amplification.walk A (flaggedReadout μ) x (rounds n))
      (flaggedReadout μ (unitary μ x)) ≤ (4 * (rounds n : ℝ) + 1) * η * ‖x‖ :=
  Amplification.two_promise_oaa h _ _ _ (rounds_pos n) _ rfl (attenuated_overlap μ) x

end Fourier.Young.OneBox
