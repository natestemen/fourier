import Fourier.Schur
import Mathlib.Data.Fintype.Perm
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.SemiringInverse

/-!
# Two-index Fourier transform on complex amplitudes

Real matrix-coefficient orthogonality gives orthonormal rows even for a
partial family. The separate dimension count gives completeness and hence
inversion and Parseval. The specialization to permutations takes the real
representations, spectral criterion and sum-of-squares identity as inputs.
It does not construct a Young basis or implement a circuit.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.Transform

variable {G Λ : Type} {I : Λ → Type} [Fintype G] [∀ l, Fintype (I l)]

/-- A shape and an ordered pair of indices in its carrier. -/
abbrev Label (I : Λ → Type) := Σ l, I l × I l

theorem label_count (I : Λ → Type) [Fintype Λ] [∀ l, Fintype (I l)] :
    Fintype.card (Label I) = ∑ l, Fintype.card (I l) ^ 2 := by
  simp [Label, Fintype.card_sigma, Fintype.card_prod, sq]

variable (ρ : Carrier.Orthogonal G I)

/-- The row indexed by (l,p,q) consists of the (p,q) coefficients
of the representation, normalized by the square root of d_l / |G|. -/
def matrix : Matrix (Label I) G ℂ :=
  Matrix.of fun a g =>
    ((Real.sqrt ((Fintype.card (I a.1) : ℝ) / Fintype.card G) *
      ρ.coeff a.1 g a.2.1 a.2.2 : ℝ) : ℂ)

private theorem factor_sum (c d : ℝ) (x y : G → ℝ) :
    (∑ g, (c * x g) * (d * y g)) = (c * d) * ∑ g, x g * y g := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  ring

/-- Row orthogonality needs neither a complete set of labels nor
a dimension count. -/
theorem rows [Nonempty G] : matrix ρ * (matrix ρ)ᴴ = 1 := by
  ext ⟨l,p,q⟩ ⟨k,i,j⟩
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, matrix, Matrix.of_apply,
    Complex.star_def, Complex.conj_ofReal, ← Complex.ofReal_mul, ← Complex.ofReal_sum,
    Matrix.one_apply]
  rw [factor_sum]
  by_cases h : l = k
  · subst k
    rw [ρ.same]
    by_cases he : p = i ∧ q = j
    · haveI : Nonempty (I l) := ⟨p⟩
      have hG : (Fintype.card G : ℝ) ≠ 0 := by positivity
      have hd : (Fintype.card (I l) : ℝ) ≠ 0 := by positivity
      rw [if_pos he, ← sq, Real.sq_sqrt (by positivity)]
      obtain ⟨rfl, rfl⟩ := he
      rw [if_pos rfl, ← Complex.ofReal_one]
      congr 1
      field_simp
    · simp [he]
  · rw [ρ.other l k h]
    simp [h]

def forward (x : G → ℂ) : Label I → ℂ := matrix ρ *ᵥ x

theorem forward_apply (x : G → ℂ) (l : Λ) (p q : I l) :
    forward ρ x ⟨l,p,q⟩ = ∑ g : G,
      ((Real.sqrt ((Fintype.card (I l) : ℝ) / Fintype.card G) *
        ρ.coeff l g p q : ℝ) : ℂ) * x g := rfl

/-- Apply the transform to the uniform group register after the controlled
action, holding one output coordinate of the action fixed. This justifies
the combined normalization in the carrier extraction formula. -/
theorem forward_uniform_action {C : Λ → Type} {A : Type} (x : Carrier.Input I C A)
    (l : Λ) (p q : I l) (k : Λ) (c : C k) (a : A) (i : I k) :
    forward ρ (fun g =>
      (((Real.sqrt (Fintype.card G : ℝ))⁻¹ : ℝ) : ℂ) *
        ∑ j : I k, (ρ.coeff k g i j : ℂ) * x k c a j) ⟨l,p,q⟩ =
      Carrier.extract ρ x l p q k c a i := by
  rw [forward_apply, Carrier.extract, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  rw [← mul_assoc, ← Complex.ofReal_mul, ← mul_assoc, ← Complex.ofReal_mul]
  have h (d b r : ℝ) (hd : 0 ≤ d) (hb : 0 ≤ b) :
      Real.sqrt (d / b) * r * (Real.sqrt b)⁻¹ = Real.sqrt d / b * r := by
    rw [Real.sqrt_div hd, mul_right_comm, ← div_eq_mul_inv, div_div]
    rw [← sq, Real.sq_sqrt hb]
  rw [h _ _ _ (by positivity) (by positivity)]

variable [Fintype Λ]

def adjoint (y : Label I → ℂ) : G → ℂ := (matrix ρ)ᴴ *ᵥ y

theorem adjoint_identity (x : G → ℂ) (y : Label I → ℂ) :
    (∑ a, conj (forward ρ x a) * y a) = ∑ g, conj (x g) * adjoint ρ y g := by
  change star (matrix ρ *ᵥ x) ⬝ᵥ y = star x ⬝ᵥ ((matrix ρ)ᴴ *ᵥ y)
  rw [Matrix.star_mulVec, Matrix.dotProduct_mulVec]

variable [Nonempty G]

theorem forward_adjoint (y : Label I → ℂ) : forward ρ (adjoint ρ y) = y := by
  rw [forward, adjoint, Matrix.mulVec_mulVec, rows, Matrix.one_mulVec]

variable (hdim : (∑ l, Fintype.card (I l) ^ 2) = Fintype.card G)

include hdim in
theorem columns : (matrix ρ)ᴴ * matrix ρ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq (Label I) G ℂ
    ((label_count I).trans hdim)).mp (rows ρ)

include hdim in
theorem adjoint_forward (x : G → ℂ) : adjoint ρ (forward ρ x) = x := by
  rw [adjoint, forward, Matrix.mulVec_mulVec, columns ρ hdim, Matrix.one_mulVec]

include hdim in
theorem parseval (x y : G → ℂ) :
    (∑ a, conj (forward ρ x a) * forward ρ y a) = ∑ g, conj (x g) * y g := by
  rw [adjoint_identity, adjoint_forward ρ hdim]

/-- A complex linear equivalence, with the adjoint as inverse. -/
def equivalence (hdim : (∑ l, Fintype.card (I l) ^ 2) = Fintype.card G) :
    (G → ℂ) ≃ₗ[ℂ] (Label I → ℂ) where
  toFun := forward ρ
  invFun := adjoint ρ
  left_inv := adjoint_forward ρ hdim
  right_inv := forward_adjoint ρ
  map_add' := Matrix.mulVec_add _
  map_smul' := Matrix.mulVec_smul _

/-- Specialize the abstract result to S_n. Schur orthogonality is
derived from the representation laws and the spectral hypotheses. -/
def symmetric {n : ℕ} {D : Type}
    (r : Schur.Family (Equiv.Perm (Fin n)) I) (s : Schur.Spectrum r D)
    (hdim : (∑ l, Fintype.card (I l) ^ 2) = n.factorial) :
    (Equiv.Perm (Fin n) → ℂ) ≃ₗ[ℂ] (Label I → ℂ) :=
  equivalence (Schur.ofSpectrum r s) (by simpa [Fintype.card_perm] using hdim)

end Fourier.Transform
