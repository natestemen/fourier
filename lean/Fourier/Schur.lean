import Fourier.Carrier
import Mathlib.Data.Matrix.Basic
import Mathlib.Logic.Relation

/-!
# Schur orthogonality by averaging

Average one rectangular matrix unit over the finite group. The result
intertwines the two actions. For the same shape its trace determines
the scalar, and for different shapes the result vanishes. This supplies
the two coefficient identities used by the carrier circuit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Schur

variable {G Λ : Type} {I : Λ → Type} [Group G] [∀ l, Fintype (I l)]

/-- Matrix laws for orthogonal real representations in specified bases. -/
structure Family (G : Type) {Λ : Type} (I : Λ → Type) [Group G]
    [∀ l, Fintype (I l)] where
  rep : (l : Λ) → G → Matrix (I l) (I l) ℝ
  one : ∀ l, rep l 1 = 1
  mul : ∀ l g h, rep l (g*h) = rep l g * rep l h
  inv : ∀ l g, rep l g⁻¹ = (rep l g)ᵀ

variable (ρ : Family G I)

def Intertwines (l k : Λ) (A : Matrix (I l) (I k) ℝ) : Prop :=
  ∀ g : G, ρ.rep l g * A = A * ρ.rep k g

/-- Over the reals the scalar part requires more than irreducibility.
The separate spectral criterion below supplies precisely this property. -/
structure ScalarCommutant : Prop where
  scalar : ∀ l (A : Matrix (I l) (I l) ℝ), Intertwines ρ l l A →
    ∃ c : ℝ, A = Matrix.diagonal (fun _ => c)
  disjoint : ∀ l k, l ≠ k → ∀ A, Intertwines ρ l k A → A = 0

variable [Fintype G]

/-- Unnormalized average of the matrix unit at row q, column j.
The transpose in the second factor uses the real orthogonal convention. -/
def average (l k : Λ) (q : I l) (j : I k) : Matrix (I l) (I k) ℝ :=
  Matrix.of fun p i => ∑ g : G, ρ.rep l g p q * ρ.rep k g i j

theorem average_intertwines (l k : Λ) (q : I l) (j : I k) :
    Intertwines ρ l k (average ρ l k q j) := by
  intro h
  ext p i
  calc
    _ = ∑ g : G, ρ.rep l (h*g) p q * ρ.rep k g i j := by
      simp only [average, Matrix.of_apply, ρ.mul, Matrix.mul_apply, Finset.mul_sum,
        Finset.sum_mul, mul_assoc]
      exact Finset.sum_comm
    _ = ∑ g : G, ρ.rep l g p q * ρ.rep k (h⁻¹*g) i j := by
      simpa using Equiv.sum_comp (Equiv.mulLeft h)
        (fun g => ρ.rep l g p q * ρ.rep k (h⁻¹*g) i j)
    _ = _ := by
      simp only [average, Matrix.of_apply, ρ.mul, ρ.inv, Matrix.mul_apply,
        Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul, mul_assoc]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro a _
      apply Finset.sum_congr rfl
      intro g _
      ring

omit [Fintype G] in
theorem columns (l : Λ) (g : G) (q j : I l) :
    (∑ p : I l, ρ.rep l g p q * ρ.rep l g p j) = if q = j then (1 : ℝ) else 0 := by
  have h := ρ.mul l g⁻¹ g
  rw [inv_mul_cancel, ρ.one, ρ.inv] at h
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using
    congrArg (fun A => A q j) h.symm

theorem average_trace (l : Λ) (q j : I l) :
    (∑ p : I l, average ρ l l q j p p) =
      if q = j then (Fintype.card G : ℝ) else 0 := by
  simp only [average, Matrix.of_apply]
  rw [Finset.sum_comm]
  simp_rw [columns]
  by_cases h : q = j <;> simp [h]

variable (hρ : ScalarCommutant ρ)

include hρ in
theorem same (l : Λ) (p q i j : I l) :
    (∑ g : G, ρ.rep l g p q * ρ.rep l g i j) =
      if p = i ∧ q = j then (Fintype.card G : ℝ) / Fintype.card (I l) else 0 := by
  letI : Nonempty (I l) := ⟨p⟩
  have hd : (Fintype.card (I l) : ℝ) ≠ 0 := by positivity
  obtain ⟨c, hc⟩ := hρ.scalar l _ (average_intertwines ρ l l q j)
  have tr := average_trace ρ l q j
  rw [hc] at tr
  simp only [Matrix.diagonal_apply_eq, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at tr
  change average ρ l l q j p i = _
  rw [hc, Matrix.diagonal_apply]
  by_cases he : q = j
  · have hval : c = (Fintype.card G : ℝ) / Fintype.card (I l) := by
      apply (eq_div_iff hd).mpr
      rw [mul_comm, tr, if_pos he]
    simp [he, hval]
  · rw [if_neg he] at tr
    have hval : c = 0 := (mul_eq_zero.mp tr).resolve_left hd
    simp [he, hval]

include hρ in
theorem other (l k : Λ) (hne : l ≠ k) (p q : I l) (i j : I k) :
    (∑ g : G, ρ.rep l g p q * ρ.rep k g i j) = 0 := by
  change average ρ l k q j p i = 0
  rw [hρ.disjoint l k hne _ (average_intertwines ρ l k q j)]
  rfl

/-- Supply the extraction API from a matrix family and the commutant criterion. -/
def orthogonal (h : ScalarCommutant ρ) : Carrier.Orthogonal G I where
  coeff := fun l g => ρ.rep l g
  same := same ρ h
  other := other ρ h

/-! ## A sufficient criterion using a separating diagonal family

For Young matrices the intended observables are the Jucys–Murphy
elements, with the content sequences as eigenvalues. The obligations
for that particular family remain explicit. The index D need not be
finite, since the argument uses one observable at a time.
-/

/-- The weights must use the same group-algebra element on every shape.
The joint spectrum distinguishes all tableaux across all shapes. Within
one shape nonzero matrix entries connect the carrier coordinates. -/
structure Spectrum (D : Type) where
  weights : D → G → ℝ
  eigen : (l : Λ) → I l → D → ℝ
  diag : ∀ l r, (∑ g : G, weights r g • ρ.rep l g) =
    Matrix.diagonal (fun i => eigen l i r)
  separates : Function.Injective (fun z : Sigma I => eigen z.1 z.2)
  connected : ∀ l (p i : I l),
    Relation.ReflTransGen (fun a b => ∃ g : G, ρ.rep l g a b ≠ 0) p i

variable {D : Type} (s : Spectrum ρ D)

include s in
/-- A nonzero entry of an intertwiner has identical joint eigenvalues on
both sides, hence identical shape and coordinate. -/
theorem support {l k : Λ} {A : Matrix (I l) (I k) ℝ} (hA : Intertwines ρ l k A)
    {p : I l} {i : I k} (hne : A p i ≠ 0) :
    (⟨l,p⟩ : Sigma I) = ⟨k,i⟩ := by
  apply s.separates
  funext r
  have he : Matrix.diagonal (fun a => s.eigen l a r) * A =
      A * Matrix.diagonal (fun b => s.eigen k b r) := by
    rw [← s.diag, ← s.diag, Matrix.sum_mul, Matrix.mul_sum]
    apply Finset.sum_congr rfl
    intro g _
    rw [Matrix.smul_mul, Matrix.mul_smul, hA g]
  have hp := congrArg (fun M => M p i) he
  simp only [Matrix.diagonal_mul, Matrix.mul_diagonal] at hp
  rw [mul_comm (A p i)] at hp
  exact mul_right_cancel₀ hne hp

include s in
theorem commutant : ScalarCommutant ρ where
  scalar := by
    intro l A hA
    have diag : A = Matrix.diagonal (fun j => A j j) := by
      ext p i
      by_cases h : p = i
      · subst i
        rw [Matrix.diagonal_apply_eq]
      · rw [Matrix.diagonal_apply_ne _ h]
        by_contra hn
        exact h (eq_of_heq (Sigma.ext_iff.mp (support ρ s hA hn)).2)
    have edge {p i : I l} (he : ∃ g : G, ρ.rep l g p i ≠ 0) :
        A p p = A i i := by
      obtain ⟨g, hg⟩ := he
      have hc := hA g
      rw [diag] at hc
      have hp := congrArg (fun M => M p i) hc
      simp only [Matrix.diagonal_mul, Matrix.mul_diagonal] at hp
      rw [mul_comm (A p p)] at hp
      exact mul_left_cancel₀ hg hp.symm
    have constant (p i : I l) : A p p = A i i := by
      induction s.connected l p i with
      | refl => rfl
      | tail _ he ih => exact ih.trans (edge he)
    by_cases h : Nonempty (I l)
    · obtain ⟨i⟩ := h
      refine ⟨A i i, diag.trans ?_⟩
      exact congrArg Matrix.diagonal (funext (fun p => constant p i))
    · refine ⟨0, ?_⟩
      ext p
      exact (h ⟨p⟩).elim
  disjoint := by
    intro l k hne A hA
    ext p i
    change A p i = 0
    by_contra hn
    exact hne (congrArg Sigma.fst (support ρ s hA hn))

/-- No coefficient identity or scalar-commutant hypothesis is required
once the real representation laws and spectral criterion are available. -/
def ofSpectrum (s : Spectrum ρ D) : Carrier.Orthogonal G I :=
  orthogonal ρ (commutant ρ s)

end Fourier.Schur
