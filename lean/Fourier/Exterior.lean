import Mathlib.Data.Finset.Sort
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.Pi
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# The coherent exterior transform

The logical labels are subsets in increasing order. Their signed permutation
superpositions live in the full space of words, including repeated letters.
The intertwining identity below holds in that full space, before decoding.
-/

noncomputable section
namespace Fourier.Exterior
open Equiv
open scoped Classical Matrix ComplexConjugate

abbrev Basis (α : Type) (k : ℕ) := {P : Finset α // P.card = k}

section Algebra

variable {α β γ : Type} [LinearOrder α] [LinearOrder β] [LinearOrder γ] {k : ℕ}

/-- Canonical increasing word representing a subset. -/
def word (P : Basis α k) : Fin k → α := P.val.orderEmbOfFin P.property

def reorder (P : Basis α k) (σ : Perm (Fin k)) : Fin k → α := word P ∘ σ

theorem reorder_injective (P : Basis α k) (σ : Perm (Fin k)) :
    Function.Injective (reorder P σ) :=
  (P.val.orderEmbOfFin P.property).injective.comp σ.injective

theorem reorder_image (P : Basis α k) (σ : Perm (Fin k)) :
    Finset.univ.image (reorder P σ) = P.val := by
  apply Finset.eq_of_subset_of_card_le
  · intro a ha
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp ha
    exact P.val.orderEmbOfFin_mem P.property (σ i)
  · rw [Finset.card_image_of_injective _ (reorder_injective P σ), P.property]
    simp

theorem reorder_eq_iff (P Q : Basis α k) (σ τ : Perm (Fin k)) :
    reorder P σ = reorder Q τ ↔ P = Q ∧ σ = τ := by
  constructor
  · intro h
    have hp : P = Q := Subtype.ext (by rw [← reorder_image P σ, ← reorder_image Q τ, h])
    subst Q
    refine ⟨rfl, ?_⟩
    apply Equiv.ext
    intro i
    exact (P.val.orderEmbOfFin P.property).injective (congrFun h i)
  · rintro ⟨rfl, rfl⟩
    rfl

theorem exists_reorder (v : Fin k → α) (hv : Function.Injective v) :
    ∃ (P : Basis α k) (σ : Perm (Fin k)), v = reorder P σ := by
  let P : Basis α k := ⟨Finset.univ.image v, by
    rw [Finset.card_image_of_injective _ hv]
    simp⟩
  let f : Fin k → P.val := fun i => ⟨v i, Finset.mem_image_of_mem _ (Finset.mem_univ i)⟩
  let e := P.val.orderIsoOfFin P.property
  let g := e.symm ∘ f
  have hg : Function.Injective g :=
    e.symm.injective.comp (show Function.Injective f from fun _ _ h => hv (congrArg Subtype.val h))
  refine ⟨P, Equiv.ofBijective g (Finite.injective_iff_bijective.mp hg), ?_⟩
  funext i
  exact congrArg Subtype.val (e.apply_symm_apply (f i)).symm

def phase (σ : Perm (Fin k)) : ℂ := ((Perm.sign σ : ℤ) : ℂ)

def amplitude (k : ℕ) : ℝ := (Real.sqrt (k.factorial : ℝ))⁻¹

theorem phase_unit (σ : Perm (Fin k)) : star (phase σ) * phase σ = 1 := by
  rcases Int.units_eq_one_or (Perm.sign σ) with h | h <;> simp [phase, h]

theorem normalization (k : ℕ) :
    (Fintype.card (Perm (Fin k)) : ℂ) * ((amplitude k : ℂ) * (amplitude k : ℂ)) = 1 := by
  rw [Fintype.card_perm, Fintype.card_fin]
  have h : (k.factorial : ℝ) * (amplitude k * amplitude k) = 1 := by
    have hp : 0 < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos k
    rw [amplitude, ← sq, inv_pow, Real.sq_sqrt hp.le, mul_inv_cancel₀ hp.ne']
  exact_mod_cast h

/-- Signed, equally weighted permutations of a sorted word. -/
def wedge (α : Type) [LinearOrder α] (k : ℕ) : Matrix (Fin k → α) (Basis α k) ℂ :=
  Matrix.of fun v P => ∑ σ : Perm (Fin k),
    if v = reorder P σ then (amplitude k : ℂ) * phase σ else 0

theorem wedge_at (P Q : Basis α k) (σ : Perm (Fin k)) :
    wedge α k (reorder P σ) Q = if P = Q then (amplitude k : ℂ) * phase σ else 0 := by
  by_cases h : P = Q <;> simp [wedge, reorder_eq_iff, h]

theorem wedge_repeated {v : Fin k → α} (hv : ¬ Function.Injective v) (P : Basis α k) :
    wedge α k v P = 0 := by
  have h (σ : Perm (Fin k)) : v ≠ reorder P σ := by
    rintro rfl
    exact hv (reorder_injective P σ)
  simp [wedge, h]

variable [Fintype α] [Fintype β] [Fintype γ]

theorem sum_wedge (f : (Fin k → α) → ℂ) (P : Basis α k) :
    (∑ v, f v * wedge α k v P) =
      ∑ σ : Perm (Fin k), f (reorder P σ) * ((amplitude k : ℂ) * phase σ) := by
  simp only [wedge, Matrix.of_apply, Finset.mul_sum, mul_ite, mul_zero]
  rw [Finset.sum_comm]
  simp

/-- The normalization and the uniqueness of the permutation label give
orthonormal columns even when the logical space is empty. -/
theorem wedge_columns (α : Type) [LinearOrder α] [Fintype α] (k : ℕ) :
    (wedge α k)ᴴ * wedge α k = 1 := by
  ext P Q
  rw [Matrix.mul_apply, sum_wedge]
  simp only [Matrix.conjTranspose_apply, wedge_at]
  by_cases h : Q = P
  · subst Q
    have hs (σ : Perm (Fin k)) :
        star ((amplitude k : ℂ) * phase σ) * ((amplitude k : ℂ) * phase σ) =
          (amplitude k : ℂ) * (amplitude k : ℂ) := by
      rw [star_mul, show star (amplitude k : ℂ) = (amplitude k : ℂ) by simp]
      calc
        _ = (star (phase σ) * phase σ) * ((amplitude k : ℂ) * (amplitude k : ℂ)) := by ring
        _ = _ := by rw [phase_unit, one_mul]
    simp only [if_true, hs]
    simpa using normalization k
  · simp [h, Ne.symm h]

/-- Simultaneous action on every particle register, with no promise on its input. -/
def tensor (k : ℕ) (U : Matrix β α ℂ) : Matrix (Fin k → β) (Fin k → α) ℂ :=
  Matrix.of fun v w => ∏ i, U (v i) (w i)

/-- The target transform on subsets, in the order fixed by the sorted encodings. -/
def compound (k : ℕ) (U : Matrix β α ℂ) : Matrix (Basis β k) (Basis α k) ℂ :=
  Matrix.of fun Q P => (U.submatrix (word Q) (word P)).det

omit [LinearOrder β] [Fintype β] in
theorem tensor_wedge_apply (U : Matrix β α ℂ) (v : Fin k → β) (P : Basis α k) :
    (tensor k U * wedge α k) v P = (amplitude k : ℂ) * (U.submatrix v (word P)).det := by
  rw [Matrix.mul_apply, sum_wedge, ← Matrix.det_transpose, Matrix.det_apply', Finset.mul_sum]
  refine Finset.sum_congr rfl fun σ _ => ?_
  simp only [tensor, Matrix.of_apply, Matrix.transpose_apply, Matrix.submatrix_apply,
    reorder, Function.comp_apply, phase]
  ring

omit [Fintype α] in
theorem wedge_compound_apply (U : Matrix β α ℂ) (v : Fin k → β) (P : Basis α k) :
    (wedge β k * compound k U) v P = (amplitude k : ℂ) * (U.submatrix v (word P)).det := by
  rw [Matrix.mul_apply]
  by_cases hv : Function.Injective v
  · obtain ⟨Q, σ, rfl⟩ := exists_reorder v hv
    have hd : (U.submatrix (reorder Q σ) (word P)).det =
        phase σ * (U.submatrix (word Q) (word P)).det :=
      Matrix.det_permute σ (U.submatrix (word Q) (word P))
    simp [wedge_at, ite_mul, hd, compound, mul_assoc]
  · have hd : (U.submatrix v (word P)).det = 0 := by
      unfold Function.Injective at hv
      push Not at hv
      obtain ⟨i, j, hij, hne⟩ := hv
      exact Matrix.det_zero_of_row_eq hne (by funext t; simp [hij])
    simp [wedge_repeated hv, hd]

/-- No leakage. The equality has a row for every ordered tuple. -/
theorem intertwine (k : ℕ) (U : Matrix β α ℂ) :
    tensor k U * wedge α k = wedge β k * compound k U := by
  ext v P
  rw [tensor_wedge_apply, wedge_compound_apply]

/-- The signed preparation, parallel one-particle transform, and inverse
preparation implement the determinant of every minor simultaneously. -/
theorem sandwich (k : ℕ) (U : Matrix β α ℂ) :
    (wedge β k)ᴴ * tensor k U * wedge α k = compound k U := by
  rw [Matrix.mul_assoc, intertwine, ← Matrix.mul_assoc, wedge_columns, Matrix.one_mul]

omit [LinearOrder α] [LinearOrder β] [LinearOrder γ] [Fintype α] [Fintype γ] in
theorem tensor_mul (k : ℕ) (V : Matrix γ β ℂ) (U : Matrix β α ℂ) :
    tensor k (V * U) = tensor k V * tensor k U := by
  ext v w
  simp only [tensor, Matrix.of_apply, Matrix.mul_apply]
  rw [Fintype.prod_sum (κ := fun _ => β) (fun i a => V (v i) a * U a (w i))]
  simp only [Finset.prod_mul_distrib]

theorem tensor_one (α : Type) [LinearOrder α] (k : ℕ) :
    tensor k (1 : Matrix α α ℂ) = 1 := by
  ext v w
  by_cases h : v = w
  · subst w
    simp [tensor]
  · obtain ⟨i, hi⟩ := Function.ne_iff.mp h
    rw [Matrix.one_apply_ne h]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (Matrix.one_apply_ne hi)

omit [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β] in
theorem tensor_adjoint (k : ℕ) (U : Matrix β α ℂ) :
    tensor k Uᴴ = (tensor k U)ᴴ := by
  ext v w
  simp [tensor, Matrix.conjTranspose_apply]

theorem compound_one (α : Type) [LinearOrder α] [Fintype α] (k : ℕ) :
    compound k (1 : Matrix α α ℂ) = 1 := by
  rw [← sandwich, tensor_one, Matrix.mul_one, wedge_columns]

omit [Fintype α] [Fintype β] in
theorem compound_adjoint (k : ℕ) (U : Matrix β α ℂ) :
    compound k Uᴴ = (compound k U)ᴴ := by
  ext P Q
  exact Matrix.det_conjTranspose (U.submatrix (word Q) (word P))

/-- Cauchy–Binet by the coherent factorization and exact invariance
of the antisymmetric subspace. -/
theorem compound_mul (k : ℕ) (V : Matrix γ β ℂ) (U : Matrix β α ℂ) :
    compound k (V * U) = compound k V * compound k U := by
  rw [← sandwich k (V * U), tensor_mul, Matrix.mul_assoc, Matrix.mul_assoc,
    intertwine, ← Matrix.mul_assoc, ← Matrix.mul_assoc, sandwich]

theorem compound_columns (k : ℕ) {U : Matrix β α ℂ} (hU : Uᴴ * U = 1) :
    (compound k U)ᴴ * compound k U = 1 := by
  rw [← compound_adjoint, ← compound_mul, hU, compound_one]

theorem compound_rows (k : ℕ) {U : Matrix β α ℂ} (hU : U * Uᴴ = 1) :
    compound k U * (compound k U)ᴴ = 1 := by
  rw [← compound_adjoint, ← compound_mul, hU, compound_one]

omit [LinearOrder β] [Fintype α] in
theorem tensor_columns (k : ℕ) {U : Matrix β α ℂ} (hU : Uᴴ * U = 1) :
    (tensor k U)ᴴ * tensor k U = 1 := by
  rw [← tensor_adjoint, ← tensor_mul, hU, tensor_one]

omit [LinearOrder α] [Fintype β] in
theorem tensor_rows (k : ℕ) {U : Matrix β α ℂ} (hU : U * Uᴴ = 1) :
    tensor k U * (tensor k U)ᴴ = 1 := by
  rw [← tensor_adjoint, ← tensor_mul, hU, tensor_one]

end Algebra


/-! ## Error on arbitrary coherent inputs

A rectangular isometry can include the private output workspace of a
one-particle circuit. The norm estimates therefore retain leaked amplitudes.
No assumption of separability is made on the input. -/

abbrev Space (ι : Type) := EuclideanSpace ℂ ι

section Norms

variable {ι κ υ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]

theorem apply_mul (B : Matrix υ κ ℂ) (A : Matrix κ ι ℂ) (x : Space ι) :
    (B * A).toEuclideanLin x = B.toEuclideanLin (A.toEuclideanLin x) := by
  simp [Matrix.toEuclideanLin, Matrix.toLpLin_apply, Matrix.mulVec_mulVec]

theorem norm_of_columns {A : Matrix κ ι ℂ} (hA : Aᴴ * A = 1) (x : Space ι) :
    ‖A.toEuclideanLin x‖ = ‖x‖ := by
  let L := A.toEuclideanLin.isometryOfInner (by
    intro y z
    rw [← LinearMap.adjoint_inner_right, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
        ← apply_mul, hA]
    simp [Matrix.toEuclideanLin])
  exact L.norm_map x

end Norms

section TensorError

variable {α β : Type} {k : ℕ}

private def prepend (U : Matrix β α ℂ) (T : Matrix (Fin k → β) (Fin k → α) ℂ) :
    Matrix (Fin (k+1) → β) (Fin (k+1) → α) ℂ :=
  Matrix.of fun v w => U (v 0) (w 0) * T (Fin.tail v) (Fin.tail w)

private theorem tensor_succ (U : Matrix β α ℂ) :
    tensor (k+1) U = prepend U (tensor k U) := by
  ext v w
  exact Fin.prod_univ_succ (fun i => U (v i) (w i))

private def row (x : Space (Fin (k+1) → α)) (a : α) : Space (Fin k → α) :=
  WithLp.toLp 2 fun w => x (Fin.cons a w)

variable [Fintype α] [DecidableEq α]

private def col (T : Matrix (Fin k → β) (Fin k → α) ℂ)
    (x : Space (Fin (k+1) → α)) (v : Fin k → β) : Space α :=
  WithLp.toLp 2 fun a => T.toEuclideanLin (row x a) v

omit [DecidableEq α] in
private theorem sum_cons {M : Type} [AddCommMonoid M] (f : (Fin (k+1) → α) → M) :
    ∑ w, f w = ∑ a : α, ∑ w : Fin k → α, f (Fin.cons a w) := by
  rw [← (Fin.consEquiv (fun _ : Fin (k+1) => α)).sum_comp f, Fintype.sum_prod_type]
  rfl

private theorem prepend_apply (U : Matrix β α ℂ) (T : Matrix (Fin k → β) (Fin k → α) ℂ)
    (x : Space (Fin (k+1) → α)) (b : β) (v : Fin k → β) :
    (prepend U T).toEuclideanLin x (Fin.cons b v) = U.toEuclideanLin (col T x v) b := by
  change ∑ w, prepend U T (Fin.cons b v) w * x w = ∑ a, U b a * (T.toEuclideanLin (row x a) v)
  rw [sum_cons]
  simp only [prepend, Matrix.of_apply, Fin.cons_zero, Fin.tail_cons,
    Matrix.toEuclideanLin, Matrix.toLpLin_apply, WithLp.ofLp_toLp, Matrix.mulVec, dotProduct,
    Finset.mul_sum, mul_assoc, row]

omit [DecidableEq α] in
private theorem rows_norm (x : Space (Fin (k+1) → α)) :
    ∑ a, ‖row x a‖ ^ 2 = ‖x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, sum_cons]
  simp only [EuclideanSpace.norm_sq_eq, row]

variable [Fintype β] [DecidableEq β]

omit [DecidableEq β] in
private theorem cols_norm (T : Matrix (Fin k → β) (Fin k → α) ℂ)
    (x : Space (Fin (k+1) → α)) :
    ∑ v, ‖col T x v‖ ^ 2 = ∑ a, ‖T.toEuclideanLin (row x a)‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, col]
  rw [Finset.sum_comm]

omit [DecidableEq β] in
private theorem prepend_bound {U : Matrix β α ℂ} {T : Matrix (Fin k → β) (Fin k → α) ℂ}
    {u t : ℝ} (hu : 0 ≤ u) (ht : 0 ≤ t)
    (hU : ∀ x : Space α, ‖U.toEuclideanLin x‖ ≤ u * ‖x‖)
    (hT : ∀ x : Space (Fin k → α), ‖T.toEuclideanLin x‖ ≤ t * ‖x‖)
    (x : Space (Fin (k+1) → α)) :
    ‖(prepend U T).toEuclideanLin x‖ ≤ u * t * ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  calc
    _ = ∑ v : Fin k → β, ‖U.toEuclideanLin (col T x v)‖ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq, sum_cons, Finset.sum_comm]
      simp only [EuclideanSpace.norm_sq_eq, prepend_apply]
    _ ≤ ∑ v, (u * ‖col T x v‖) ^ 2 :=
      Finset.sum_le_sum fun v _ => pow_le_pow_left₀ (norm_nonneg _) (hU _) _
    _ = u ^ 2 * ∑ a, ‖T.toEuclideanLin (row x a)‖ ^ 2 := by
      simp only [mul_pow, ← Finset.mul_sum, cols_norm]
    _ ≤ u ^ 2 * ∑ a, (t * ‖row x a‖) ^ 2 :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun a _ =>
        pow_le_pow_left₀ (norm_nonneg _) (hT _) _) (sq_nonneg _)
    _ = _ := by simp only [mul_pow, ← Finset.mul_sum, rows_norm, mul_assoc]


end TensorError

section Coherent

variable {α β γ δ : Type} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
  [LinearOrder α] [LinearOrder β] [LinearOrder γ] [LinearOrder δ]

/-- Parallel copies accumulate at most a linear error, uniformly on entangled
words. Both maps may be rectangular clean-source isometries. -/
theorem tensor_error (k : ℕ) {U V : Matrix β α ℂ} (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    {η : ℝ} (hη : 0 ≤ η)
    (he : ∀ x : Space α, ‖U.toEuclideanLin x - V.toEuclideanLin x‖ ≤ η * ‖x‖)
    (x : Space (Fin k → α)) :
    ‖(tensor k U).toEuclideanLin x - (tensor k V).toEuclideanLin x‖ ≤ (k : ℝ) * η * ‖x‖ := by
  induction k with
  | zero =>
    have h : tensor 0 U = tensor 0 V := by ext; simp [tensor]
    simp [h]
  | succ k ih =>
    have h : tensor (k+1) U - tensor (k+1) V =
        prepend (U - V) (tensor k U) + prepend V (tensor k U - tensor k V) := by
      rw [tensor_succ, tensor_succ]
      ext v w
      simp only [prepend, Matrix.of_apply, Matrix.sub_apply, Matrix.add_apply]
      ring
    rw [← LinearMap.sub_apply, ← map_sub, h, map_add, LinearMap.add_apply]
    apply (norm_add_le _ _).trans
    have h₁ := prepend_bound (k := k) (U := U - V) (T := tensor k U) hη zero_le_one
      (by intro y; simpa using he y)
      (by intro y; rw [norm_of_columns (tensor_columns k hU), one_mul]) x
    have h₂ := prepend_bound (k := k) (U := V) (T := tensor k U - tensor k V)
      zero_le_one (mul_nonneg (Nat.cast_nonneg k) hη)
      (by intro y; rw [norm_of_columns hV, one_mul])
      (by intro y; simpa using ih y) x
    apply (add_le_add h₁ h₂).trans
    push_cast
    exact le_of_eq (by ring)

/-- The same bound on the logical exterior transform, by the exact isometric
encoding. In particular there is no dimension or factorial loss. -/
theorem compound_error (k : ℕ) {U V : Matrix β α ℂ} (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    {η : ℝ} (hη : 0 ≤ η)
    (he : ∀ x : Space α, ‖U.toEuclideanLin x - V.toEuclideanLin x‖ ≤ η * ‖x‖)
    (x : Space (Basis α k)) :
    ‖(compound k U).toEuclideanLin x - (compound k V).toEuclideanLin x‖ ≤
      (k : ℝ) * η * ‖x‖ := by
  have h := tensor_error k hU hV hη he ((wedge α k).toEuclideanLin x)
  rw [← apply_mul, ← apply_mul, intertwine, intertwine, apply_mul, apply_mul, ← map_sub,
    norm_of_columns (wedge_columns β k), norm_of_columns (wedge_columns α k)] at h
  exact h


omit [LinearOrder γ] [Fintype α] in
private theorem columns_mul {A : Matrix β α ℂ} {B : Matrix γ β ℂ}
    (hB : Bᴴ * B = 1) (hA : Aᴴ * A = 1) : (B * A)ᴴ * (B * A) = 1 := by
  rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Bᴴ, hB, Matrix.one_mul, hA]

/-- Clean-source implementation of the entire sandwich. The maps `A` and
`B` initialize the private work registers of each particle. The physical
walk `G` need only approximate `U` on those initialized states. The decoder
is the actual inverse of `prepareOut`, whose accuracy is used only on the
ideal output. This estimate controls the full vector, including garbage. -/
theorem implementation_error (k : ℕ) {E : Type} [MetricSpace E]
    {U : Matrix β α ℂ} {A : Matrix γ α ℂ} {B : Matrix δ β ℂ} {G : Matrix δ γ ℂ}
    (hU : Uᴴ * U = 1) (hA : Aᴴ * A = 1) (hB : Bᴴ * B = 1) (hG : Gᴴ * G = 1)
    (prepareIn : Space (Basis α k) → Space (Fin k → γ))
    (prepareOut : E ≃ᵢ Space (Fin k → δ)) (target : Space (Basis β k) → E)
    {η εin εout : ℝ} (hη : 0 ≤ η)
    (he : ∀ y : Space α,
      ‖G.toEuclideanLin (A.toEuclideanLin y) - B.toEuclideanLin (U.toEuclideanLin y)‖ ≤
        η * ‖y‖)
    (hi : ∀ x, dist (prepareIn x) ((tensor k A * wedge α k).toEuclideanLin x) ≤
      εin * ‖x‖)
    (ho : ∀ y, dist (prepareOut (target y)) ((tensor k B * wedge β k).toEuclideanLin y) ≤
      εout * ‖y‖)
    (x : Space (Basis α k)) :
    dist (prepareOut.symm ((tensor k G).toEuclideanLin (prepareIn x)))
      (target ((compound k U).toEuclideanLin x)) ≤ (εin + (k : ℝ) * η + εout) * ‖x‖ := by
  rw [← prepareOut.isometry.dist_eq, prepareOut.apply_symm_apply, add_mul, add_mul]
  let y := (compound k U).toEuclideanLin x
  let z := (wedge α k).toEuclideanLin x
  have h₁ : dist ((tensor k G).toEuclideanLin (prepareIn x))
      ((tensor k (G * A)).toEuclideanLin z) ≤ εin * ‖x‖ := by
    rw [tensor_mul, apply_mul, dist_eq_norm_sub, ← map_sub, norm_of_columns (tensor_columns k hG)]
    simpa only [apply_mul, dist_eq_norm_sub] using hi x
  have h₂ : dist ((tensor k (G * A)).toEuclideanLin z)
      ((tensor k B * wedge β k).toEuclideanLin y) ≤ (k : ℝ) * η * ‖x‖ := by
    have h := tensor_error k (columns_mul hG hA) (columns_mul hB hU) hη
      (by intro w; simpa only [apply_mul] using he w) z
    have hz : ‖z‖ = ‖x‖ := norm_of_columns (wedge_columns α k) x
    rw [hz] at h
    have heq : (tensor k (B * U)).toEuclideanLin z =
        (tensor k B * wedge β k).toEuclideanLin y := by
      unfold z y
      rw [tensor_mul, ← apply_mul, Matrix.mul_assoc, intertwine, ← Matrix.mul_assoc, apply_mul]
    rw [dist_eq_norm_sub, ← heq]
    exact h
  have h₃ := ho y
  rw [show ‖y‖ = ‖x‖ from norm_of_columns (compound_columns k hU) x, dist_comm] at h₃
  exact (dist_triangle _ _ _).trans
    (add_le_add ((dist_triangle _ _ _).trans (add_le_add h₁ h₂)) h₃)

end Coherent
end Fourier.Exterior
