import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Finset.Max
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# The triangular mixed kernel for a signed exterior window

This is the strict-parameter calculation of §3 of the exterior lemma.
The optional input content `none` denotes the star, including when a
finite content is actually zero. Instead of partial fractions, insert
earlier rows one at a time. A new factor is a scaling plus addition of
the pivot row, even in the star column. This also works at zero diagonal
factors since the row operations never divide by such a factor.
-/

noncomputable section
namespace Fourier.Triangular
open Equiv
open scoped Matrix

variable {h : ℕ}

/-- The bare row function, with row and column normalizations left outside. -/
def bare (x : ℝ) : Option ℝ → ℝ
  | none => 1
  | some y => (x - y)⁻¹

/-- The extra mixed factor from an earlier output. -/
def shift (x : ℝ) : Option ℝ → ℝ
  | none => 1
  | some y => 1 + (x - y)⁻¹

/-- A two-row identity, including the star without a limiting argument. -/
theorem row_step {a b : ℝ} {p : Option ℝ} (hab : b ≠ a)
    (ha : p ≠ some a) (hb : p ≠ some b) :
    bare b p * shift a p =
      (1 - (b-a)⁻¹) * bare b p + (b-a)⁻¹ * bare a p := by
  cases p with
  | none => simp [bare, shift]
  | some y =>
    have h₁ : a - y ≠ 0 := sub_ne_zero.mpr (fun e => ha (congrArg some e.symm))
    have h₂ : b - y ≠ 0 := sub_ne_zero.mpr (fun e => hb (congrArg some e.symm))
    have h₃ := sub_ne_zero.mpr hab
    simp only [bare, shift]
    field_simp
    ring

variable (q : Fin h → ℝ) (p : Fin h → Option ℝ)

/-- The condition imposed by strict parameters on these chosen rows and
columns. Interlacing itself is unnecessary for the algebraic identity. -/
structure Regular : Prop where
  distinct : Function.Injective q
  no_pole : ∀ i j, p j ≠ some (q i)

/-- The multiplier for inserting row a into the earlier-row product of b. -/
def factor (a b : Fin h) : ℝ := if a < b then 1 - (q b - q a)⁻¹ else 1

def mixed (a b j : Fin h) : ℝ := if a < b then shift (q a) (p j) else 1

/-- A stage includes the earlier-row factors with indices in s. -/
def stage (s : Finset (Fin h)) : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j => bare (q i) (p j) * ∏ a ∈ s, mixed q p a i j

private theorem stage_insert (r : Regular q p) (s : Finset (Fin h)) (k : Fin h)
    (hs : ∀ a ∈ s, a < k) (i j : Fin h) :
    stage q p (insert k s) i j =
      factor q k i * stage q p s i j +
        (if k < i then (q i - q k)⁻¹ else 0) * stage q p s k j := by
  have hn : k ∉ s := fun hk => (lt_irrefl k) (hs k hk)
  simp only [stage, Matrix.of_apply, Finset.prod_insert hn, factor]
  by_cases hki : k < i
  · have same : (∏ a ∈ s, mixed q p a k j) = ∏ a ∈ s, mixed q p a i j := by
      exact Finset.prod_congr rfl fun a ha => by
        simp [mixed, hs a ha, (hs a ha).trans hki]
    rw [same, if_pos hki, if_pos hki, show mixed q p k i j = shift (q k) (p j) from if_pos hki,
      ← mul_assoc, row_step (r.distinct.ne hki.ne.symm) (r.no_pole k j) (r.no_pole i j)]
    ring
  · simp [hki, mixed]

/-- The same sequence of pivot operations will also work after clearing
denominators at a boundary. -/
theorem det_stages (M : Finset (Fin h) → Matrix (Fin h) (Fin h) ℝ)
    (step : ∀ (s : Finset (Fin h)) (k : Fin h), (∀ a ∈ s, a < k) → ∀ i j,
      M (insert k s) i j =
        factor q k i * M s i j +
          (if k < i then (q i - q k)⁻¹ else 0) * M s k j)
    (s : Finset (Fin h)) :
    (M s).det = (∏ k ∈ s, ∏ i, factor q k i) * (M ∅).det := by
  induction s using Finset.induction_on_max with
  | empty => simp
  | insert k s hs ih =>
    have hn : k ∉ s := fun hk => (lt_irrefl k) (hs k hk)
    let D := Matrix.of fun i j => factor q k i * M s i j
    have he : (M (insert k s)).det = D.det := by
      apply Matrix.det_eq_of_forall_row_eq_smul_add_const
        (fun i => if k < i then (q i - q k)⁻¹ else 0) k (by simp)
      intro i j
      rw [step s k hs]
      simp [D, factor]
    rw [he, Finset.prod_insert hn]
    unfold D
    rw [Matrix.det_mul_column, ih, mul_assoc]

theorem det_stage (r : Regular q p) (s : Finset (Fin h)) :
    (stage q p s).det =
      (∏ k ∈ s, ∏ i, factor q k i) * (stage q p ∅).det :=
  det_stages q (stage q p) (stage_insert q p r) s

/-- The product over the strict upper triangle, equal to the inverse square
of the normalization in the signed formula when the factors are positive. -/
def diagonalProduct : ℝ := ∏ a, ∏ b, factor q a b

variable (α β : Fin h → ℝ)

/-- Any weighted Cauchy matrix. The star has positive row weight when its
column factor is one and the row weights are positive. -/
def kernel : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j => α i * (β j * bare (q i) (p j))

private def weighted (s : Finset (Fin h)) : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j => α i * (β j * stage q p s i j)

private theorem det_weighted (s : Finset (Fin h)) :
    (weighted q p α β s).det = (∏ i, α i) * ((∏ j, β j) * (stage q p s).det) := by
  rw [← Matrix.det_mul_row, ← Matrix.det_mul_column]
  rfl

/-- The mixed product in (1), with a permutation from positions to
the chosen column order (in particular, the star-last order). -/
def mixedProduct (σ : Perm (Fin h)) : ℝ := ∏ b, ∏ a, mixed q p a b (σ b)

/-- The alternating summand without the common normalization. -/
def summand (σ : Perm (Fin h)) : ℝ :=
  ((Perm.sign σ : ℤ) : ℝ) * (∏ b, kernel q p α β b (σ b)) * mixedProduct q p σ

private theorem sum_eq_det :
    (∑ σ, summand q p α β σ) = (weighted q p α β Finset.univ).det := by
  rw [← Matrix.det_transpose, Matrix.det_apply']
  refine Finset.sum_congr rfl fun σ _ => ?_
  simp only [Matrix.transpose_apply, summand, mixedProduct, weighted, Matrix.of_apply, stage,
    kernel, ← mul_assoc, Finset.prod_mul_distrib]

/-- The triangular determinant identity, before any normalization.
No gap condition, order, or nonvanishing of the weights is required. -/
theorem sum_summand (r : Regular q p) :
    (∑ σ, summand q p α β σ) = diagonalProduct q * (kernel q p α β).det := by
  have he : kernel q p α β = weighted q p α β ∅ := by
    ext i j
    simp [kernel, weighted, stage]
  rw [sum_eq_det, he, det_weighted, det_weighted, det_stage q p r Finset.univ]
  unfold diagonalProduct
  ring

/-- Gaps in a legal presented word are either negative or greater than one. -/
def Legal : Prop := ∀ a b, a < b → q b - q a < 0 ∨ 1 < q b - q a

theorem factor_pos (l : Legal q) (a b : Fin h) : 0 < factor q a b := by
  unfold factor
  split
  · rename_i hlt
    apply sub_pos.mpr
    rcases l a b hlt with hn | hp
    · exact (inv_lt_zero.mpr hn).trans zero_lt_one
    · exact inv_lt_one_of_one_lt₀ hp
  · exact zero_lt_one

/-- The product of square roots in the signed vertical word coefficient. -/
def root : ℝ := ∏ a, ∏ b, Real.sqrt (factor q a b)

theorem root_pos (l : Legal q) : 0 < root q :=
  Finset.prod_pos fun a _ => Finset.prod_pos fun b _ =>
    Real.sqrt_pos_of_pos (factor_pos q l a b)

theorem root_sq (l : Legal q) : root q ^ 2 = diagonalProduct q := by
  simp only [root, diagonalProduct, ← Finset.prod_pow,
    Real.sq_sqrt (factor_pos q l _ _).le]

/-- Equation (1) evaluated before taking limits. -/
def W (σ : Perm (Fin h)) : ℝ :=
  (root q)⁻¹ / Real.sqrt (h.factorial : ℝ) * summand q p α β σ

/-- The normalized sum for a single presented output order. -/
theorem sum_W (r : Regular q p) (l : Legal q) :
    (∑ σ, W q p α β σ) =
      root q / Real.sqrt (h.factorial : ℝ) * (kernel q p α β).det := by
  simp only [W, ← Finset.mul_sum, sum_summand q p α β r, ← root_sq q l]
  have hq := (root_pos q l).ne'
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← mul_assoc, sq,
    ← mul_assoc, inv_mul_cancel₀ hq, one_mul]

/-- The signed coefficient relative to a reference output order, normally
increasing content. -/
def V (τ : Perm (Fin h)) : ℝ :=
  ((Perm.sign τ : ℤ) : ℝ) * (root (q ∘ τ) / Real.sqrt (h.factorial : ℝ))

/-- Reordering the rows supplies exactly the output permutation sign.
Here q and p are the reference lists and τ is the presented row order. -/
theorem signed_window (r : Regular q p) (τ : Perm (Fin h)) (l : Legal (q ∘ τ)) :
    (∑ σ, W (q ∘ τ) p (α ∘ τ) β σ) = V q τ * (kernel q p α β).det := by
  have rt : Regular (q ∘ τ) p :=
    ⟨r.distinct.comp τ.injective, fun i j => r.no_pole (τ i) j⟩
  have he : kernel (q ∘ τ) p (α ∘ τ) β = (kernel q p α β).submatrix τ id := rfl
  rw [sum_W _ _ _ _ rt l, he, Matrix.det_permute, V]
  ring

/-! ## Normalization over output orders

At a potential first letter, the product of its contributions against the
remaining letters is a residue. The sum of these residues is the number
of possible first letters. This lets the proof recurse on the word length
without any representation-theoretic assumptions. -/

private def pencil (s : Finset (Fin h)) (t : ℝ) : ℝ :=
  ∏ a ∈ s, (1 + (t - q a)⁻¹)

private theorem pencil_insert {s : Finset (Fin h)} {k : Fin h} (hk : k ∉ s) (t : ℝ) :
    pencil q (insert k s) t = (1 + (t - q k)⁻¹) * pencil q s t :=
  Finset.prod_insert hk

private theorem split_term {t x y : ℝ} (tx : t ≠ x) (ty : t ≠ y) (xy : x ≠ y)
    (c : ℝ) :
    (1 + (t - x)⁻¹) * (c * (t - y)⁻¹) =
      (c * (x - y)⁻¹) * (t - x)⁻¹ + ((1 + (y - x)⁻¹) * c) * (t - y)⁻¹ := by
  rw [← neg_sub x y, inv_neg]
  have tx' := sub_ne_zero.mpr tx
  have ty' := sub_ne_zero.mpr ty
  have xy' := sub_ne_zero.mpr xy
  field_simp
  ring

/-- A partial-fraction expansion whose value at an existing node is used
only after removing that node. Inside each residue the factor at the node
itself is one by the totalized inverse convention. -/
private theorem pencil_partial (inj : Function.Injective q) (s : Finset (Fin h))
    (t : ℝ) (ht : ∀ i ∈ s, t ≠ q i) :
    pencil q s t = 1 + ∑ i ∈ s, pencil q s (q i) * (t - q i)⁻¹ := by
  induction s using Finset.induction_on generalizing t with
  | empty => simp [pencil]
  | @insert k s hk ih =>
    have tk := ht k (Finset.mem_insert_self k s)
    have ki : ∀ i ∈ s, q k ≠ q i := fun i hi => inj.ne (by rintro rfl; contradiction)
    have ti : ∀ i ∈ s, t ≠ q i := fun i hi => ht i (Finset.mem_insert_of_mem hi)
    rw [pencil_insert q hk, ih t ti, Finset.sum_insert hk, pencil_insert q hk (q k)]
    simp only [sub_self, inv_zero, add_zero, one_mul]
    rw [ih (q k) ki, mul_add, Finset.mul_sum]
    rw [Finset.sum_congr rfl (fun i hi => split_term tk (ti i hi) (ki i hi) (pencil q s (q i)))]
    simp only [pencil_insert q hk, Finset.sum_add_distrib, ← Finset.sum_mul]
    ring

private theorem sum_pencil (inj : Function.Injective q) (s : Finset (Fin h)) :
    (∑ i ∈ s, pencil q s (q i)) = (s.card : ℝ) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert k s hk ih =>
    have ki : ∀ i ∈ s, q k ≠ q i := fun i hi => inj.ne (by rintro rfl; contradiction)
    have term (i : Fin h) : pencil q (insert k s) (q i) =
        pencil q s (q i) - pencil q s (q i) * (q k - q i)⁻¹ := by
      rw [pencil_insert q hk, ← neg_sub (q k) (q i), inv_neg]
      ring
    rw [Finset.sum_insert hk, pencil_insert q hk (q k), Finset.card_insert_of_notMem hk]
    simp only [sub_self, inv_zero, add_zero, one_mul, Nat.cast_add, Nat.cast_one]
    rw [pencil_partial q inj s (q k) ki, Finset.sum_congr rfl (fun i _ => term i),
      Finset.sum_sub_distrib, ih]
    ring

private theorem diagonal_succ (w : Fin (h+1) → ℝ) :
    diagonalProduct w =
      pencil w Finset.univ (w 0) * diagonalProduct (w ∘ Fin.succ) := by
  unfold diagonalProduct
  rw [Fin.prod_univ_succ]
  congr 1
  · unfold pencil
    refine Finset.prod_congr rfl fun b _ => ?_
    cases b using Fin.cases with
    | zero => simp [factor]
    | succ b =>
      simp only [factor, Fin.succ_pos, if_true, ← neg_sub (w 0) (w b.succ), inv_neg, sub_neg_eq_add]
  · refine Finset.prod_congr rfl fun a _ => ?_
    rw [Fin.prod_univ_succ]
    simp [factor]

private def tailWord (w : Fin (h+1) → ℝ) (k : Fin (h+1)) (i : Fin h) : ℝ :=
  w (swap 0 k i.succ)

private theorem diagonal_perm_succ (w : Fin (h+1) → ℝ) (k : Fin (h+1)) (σ : Perm (Fin h)) :
    diagonalProduct (w ∘ Perm.decomposeFin.symm (k, σ)) =
      pencil w Finset.univ (w k) * diagonalProduct (tailWord w k ∘ σ) := by
  rw [diagonal_succ, Function.comp_apply, Perm.decomposeFin_symm_apply_zero]
  congr 1
  · exact Equiv.prod_comp (Perm.decomposeFin.symm (k, σ)) fun i => 1 + (w k - w i)⁻¹
  · congr 1
    funext i
    simp [tailWord]

/-- The rational identity underlying the normalization. It even holds for
arbitrary distinct real coordinates, allowing signed products. -/
theorem sum_diagonal (inj : Function.Injective q) :
    (∑ τ : Perm (Fin h), diagonalProduct (q ∘ τ)) = (h.factorial : ℝ) := by
  induction h with
  | zero => simp [diagonalProduct]
  | succ h ih =>
    have ti (k : Fin (h+1)) : Function.Injective (tailWord q k) :=
      inj.comp ((swap 0 k).injective.comp (Fin.succ_injective h))
    rw [← Equiv.sum_comp Perm.decomposeFin.symm, Fintype.sum_prod_type]
    simp only [diagonal_perm_succ, ← Finset.mul_sum, ih _ (ti _), ← Finset.sum_mul]
    rw [sum_pencil q inj Finset.univ, Finset.card_univ, Fintype.card_fin, Nat.factorial_succ,
      Nat.cast_mul]

/-- Distinct integer contents satisfy this spacing condition. At gap one
the reversed order has zero weight. -/
def Separated : Prop := ∀ a b, a ≠ b → q b - q a < 0 ∨ 1 ≤ q b - q a

theorem separated_of_int (z : Fin h → ℤ) (inj : Function.Injective z) :
    Separated (fun i => (z i : ℝ)) := by
  intro a b hn
  dsimp only
  have hne := inj.ne hn
  rcases lt_or_gt_of_ne hne with l | g
  · right
    exact_mod_cast show (1 : ℤ) ≤ z b - z a by omega
  · left
    exact_mod_cast show z b - z a < 0 by omega

theorem Separated.injective (s : Separated q) : Function.Injective q := by
  intro a b he
  by_contra hn
  simpa [he, not_le.mpr (zero_lt_one : (0 : ℝ) < 1)] using s a b hn

theorem Separated.permute (s : Separated q) (τ : Perm (Fin h)) : Separated (q ∘ τ) :=
  fun a b hne => s (τ a) (τ b) (τ.injective.ne hne)

theorem root_zero (s : Separated q) (l : ¬ Legal q) : root q = 0 := by
  unfold Legal at l
  push Not at l
  obtain ⟨a, b, hab, hn, hp⟩ := l
  have he := le_antisymm hp ((s a b hab.ne).resolve_left (not_lt.mpr hn))
  apply Finset.prod_eq_zero (Finset.mem_univ a)
  apply Finset.prod_eq_zero (Finset.mem_univ b)
  simp [factor, hab, he]

theorem root_sq_separated (s : Separated q) : root q ^ 2 = diagonalProduct q := by
  have nn (a b : Fin h) : 0 ≤ factor q a b := by
    unfold factor
    split
    · rename_i hlt
      apply sub_nonneg.mpr
      rcases s a b hlt.ne with hn | hp
      · exact (inv_lt_zero.mpr hn).le.trans zero_le_one
      · exact inv_le_one_of_one_le₀ hp
    · exact zero_le_one
  simp only [root, diagonalProduct, ← Finset.prod_pow, Real.sq_sqrt (nn _ _)]

theorem V_sq (s : Separated q) (τ : Perm (Fin h)) :
    V q τ ^ 2 = diagonalProduct (q ∘ τ) / (h.factorial : ℝ) := by
  have hs : (((Perm.sign τ : ℤ) : ℝ)) ^ 2 = 1 := by
    rw [← Int.cast_pow, ← Units.val_pow_eq_pow_val, Int.units_sq]
    simp
  rw [V, mul_pow, hs, one_mul, div_pow, root_sq_separated _ (s.permute q τ),
    Real.sq_sqrt (Nat.cast_nonneg _)]

/-- The signed output vector has unit norm, with illegal orders assigned zero. -/
theorem sum_V_sq (s : Separated q) : (∑ τ, V q τ ^ 2) = 1 := by
  simp only [V_sq q s, div_eq_mul_inv, ← Finset.sum_mul, sum_diagonal q (s.injective q)]
  exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr (Nat.factorial_pos h).ne')

open scoped Classical in
theorem sum_legal_V_sq (s : Separated q) :
    (∑ τ : Perm (Fin h) with Legal (q ∘ (τ : Perm (Fin h))), V q τ ^ 2) = 1 := by
  rw [← sum_V_sq q s, Finset.sum_filter]
  refine Finset.sum_congr rfl fun τ _ => ?_
  by_cases l : Legal (q ∘ τ)
  · simp [l]
  · simp [l, V, root_zero _ (s.permute q τ) l]

end Fourier.Triangular
