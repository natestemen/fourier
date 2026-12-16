import Fourier.Triangular

/-!
# Clearing the mixed-kernel poles at forced coordinates

Multiply column j by all its row gaps. At position b the resulting
polynomial has one factor for each row a. It is the raised gap for a < b,
one for a = b, and the original gap for a > b. This makes both zero tests
of §4 of the exterior lemma literal zero factors. The pivot identity still
holds at coincident row and column contents.

The matching column in the unshifted polynomial matrix is supported only on
its forced row. Thus after normalizing the nonzero gaps its determinant is
the one with a +1 wire and zeros off the forced block, in the original order.
-/

noncomputable section
namespace Fourier.Triangular
open Equiv
open scoped Matrix Classical

variable {h : ℕ}

def gap (x : ℝ) : Option ℝ → ℝ
  | none => 1
  | some y => x - y

def raised (x : ℝ) : Option ℝ → ℝ
  | none => 1
  | some y => x - y + 1

theorem gap_ne_zero {x : ℝ} {y : Option ℝ} (hy : y ≠ some x) : gap x y ≠ 0 := by
  cases y with
  | none => exact one_ne_zero
  | some y => exact sub_ne_zero.mpr fun e => hy (congrArg some e.symm)

private theorem raised_step {x z : ℝ} (hx : z ≠ x) (y : Option ℝ) :
    raised x y = (1 - (z - x)⁻¹) * gap x y + (z - x)⁻¹ * gap z y := by
  cases y with
  | none => simp [gap, raised]
  | some y =>
    have hzx := sub_ne_zero.mpr hx
    simp only [gap, raised]
    field_simp
    ring

variable (q : Fin h → ℝ) (p : Fin h → Option ℝ)

def piece (s : Finset (Fin h)) (a b j : Fin h) : ℝ :=
  if a = b then 1 else
  if a ∈ s ∧ a < b then raised (q a) (p j) else gap (q a) (p j)

/-- At the final stage this is the mixed column with all denominators
cleared, including the same-time denominator. -/
def polynomialStage (s : Finset (Fin h)) : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun b j => ∏ a, piece q p s a b j

private theorem separate_factors (f : Fin h → ℝ) (k b : Fin h) (hkb : k ≠ b) :
    (∏ a, f a) = f k * f b * ∏ a ∈ (Finset.univ.erase k).erase b, f a := by
  rw [mul_assoc, Finset.mul_prod_erase _ _ (Finset.mem_erase.mpr ⟨hkb.symm, Finset.mem_univ b⟩),
    Finset.mul_prod_erase _ _ (Finset.mem_univ k)]

private theorem polynomial_insert (inj : Function.Injective q)
    (s : Finset (Fin h)) (k : Fin h) (hs : ∀ a ∈ s, a < k) (b j : Fin h) :
    polynomialStage q p (insert k s) b j =
      factor q k b * polynomialStage q p s b j +
        (if k < b then (q b - q k)⁻¹ else 0) * polynomialStage q p s k j := by
  have hn : k ∉ s := fun hk => (lt_irrefl k) (hs k hk)
  simp only [polynomialStage, Matrix.of_apply, factor]
  by_cases hkb : k < b
  · let t := (Finset.univ.erase k).erase b
    have same : (∏ a ∈ t, piece q p (insert k s) a b j) = ∏ a ∈ t, piece q p s a b j := by
      refine Finset.prod_congr rfl fun a ha => ?_
      obtain ⟨-, hak, -⟩ := (show a ≠ b ∧ a ≠ k ∧ a ∈ Finset.univ by simpa [t] using ha)
      simp [piece, hak]
    have shared : (∏ a ∈ t, piece q p s a k j) = ∏ a ∈ t, piece q p s a b j := by
      refine Finset.prod_congr rfl fun a ha => ?_
      obtain ⟨hab, hak, -⟩ := (show a ≠ b ∧ a ≠ k ∧ a ∈ Finset.univ by simpa [t] using ha)
      by_cases ha' : a ∈ s
      · simp [piece, hak, hab, ha', hs a ha', (hs a ha').trans hkb]
      · simp [piece, hak, hab, ha']
    rw [separate_factors _ k b hkb.ne, separate_factors (fun a => piece q p s a b j) k b hkb.ne,
      separate_factors (fun a => piece q p s a k j) k b hkb.ne, same, shared]
    simp only [piece, hkb.ne, hkb.ne.symm, hn, hkb, not_lt.mpr hkb.le, Finset.mem_insert,
      true_or, true_and, false_and, and_false, if_false, if_true,
      raised_step (inj.ne hkb.ne.symm) (p j)]
    ring
  · simp only [hkb, if_false, one_mul, zero_mul, add_zero]
    refine Finset.prod_congr rfl fun a _ => ?_
    by_cases hak : a = k
    · subst a
      simp [piece, hkb]
    · simp [piece, hak]

theorem det_polynomialStage (inj : Function.Injective q) :
    (polynomialStage q p Finset.univ).det =
      diagonalProduct q * (polynomialStage q p ∅).det :=
  det_stages q (polynomialStage q p) (polynomial_insert q p inj) Finset.univ

def forcedRow (i : Fin h) : Prop := ∃ j, p j = some (q i)

def forcedCol (j : Fin h) : Prop := ∃ i, p j = some (q i)

/-- Remove only the nonzero gaps. The coincident ones have already been
cancelled against the matching pair of weights. -/
def columnScale (j : Fin h) : ℝ :=
  ∏ a, if p j = some (q a) then 1 else bare (q a) (p j)

theorem bare_mul_gap {x : ℝ} {y : Option ℝ} (hy : y ≠ some x) :
    bare x y * gap x y = 1 := by
  have hg : bare x y = (gap x y)⁻¹ := by cases y <;> simp [bare, gap]
  rw [hg, inv_mul_cancel₀ (gap_ne_zero hy)]

theorem bare_mul_raised {x : ℝ} {y : Option ℝ} (hy : y ≠ some x) :
    bare x y * raised x y = shift x y := by
  cases y with
  | none => simp [bare, raised, shift]
  | some y =>
    have hg := bare_mul_gap hy
    simp [raised, shift, bare, mul_add, show (x-y)⁻¹ * (x-y) = 1 from hg]

private theorem column_match (inj : Function.Injective q) (i j : Fin h)
    (hm : p j = some (q i)) :
    columnScale q p j * polynomialStage q p ∅ i j = 1 := by
  simp only [columnScale, polynomialStage, Matrix.of_apply, ← Finset.prod_mul_distrib]
  refine Finset.prod_eq_one fun a _ => ?_
  by_cases ha : a = i
  · simp [ha, piece, hm]
  · have hn : p j ≠ some (q a) := fun e => ha (inj (Option.some.inj (e.symm.trans hm)))
    simpa only [if_neg hn, piece, if_neg ha, Finset.notMem_empty, false_and, if_false]
      using bare_mul_gap hn

private theorem column_other (i j k : Fin h) (hm : p j = some (q k)) (hne : k ≠ i) :
    polynomialStage q p ∅ i j = 0 := by
  apply Finset.prod_eq_zero (Finset.mem_univ k)
  simp [piece, hne, hm, gap]

private theorem column_free (s : Finset (Fin h)) (i j : Fin h) (hf : ¬ forcedCol q p j) :
    columnScale q p j * polynomialStage q p s i j = stage q p s i j := by
  have hn (a : Fin h) : p j ≠ some (q a) := fun e => hf ⟨a, e⟩
  simp only [columnScale, polynomialStage, stage, Matrix.of_apply, ← Finset.prod_mul_distrib,
    if_neg (hn _)]
  have aux : (∏ a, if a = i then bare (q i) (p j) else 1) = bare (q i) (p j) := by simp
  have filt : (∏ a, if a ∈ s then mixed q p a i j else 1) = ∏ a ∈ s, mixed q p a i j := by
    rw [← Finset.prod_filter]
    simp
  rw [← aux, ← filt, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun a _ => ?_
  by_cases hai : a = i
  · simp [hai, piece, mixed]
  by_cases ha : a ∈ s
  · by_cases hb : a < i
    · simp [piece, mixed, hai, ha, hb, bare_mul_raised (hn a)]
    · simp [piece, mixed, hai, ha, hb, bare_mul_gap (hn a)]
  · simp [piece, hai, ha, bare_mul_gap (hn a)]

variable (α β : Fin h → ℝ)

/-- The endpoint with forced matches wired to +1. All labels retain
their original order, so this includes both cofactor signs. -/
def wired : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j =>
    if p j = some (q i) then 1 else
    if forcedRow q p i ∨ forcedCol q p j then 0 else kernel q p α β i j

def rowWeight (i : Fin h) : ℝ := if forcedRow q p i then 1 else α i

def colWeight (j : Fin h) : ℝ :=
  (if forcedCol q p j then 1 else β j) * columnScale q p j

def scaled (s : Finset (Fin h)) : Matrix (Fin h) (Fin h) ℝ :=
  Matrix.of fun i j => rowWeight q p α i * (colWeight q p β j * polynomialStage q p s i j)

theorem scaled_match (inj : Function.Injective q) (i j : Fin h) (hm : p j = some (q i)) :
    scaled q p α β ∅ i j = 1 := by
  have hr : forcedRow q p i := ⟨j, hm⟩
  have hc : forcedCol q p j := ⟨i, hm⟩
  simp [scaled, rowWeight, colWeight, hr, hc, column_match q p inj i j hm]

theorem scaled_other (i j k : Fin h) (hm : p j = some (q k)) (hne : k ≠ i) :
    scaled q p α β ∅ i j = 0 := by
  simp [scaled, column_other q p i j k hm hne]

theorem scaled_free (s : Finset (Fin h)) (i j : Fin h)
    (hr : ¬ forcedRow q p i) (hc : ¬ forcedCol q p j) :
    scaled q p α β s i j = α i * (β j * stage q p s i j) := by
  simp [scaled, rowWeight, colWeight, hr, hc, mul_assoc, column_free q p s i j hc]

/-- Every nonzero determinant term uses the matching row of every forced
column, so entries from forced rows into free columns can be zeroed. -/
theorem det_scaled_empty (inj : Function.Injective q) :
    (scaled q p α β ∅).det = (wired q p α β).det := by
  rw [Matrix.det_apply', Matrix.det_apply']
  refine Finset.sum_congr rfl fun σ _ => ?_
  congr 1
  by_cases good : ∀ j, forcedCol q p j → p j = some (q (σ j))
  · refine Finset.prod_congr rfl fun j _ => ?_
    by_cases hc : forcedCol q p j
    · have hm := good j hc
      rw [scaled_match q p α β inj _ _ hm]
      simp [wired, hm]
    · have hr : ¬ forcedRow q p (σ j) := by
        rintro ⟨k, hk⟩
        have he := good k ⟨σ j, hk⟩
        have eq := σ.injective (inj (Option.some.inj (he.symm.trans hk)))
        subst k
        exact hc ⟨σ j, hk⟩
      have hn : p j ≠ some (q (σ j)) := fun e => hc ⟨σ j, e⟩
      rw [scaled_free q p α β ∅ _ _ hr hc]
      simp [wired, hr, hc, hn, stage, kernel]
  · push Not at good
    obtain ⟨j, hc, hn⟩ := good
    obtain ⟨k, hk⟩ := hc
    have hne : k ≠ σ j := by rintro rfl; contradiction
    have hz : wired q p α β (σ j) j = 0 := by
      have hf : forcedCol q p j := ⟨k, hk⟩
      simp [wired, hn, hf]
    trans 0
    · apply Finset.prod_eq_zero (Finset.mem_univ j)
      exact scaled_other q p α β _ j k hk hne
    · symm
      apply Finset.prod_eq_zero (Finset.mem_univ j)
      exact hz

private theorem det_scaled (s : Finset (Fin h)) :
    (scaled q p α β s).det =
      (∏ i, rowWeight q p α i) * ((∏ j, colWeight q p β j) * (polynomialStage q p s).det) := by
  rw [← Matrix.det_mul_row, ← Matrix.det_mul_column]
  rfl

/-- An everywhere-defined algebraic path expression after cancellation.
The weights α and β on the free nodes are those of the reduced kernel.
Values supplied on the forced nodes are ignored. -/
def clearedW (σ : Perm (Fin h)) : ℝ :=
  (root q)⁻¹ / Real.sqrt (h.factorial : ℝ) *
    (((Perm.sign σ : ℤ) : ℝ) * ∏ b, scaled q p α β Finset.univ b (σ b))

/-- At strict parameters this agrees with (1) individually for each order. -/
theorem clearedW_regular (r : Regular q p) (σ : Perm (Fin h)) :
    clearedW q p α β σ = W q p α β σ := by
  have hr (i) : ¬ forcedRow q p i := by rintro ⟨j, hj⟩; exact r.no_pole i j hj
  have hc (j) : ¬ forcedCol q p j := by rintro ⟨i, hi⟩; exact r.no_pole i j hi
  simp only [clearedW, W, scaled_free q p α β Finset.univ _ _ (hr _) (hc _), stage,
    Matrix.of_apply, summand, kernel, mixedProduct, ← mul_assoc, Finset.prod_mul_distrib]

/-- Test 1. An old forced content occurring too early is a zero factor. -/
theorem late_forced_zero (σ : Perm (Fin h)) {a b : Fin h} (hba : b < a)
    (hm : p (σ b) = some (q a)) : clearedW q p α β σ = 0 := by
  have hz : polynomialStage q p Finset.univ b (σ b) = 0 := by
    apply Finset.prod_eq_zero (Finset.mem_univ a)
    simp [piece, hba.ne.symm, not_lt.mpr hba.le, gap, hm]
  have hp : (∏ i, scaled q p α β Finset.univ i (σ i)) = 0 := by
    apply Finset.prod_eq_zero (Finset.mem_univ b)
    simp [scaled, hz]
  simp [clearedW, hp]

/-- Test 2. A prior output exactly one below a future input is a zero factor. -/
theorem unit_gap_zero (σ : Perm (Fin h)) {a b : Fin h} (hab : a < b)
    (hm : p (σ b) = some (q a + 1)) : clearedW q p α β σ = 0 := by
  have hz : polynomialStage q p Finset.univ b (σ b) = 0 := by
    apply Finset.prod_eq_zero (Finset.mem_univ a)
    simp [piece, hab.ne, hab, raised, hm]
  have hp : (∏ i, scaled q p α β Finset.univ i (σ i)) = 0 := by
    apply Finset.prod_eq_zero (Finset.mem_univ b)
    simp [scaled, hz]
  simp [clearedW, hp]

/-- The two chronological boundary tests after deleting the blocked pairs. -/
def Admissible (σ : Perm (Fin h)) : Prop :=
  (∀ a b, b < a → p (σ b) ≠ some (q a)) ∧
  (∀ a b, a < b → p (σ b) ≠ some (q a + 1))

theorem inadmissible_zero (σ : Perm (Fin h)) (bad : ¬ Admissible q p σ) :
    clearedW q p α β σ = 0 := by
  unfold Admissible at bad
  by_cases h₁ : ∀ a b, b < a → p (σ b) ≠ some (q a)
  · have h₂ : ¬ ∀ a b, a < b → p (σ b) ≠ some (q a + 1) := fun h => bad ⟨h₁, h⟩
    push Not at h₂
    obtain ⟨a, b, hab, hm⟩ := h₂
    exact unit_gap_zero q p α β σ hab hm
  · push Not at h₁
    obtain ⟨a, b, hba, hm⟩ := h₁
    exact late_forced_zero q p α β σ hba hm

theorem sum_clearedW (inj : Function.Injective q) (l : Legal q) :
    (∑ σ, clearedW q p α β σ) =
      root q / Real.sqrt (h.factorial : ℝ) * (wired q p α β).det := by
  have hd : (scaled q p α β Finset.univ).det = diagonalProduct q * (wired q p α β).det := by
    rw [← det_scaled_empty q p α β inj, det_scaled, det_scaled, det_polynomialStage q p inj]
    ring
  have ht := Matrix.det_apply' (scaled q p α β Finset.univ)ᵀ
  simp only [Matrix.det_transpose, Matrix.transpose_apply] at ht
  simp only [clearedW, ← Finset.mul_sum, ← ht, hd, ← root_sq q l]
  have hq := (root_pos q l).ne'
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← mul_assoc, sq,
    ← mul_assoc, inv_mul_cancel₀ hq, one_mul]

theorem wired_permute (τ : Perm (Fin h)) :
    wired (q ∘ τ) p (α ∘ τ) β = (wired q p α β).submatrix τ id := by
  have hc (j) : forcedCol (q ∘ τ) p j ↔ forcedCol q p j := by
    constructor
    · rintro ⟨i, hi⟩
      exact ⟨τ i, hi⟩
    · rintro ⟨i, hi⟩
      exact ⟨τ.symm i, by simpa using hi⟩
  ext i j
  simp [wired, hc, forcedRow, kernel]

/-- Main boundary formula. Sum only orders surviving both tests.
The determinant is in reference order, including the cofactor signs
for any number of forced matches, with or without the star. -/
theorem signed_window_boundary (inj : Function.Injective q)
    (τ : Perm (Fin h)) (l : Legal (q ∘ τ)) :
    (∑ σ with Admissible (q ∘ τ) p σ, clearedW (q ∘ τ) p (α ∘ τ) β σ) =
      V q τ * (wired q p α β).det := by
  have he : (∑ σ with Admissible (q ∘ τ) p σ, clearedW (q ∘ τ) p (α ∘ τ) β σ) =
      ∑ σ, clearedW (q ∘ τ) p (α ∘ τ) β σ := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun σ _ => ?_
    split
    · rfl
    · exact (inadmissible_zero _ _ _ _ σ (by assumption)).symm
  rw [he, sum_clearedW _ _ _ _ (inj.comp τ.injective) l, wired_permute, Matrix.det_permute, V]
  ring

/-- Consecutive input contents straddle a matching output at the lower
content. This is the combinatorial consequence of interlacing used to
exclude reversed old chains once blocked pairs have been deleted. -/
def LowerForced : Prop :=
  ∀ i j y, p i = some y → p j = some (y + 1) → ∃ a, q a = y

/-- Only old letters enter this condition. The star can be anywhere. -/
def OldLegal (σ : Perm (Fin h)) : Prop :=
  ∀ i j y, i < j → p (σ i) = some y → p (σ j) ≠ some (y + 1)

theorem Admissible.oldLegal (σ : Perm (Fin h)) (ok : Admissible q p σ)
    (hf : LowerForced q p) : OldLegal p σ := by
  intro i j y hij hi hj
  obtain ⟨a, rfl⟩ := hf (σ i) (σ j) y hi hj
  have hai : a ≤ i := le_of_not_gt fun hia => ok.1 a i hia hi
  exact ok.2 a j (hai.trans_lt hij) hj

theorem illegal_old_zero (σ : Perm (Fin h)) (hf : LowerForced q p) (bad : ¬ OldLegal p σ) :
    clearedW q p α β σ = 0 :=
  inadmissible_zero q p α β σ fun ok => bad (ok.oldLegal q p σ hf)

/-- If the output orders are spaced, the surviving amplitudes have the
full norm of the minor, with no additional multiplicity factor. -/
theorem boundary_sum_sq (s : Separated q) :
    (∑ τ : Perm (Fin h) with Legal (q ∘ (τ : Perm (Fin h))),
      (∑ σ with Admissible (q ∘ τ) p σ, clearedW (q ∘ τ) p (α ∘ τ) β σ) ^ 2) =
    (wired q p α β).det ^ 2 := by
  conv_rhs => rw [← one_mul ((wired q p α β).det ^ 2), ← sum_legal_V_sq q s, Finset.sum_mul]
  refine Finset.sum_congr rfl fun τ ht => ?_
  rw [signed_window_boundary q p α β (s.injective q) τ (Finset.mem_filter.mp ht).2, mul_pow]

end Fourier.Triangular
