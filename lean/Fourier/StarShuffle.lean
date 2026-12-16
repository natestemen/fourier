import Fourier.WindowProduct

/-!
# The star-last input gauge

Split the full permutation into a star position and an independent
permutation of the old letters. The signed source is exactly the old
vertical vector times a uniform signed star placement.
-/

noncomputable section
namespace Fourier.StarShuffle
open Equiv Triangular

variable {k : ℕ}


/-- Reference word with the star strictly after the old positions. -/
def withStar (w : Fin k → ℝ) : Fin (k+1) → Option ℝ := Fin.snoc (some ∘ w) none

/-- Move the star at t to the front, permute the remaining slots, then
interpret the result in the star-last reference gauge. -/
def shuffle (t : Fin (k+1)) (σ : Perm (Fin k)) : Perm (Fin (k+1)) :=
  (Fin.last k).cycleRange.symm * Perm.decomposeFin.symm (0, σ) * t.cycleRange

@[simp] theorem shuffle_star (t : Fin (k+1)) (σ : Perm (Fin k)) :
    shuffle t σ t = Fin.last k := by
  rw [shuffle, Perm.mul_apply, Perm.mul_apply, Fin.cycleRange_self,
    Perm.decomposeFin_symm_apply_zero, Equiv.symm_apply_eq, Fin.cycleRange_self]

@[simp] theorem shuffle_old (t : Fin (k+1)) (σ : Perm (Fin k)) (i : Fin k) :
    shuffle t σ (t.succAbove i) = (σ i).castSucc := by
  rw [shuffle, Perm.mul_apply, Perm.mul_apply, Fin.cycleRange_succAbove,
    Perm.decomposeFin_symm_apply_succ, Equiv.swap_self, Equiv.refl_apply,
    Equiv.symm_apply_eq, ← Fin.succAbove_last_apply, Fin.cycleRange_succAbove]

@[simp] theorem withStar_star (w : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) :
    withStar w (shuffle t σ t) = none := by simp [withStar]

@[simp] theorem withStar_old (w : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) (i : Fin k) :
    withStar w (shuffle t σ (t.succAbove i)) = some (w (σ i)) := by simp [withStar]

/-- The shuffle is a bijection. Thus the star position can be summed
independently of the old order, including when there are no old letters. -/
def split (k : ℕ) : Fin (k+1) × Perm (Fin k) ≃ Perm (Fin (k+1)) :=
  Equiv.ofBijective (fun z => shuffle z.1 z.2) (by
    rw [Fintype.bijective_iff_injective_and_card]
    constructor
    · rintro ⟨t,σ⟩ ⟨u,τ⟩ h
      change shuffle t σ = shuffle u τ at h
      have ht : t = u := (shuffle t σ).injective (by
        rw [shuffle_star, h, shuffle_star])
      subst u
      have hs : σ = τ := by
        apply Equiv.ext
        intro i
        apply Fin.castSucc_injective
        rw [← shuffle_old t σ i, h, shuffle_old]
      rw [hs]
    · simp [Fintype.card_perm, Nat.factorial_succ])

theorem shuffle_sign (t : Fin (k+1)) (σ : Perm (Fin k)) :
    (shuffle t σ).sign = (-1 : ℤˣ) ^ (k - t.val) * σ.sign := by
  have he : (-1 : ℤˣ) ^ k * (-1 : ℤˣ) ^ t.val = (-1 : ℤˣ) ^ (k - t.val) := by
    have hk : k = k - t.val + t.val := by omega
    conv => lhs; lhs; rhs; rw [hk]
    rw [pow_add, mul_assoc, ← sq, Int.units_sq, mul_one]
  rw [shuffle, Perm.sign_mul, Perm.sign_mul, Equiv.Perm.sign_symm,
    Fin.sign_cycleRange, Fin.val_last, Fin.sign_cycleRange, Perm.decomposeFin.symm_sign,
    if_pos rfl, one_mul, mul_right_comm, he]


theorem old_root (w : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) :
    oldRoot (withStar w) (shuffle t σ) = root (w ∘ σ) := by
  have h₁ (b : Fin (k+1)) : oldFactor (withStar w) (shuffle t σ) t b = 1 := by
    simp [oldFactor, withStar]
  have h₂ (a : Fin (k+1)) : oldFactor (withStar w) (shuffle t σ) a t = 1 := by
    cases hw : withStar w (shuffle t σ a) <;> simp only [oldFactor, hw, withStar_star] <;> simp
  unfold oldRoot root
  rw [Fin.prod_univ_succAbove _ t]
  simp only [h₁, Real.sqrt_one, Finset.prod_const_one, one_mul]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [Fin.prod_univ_succAbove _ t]
  simp only [h₂, Real.sqrt_one, one_mul]
  refine Finset.prod_congr rfl fun j _ => ?_
  simp [oldFactor, Fin.succAbove_lt_succAbove_iff, factor, withStar]

theorem no_star (w : Fin k → ℝ) (σ : Perm (Fin k)) :
    source (some ∘ w) σ = V w σ := by
  simp [source, V, oldRoot, root, oldFactor, factor]

/-- Exact star-last gauge. With k old letters and zero-based t, the star
crosses k−t old positions. Its normalization is 1 / √(k+1). -/
theorem source_shuffle (w : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) :
    source (withStar w) (shuffle t σ) =
      (-1 : ℝ) ^ (k - t.val) * V w σ / Real.sqrt ((k : ℝ) + 1) := by
  rw [source, shuffle_sign, old_root, V, Nat.factorial_succ, Nat.cast_mul,
    Nat.cast_add, Nat.cast_one, Real.sqrt_mul (by positivity), Units.val_mul,
    Units.val_pow_eq_pow_val]
  push_cast
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

theorem source_shuffle_sq (w : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) :
    source (withStar w) (shuffle t σ) ^ 2 = V w σ ^ 2 / ((k : ℝ) + 1) := by
  rw [source_shuffle, div_pow, mul_pow, ← pow_mul, Nat.mul_comm, pow_mul,
    Real.sq_sqrt (by positivity)]
  simp

theorem no_star_normalized (w : Fin k → ℝ) (s : Separated w) :
    (∑ σ : Perm (Fin k), source (some ∘ w) σ ^ 2) = 1 := by
  simp only [no_star, sum_V_sq w s]

theorem star_normalized (w : Fin k → ℝ) (s : Separated w) :
    (∑ π : Perm (Fin (k+1)), source (withStar w) π ^ 2) = 1 := by
  rw [← Equiv.sum_comp (split k), Fintype.sum_prod_type]
  change (∑ t, ∑ σ, source (withStar w) (shuffle t σ) ^ 2) = 1
  simp only [source_shuffle_sq, div_eq_mul_inv, ← Finset.sum_mul, sum_V_sq w s, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_add, Nat.cast_one]
  field_simp


/-- Changing the reference order multiplies every coefficient by the
same sign. In particular the norm is independent of the storage order. -/
theorem source_reindex (p : Fin k → Option ℝ) (ρ σ : Perm (Fin k)) :
    source (p ∘ ρ) σ = ((ρ.sign : ℤ) : ℝ) * source p (ρ * σ) := by
  have hs : ((ρ.sign : ℤ) : ℝ) ^ 2 = 1 := by
    rw [← Int.cast_pow, ← Units.val_pow_eq_pow_val, Int.units_sq]
    simp
  have hr : oldRoot (p ∘ ρ) σ = oldRoot p (ρ * σ) := rfl
  rw [source, source, Perm.sign_mul, Units.val_mul, Int.cast_mul, hr, ← mul_assoc,
    ← mul_assoc, ← sq, hs, one_mul]

private theorem reindex_sum (p : Fin k → Option ℝ) (ρ : Perm (Fin k)) :
    ∑ σ, source (p ∘ ρ) σ ^ 2 = ∑ σ, source p σ ^ 2 := by
  have hs : ((ρ.sign : ℤ) : ℝ) ^ 2 = 1 := by
    rw [← Int.cast_pow, ← Units.val_pow_eq_pow_val, Int.units_sq]
    simp
  simp only [source_reindex, mul_pow, hs, one_mul]
  exact Equiv.sum_comp (Equiv.mulLeft ρ) (fun σ => source p σ ^ 2)

/-- Spacing only concerns finite contents. -/
def Spaced (p : Fin k → Option ℝ) : Prop :=
  ∀ i j x y, p i = some x → p j = some y → x < y → 1 ≤ y - x

private theorem separated_old (p : Fin k → Option ℝ) (inj : Function.Injective p)
    (sp : Spaced p) {n : ℕ} (f : Fin n → Fin k) (hf : Function.Injective f)
    (w : Fin n → ℝ) (hw : ∀ i, p (f i) = some (w i)) : Separated w := by
  intro i j hne
  have h : w i ≠ w j := fun e => hne (hf (inj (by rw [hw, hw, e])))
  rcases lt_or_gt_of_ne h with le | gt
  · exact Or.inr (sp _ _ _ _ (hw i) (hw j) le)
  · exact Or.inl (sub_neg.mpr gt)

/-- Sum over all old orders with no star, or over all old orders and
all star positions when present. No reference-order promise is needed. -/
theorem normalized (p : Fin k → Option ℝ) (inj : Function.Injective p) (sp : Spaced p) :
    (∑ σ, source p σ ^ 2) = 1 := by
  by_cases h : ∃ i, p i = none
  · obtain ⟨t, ht⟩ := h
    cases k with
    | zero => exact Fin.elim0 t
    | succ k =>
      let w := fun i : Fin k => (p (t.succAbove i)).getD 0
      have hw (i : Fin k) : p (t.succAbove i) = some (w i) := by
        unfold w
        cases hh : p (t.succAbove i) with
        | none => exact False.elim (Fin.succAbove_ne t i (inj (hh.trans ht.symm)))
        | some x => rfl
      have he : p = withStar w ∘ shuffle t 1 := by
        funext j
        by_cases hj : j = t
        · subst j
          exact ht.trans (withStar_star w t 1).symm
        · obtain ⟨i, rfl⟩ := Fin.exists_succAbove_eq hj
          exact (hw i).trans (withStar_old w t 1 i).symm
      rw [he, reindex_sum]
      exact star_normalized w (separated_old p inj sp _ Fin.succAbove_right_injective w hw)
  · let w := fun i => (p i).getD 0
    have hw (i : Fin k) : p i = some (w i) := by
      unfold w
      cases hh : p i with
      | none => exact False.elim (h ⟨i,hh⟩)
      | some x => rfl
    have he : p = some ∘ w := funext hw
    rw [he]
    exact no_star_normalized w (separated_old p inj sp id Function.injective_id w hw)

theorem illegal_zero (p : Fin k → Option ℝ) (σ : Perm (Fin k)) (h : ¬ OldLegal p σ) :
    source p σ = 0 := by
  unfold OldLegal at h
  push Not at h
  obtain ⟨a, b, x, hab, ha, hb⟩ := h
  have hz : oldRoot p σ = 0 := by
    apply Finset.prod_eq_zero (Finset.mem_univ a)
    apply Finset.prod_eq_zero (Finset.mem_univ b)
    simp [oldFactor, hab, ha, hb]
  simp [source, hz]

open scoped Classical in
theorem legal_normalized (p : Fin k → Option ℝ) (inj : Function.Injective p) (sp : Spaced p) :
    (∑ σ with OldLegal p σ, source p σ ^ 2) = 1 := by
  rw [← normalized p inj sp, Finset.sum_filter]
  refine Finset.sum_congr rfl fun σ _ => ?_
  by_cases l : OldLegal p σ <;> simp [l, illegal_zero _ _]

end Fourier.StarShuffle
