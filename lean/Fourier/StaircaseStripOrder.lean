import Fourier.StripOrders

/-!
# First box of a signed strip word

We emit the first box instead of deleting the last. The signed content
stored by `StripSeed` is column minus row on a vertical strip and its
negative on a horizontal strip. In this convention the candidates are
the **upper** endpoints of the occupied integer intervals. Removing the
entry of rank i costs i inversions in the alternating case. No division
by the amplitude of a particular order is required.
-/

noncomputable section
namespace Fourier.Staircase.Peel
open Equiv Strip Triangular

variable {k : ℕ} (i : Fin (k+1)) (τ : Perm (Fin k))

def prepend : Perm (Fin (k+1)) := i.cycleRange.symm * Perm.decomposeFin.symm (0,τ)

@[simp] theorem first : prepend i τ 0 = i := by
  rw [prepend,Perm.mul_apply,Perm.decomposeFin_symm_apply_zero,Equiv.symm_apply_eq,
    Fin.cycleRange_self]

@[simp] theorem rest (l : Fin k) : prepend i τ l.succ = i.succAbove (τ l) := by
  rw [prepend,Perm.mul_apply,Perm.decomposeFin_symm_apply_succ,Equiv.swap_self,
    Equiv.refl_apply,Equiv.symm_apply_eq,Fin.cycleRange_succAbove]

theorem parity : (prepend i τ).sign = (-1 : ℤˣ)^i.val * τ.sign := by
  rw [prepend, Perm.sign_mul, Perm.sign_symm, Fin.sign_cycleRange,
    Perm.decomposeFin.symm_sign,if_pos rfl,one_mul]
  rfl

def orders (k : ℕ) : Fin (k+1) × Perm (Fin k) ≃ Perm (Fin (k+1)) :=
  Equiv.ofBijective (fun p => prepend p.1 p.2) (by
    rw [Fintype.bijective_iff_injective_and_card]
    constructor
    · rintro ⟨i,σ⟩ ⟨j,π⟩ he
      change prepend i σ = prepend j π at he
      have e : i = j := by simpa using DFunLike.congr_fun he (0 : Fin (k+1))
      subst j
      have e' : σ = π := by
        apply Equiv.ext
        intro l
        exact i.succAbove_right_injective (by simpa using DFunLike.congr_fun he l.succ)
      rw [e']
    · simp [Fintype.card_perm,Nat.factorial_succ])

def mass {n : ℕ} (q : Fin n → ℝ) (j : Fin n) := ∏ l, (1 + (q j - q l)⁻¹)

theorem term {n : ℕ} {q : Fin n → ℝ} (sep : Separated q) (j l : Fin n) :
    0 ≤ 1 + (q j - q l)⁻¹ := by
  by_cases h : j = l
  · simp [h]
  rcases sep j l h with lt|ge
  · exact add_nonneg zero_le_one (inv_nonneg.mpr (sub_nonneg.mpr (sub_neg.mp lt).le))
  · rw [← neg_sub (q l),inv_neg,← sub_eq_add_neg]
    exact sub_nonneg.mpr (inv_le_one_of_one_le₀ ge)

theorem nonneg {n : ℕ} {q : Fin n → ℝ} (sep : Separated q) (j : Fin n) :
    0 ≤ mass q j := Finset.prod_nonneg fun l _ => term sep j l

variable {q : Fin (k+1) → ℝ}

theorem split_root (sep : Separated q) :
    root (q ∘ prepend i τ) = Real.sqrt (mass q i) * root ((q ∘ i.succAbove) ∘ τ) := by
  rw [mass,Real.sqrt_prod _ (fun l _ => term sep i l),root,Fin.prod_univ_succ,root]
  congr 1
  · rw [← Equiv.prod_comp (prepend i τ) (fun l => Real.sqrt (1 + (q i - q l)⁻¹))]
    apply Finset.prod_congr rfl
    intro l _
    cases l using Fin.cases with
    | zero => simp [factor]
    | succ l =>
      simp only [factor, Fin.succ_pos, if_true, Function.comp_apply,first]
      rw [← neg_sub (q i),inv_neg,sub_neg_eq_add]
  · apply Finset.prod_congr rfl
    intro l _
    rw [Fin.prod_univ_succ]
    simp [factor]

def coefficient (s : Orientation) (q : Fin (k+1) → ℝ) (i : Fin (k+1)) :=
  s.phase ^ i.val * (Real.sqrt (mass q i) / Real.sqrt ((k : ℝ)+1))

theorem split_coeff (s : Orientation) (sep : Separated q) :
    s.coeff q (prepend i τ) =
      coefficient s q i * s.coeff (q ∘ i.succAbove) τ := by
  cases s
  · rw [Orientation.coeff,Orientation.coeff,V,V,coefficient,Orientation.phase,parity,
      Units.val_mul,split_root i τ sep,Nat.factorial_succ,
      Nat.cast_mul,Nat.cast_succ,Real.sqrt_mul (by positivity)]
    change ((((-1 : ℤ)^i.val * (τ.sign : ℤ) : ℤ) : ℝ) * _) = _
    push_cast
    simp only [div_eq_mul_inv,mul_inv_rev]
    ring
  · rw [Orientation.coeff,Orientation.coeff,H,H,coefficient,Orientation.phase,one_pow,one_mul,
      split_root i τ sep,Nat.factorial_succ,Nat.cast_mul,Nat.cast_succ,Real.sqrt_mul (by positivity)]
    simp only [div_eq_mul_inv,mul_inv_rev]
    ring

theorem separated (sep : Separated q) : Separated (q ∘ i.succAbove) :=
  fun _ _ h => sep _ _ (i.succAbove_right_injective.ne h)

theorem total (sep : Separated q) : ∑ j, mass q j = (k : ℝ) + 1 := by
  have e := Orientation.norm .horizontal sep
  rw [← Equiv.sum_comp (orders k), Fintype.sum_prod_type] at e
  have row (j : Fin (k+1)) :
      (∑ σ, Orientation.horizontal.coeff q (prepend j σ) ^ 2) = mass q j / ((k : ℝ)+1) := by
    simp only [split_coeff _ _ _ sep,mul_pow,← Finset.mul_sum,
      Orientation.norm _ (separated j sep),mul_one]
    rw [coefficient,Orientation.phase,one_pow,one_mul,div_pow,
      Real.sq_sqrt (nonneg sep j),Real.sq_sqrt (by positivity)]
  change (∑ j, ∑ σ, Orientation.horizontal.coeff q (prepend j σ) ^ 2) = 1 at e
  simp_rw [row] at e
  rwa [← Finset.sum_div,div_eq_iff (by positivity : (k:ℝ)+1 ≠ 0),one_mul] at e

end Fourier.Staircase.Peel
