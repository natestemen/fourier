import Mathlib.Data.Fintype.Perm
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Order.WellFounded
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Real.Basic

/-!
# Extending adjacent transpositions to all of Sₙ

Sort a permutation by swapping adjacent descents. Every such step
strictly decreases a nonnegative integer weight. When two steps are
available, the corresponding sorting paths rejoin after either two or
three steps. The monoid relations make their accumulated products equal.
-/

noncomputable section
open Equiv
namespace Fourier.PermLift

variable {n : ℕ}

private abbrev P (n : ℕ) := Perm (Fin n)

private def weight (p : P n) : ℕ := ∑ a, (n - a.val) * (p a).val

private theorem weight_split (p : P n) (i j : Fin n) (hne : i ≠ j) :
    weight p = (n - i.val) * (p i).val + (n - j.val) * (p j).val +
      ∑ a ∈ (Finset.univ.erase i).erase j, (n - a.val) * (p a).val := by
  unfold weight
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i),
    ← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ j⟩),
    add_assoc]

private theorem decreases {p : P n} {i j : Fin n}
    (hij : i.val + 1 = j.val) (h : p j < p i) :
    weight (p * swap i j) < weight p := by
  have ne : i ≠ j := by omega
  rw [weight_split _ i j ne, weight_split p i j ne]
  apply Nat.add_lt_add_of_lt_of_le
  · rw [Perm.mul_apply, Perm.mul_apply, swap_apply_left, swap_apply_right,
      show n - i.val = n - j.val + 1 by omega, Nat.add_mul, Nat.add_mul, one_mul, one_mul]
    omega
  · apply le_of_eq
    apply Finset.sum_congr rfl
    intro a ha
    obtain ⟨hj, hi⟩ := Finset.mem_erase.mp ha
    rw [Perm.mul_apply, swap_apply_of_ne_of_ne (Finset.mem_erase.mp hi).1 hj]

private theorem descent (p : P n) (hp : p ≠ 1) :
    ∃ i j : Fin n, i.val + 1 = j.val ∧ p j < p i := by
  by_contra hn
  have mono : StrictMono p := by
    intro i j hij
    induction j using WellFoundedLT.induction with
    | ind j ih =>
      let a : Fin n := ⟨j.val - 1, by omega⟩
      have ha : a.val + 1 = j.val := by dsimp [a]; omega
      have step : p a < p j := by
        apply lt_of_le_of_ne
        · exact le_of_not_gt (fun h => hn ⟨a, j, ha, h⟩)
        · exact p.injective.ne (by omega)
      rcases (show i ≤ a by omega).eq_or_lt with he | lt
      · rwa [he]
      · exact lt_trans (ih a (by omega) lt) step
  exact hp (Equiv.ext fun i => le_antisymm (mono.le_id i) (mono.id_le i))

/-- A reduced adjacent word can be built using only ascents. -/
theorem induction_ascent {motive : Perm (Fin n) → Prop} (one : motive 1)
    (step : ∀ (p : Perm (Fin n)) (i j : Fin n), i.val + 1 = j.val →
      p i < p j → motive p → motive (p * swap i j)) (p : Perm (Fin n)) : motive p := by
  induction p using (measure weight).wf.induction with
  | h p ih =>
    by_cases hp : p = 1
    · exact hp.symm ▸ one
    obtain ⟨i, j, hij, ht⟩ := descent p hp
    have asc : (p * swap i j) i < (p * swap i j) j := by simpa using ht
    simpa only [mul_swap_mul_self] using step (p * swap i j) i j hij asc
      (ih _ (decreases hij ht))

/-- To prove a property of every permutation it suffices to start at
one and close under right multiplication by adjacent transpositions. -/
theorem induction {motive : Perm (Fin n) → Prop} (one : motive 1)
    (step : ∀ (p : Perm (Fin n)) (i j : Fin n), i.val + 1 = j.val →
      motive p → motive (p * swap i j)) (p : Perm (Fin n)) : motive p := by
  exact induction_ascent one (fun p i j hij _ => step p i j hij) p

variable {M : Type*} [Monoid M] (s : Fin n → Fin n → M)

private def value (p : P n) : M :=
  if h : p = 1 then 1 else
    let i := (descent p h).choose
    let j := (descent p h).choose_spec.choose
    value (p * swap i j) * s i j
termination_by weight p
decreasing_by
  exact decreases (descent p h).choose_spec.choose_spec.1
    (descent p h).choose_spec.choose_spec.2

private def SortedAt (p : P n) : Prop :=
  ∀ i j : Fin n, i.val + 1 = j.val → p j < p i →
    value s p = value s (p * swap i j) * s i j

private theorem perm_far {i j k l : Fin n} (ij : i.val + 1 = j.val)
    (kl : k.val + 1 = l.val) (jk : j < k) :
    swap i j * swap k l = swap k l * swap i j := by
  rw [mul_swap_eq_swap_mul, swap_apply_of_ne_of_ne (by omega) (by omega),
    swap_apply_of_ne_of_ne (by omega) (by omega)]

private theorem perm_braid {i j k : Fin n} (ij : i.val + 1 = j.val)
    (jk : j.val + 1 = k.val) :
    swap i j * swap j k * swap i j = swap j k * swap i j * swap j k := by
  rw [mul_swap_eq_swap_mul (swap i j) j k, swap_apply_right,
    swap_apply_of_ne_of_ne (by omega) (by omega), mul_swap_mul_self,
    mul_swap_eq_swap_mul (swap j k) i j, swap_apply_left,
    swap_apply_of_ne_of_ne (by omega) (by omega), mul_swap_mul_self]

variable
    (far : ∀ i j k l : Fin n, i.val + 1 = j.val → k.val + 1 = l.val →
      j < k → s i j * s k l = s k l * s i j)
    (braid : ∀ i j k : Fin n, i.val + 1 = j.val → j.val + 1 = k.val →
      s i j * s j k * s i j = s j k * s i j * s j k)

include far in
private theorem two_steps (p : P n) (ih : ∀ q, weight q < weight p → SortedAt s q)
    {i j k l : Fin n} (ij : i.val + 1 = j.val) (kl : k.val + 1 = l.val)
    (f : j < k) (h₁ : p j < p i) (h₂ : p l < p k) :
    value s (p * swap i j) * s i j = value s (p * swap k l) * s k l := by
  have left : (p * swap i j) l < (p * swap i j) k := by
    rw [Perm.mul_apply, Perm.mul_apply, swap_apply_of_ne_of_ne (by omega) (by omega),
      swap_apply_of_ne_of_ne (by omega) (by omega)]
    exact h₂
  have right : (p * swap k l) j < (p * swap k l) i := by
    rw [Perm.mul_apply, Perm.mul_apply, swap_apply_of_ne_of_ne (by omega) (by omega),
      swap_apply_of_ne_of_ne (by omega) (by omega)]
    exact h₁
  rw [ih _ (decreases ij h₁) k l kl left, ih _ (decreases kl h₂) i j ij right,
    mul_assoc p, perm_far ij kl f, ← mul_assoc p, mul_assoc, mul_assoc _ (s i j),
    far i j k l ij kl f]

include braid in
private theorem three_steps (p : P n) (ih : ∀ q, weight q < weight p → SortedAt s q)
    {i j k : Fin n} (ij : i.val + 1 = j.val) (jk : j.val + 1 = k.val)
    (h₁ : p j < p i) (h₂ : p k < p j) :
    value s (p * swap i j) * s i j = value s (p * swap j k) * s j k := by
  have ki := lt_trans h₂ h₁
  have l₂ : (p * swap i j) k < (p * swap i j) j := by
    rw [Perm.mul_apply, Perm.mul_apply, swap_apply_right,
      swap_apply_of_ne_of_ne (by omega) (by omega)]
    exact ki
  have r₂ : (p * swap j k) j < (p * swap j k) i := by
    rw [Perm.mul_apply, Perm.mul_apply, swap_apply_left,
      swap_apply_of_ne_of_ne (by omega) (by omega)]
    exact ki
  have l₃ : (p * swap i j * swap j k) j < (p * swap i j * swap j k) i := by
    simp only [Perm.mul_apply, swap_apply_left,
      swap_apply_of_ne_of_ne (by omega : i ≠ j) (by omega : i ≠ k),
      swap_apply_of_ne_of_ne (by omega : k ≠ i) (by omega : k ≠ j)]
    exact h₂
  have r₃ : (p * swap j k * swap i j) k < (p * swap j k * swap i j) j := by
    simp only [Perm.mul_apply, swap_apply_right,
      swap_apply_of_ne_of_ne (by omega : i ≠ j) (by omega : i ≠ k),
      swap_apply_of_ne_of_ne (by omega : k ≠ i) (by omega : k ≠ j)]
    exact h₁
  have dl := decreases ij h₁
  have dr := decreases jk h₂
  rw [ih _ dl j k jk l₂, ih _ dr i j ij r₂,
    ih _ (lt_trans (decreases jk l₂) dl) i j ij l₃,
    ih _ (lt_trans (decreases ij r₂) dr) j k jk r₃]
  have eq : p * swap i j * swap j k * swap i j = p * swap j k * swap i j * swap j k := by
    simpa only [mul_assoc] using congrArg (p * ·) (perm_braid ij jk)
  rw [eq]
  simpa only [mul_assoc] using
    congrArg (value s (p * swap j k * swap i j * swap j k) * ·) (braid _ _ _ ij jk)

include far braid in
private theorem ordered (p : P n) (ih : ∀ q, weight q < weight p → SortedAt s q)
    {i j k l : Fin n} (ij : i.val + 1 = j.val) (kl : k.val + 1 = l.val)
    (h₁ : p j < p i) (h₂ : p l < p k) (ik : i ≤ k) :
    value s (p * swap i j) * s i j = value s (p * swap k l) * s k l := by
  rcases ik.eq_or_lt with he | lt
  · rw [he, show j = l by omega]
  rcases (show j ≤ k by omega).eq_or_lt with he | f
  · subst k
    exact three_steps s braid p ih ij kl h₁ h₂
  · exact two_steps s far p ih ij kl f h₁ h₂

include far braid in
private theorem all_descents (p : P n) : SortedAt s p := by
  induction p using (measure weight).wf.induction with
  | h p ih =>
    intro i j ij h₁
    have hp : p ≠ 1 := by
      intro he
      subst p
      change j < i at h₁
      omega
    let k := (descent p hp).choose
    let l := (descent p hp).choose_spec.choose
    have kl : k.val + 1 = l.val := (descent p hp).choose_spec.choose_spec.1
    have h₂ : p l < p k := (descent p hp).choose_spec.choose_spec.2
    rw [value, dif_neg hp]
    rcases le_total k i with le | le
    · exact ordered s far braid p ih kl ij h₂ h₁ le
    · exact (ordered s far braid p ih ij kl h₁ h₂ le).symm

variable (sq : ∀ i j : Fin n, i.val + 1 = j.val → s i j * s i j = 1)

include sq far braid in
private theorem step_value (p : P n) (i j : Fin n) (ij : i.val + 1 = j.val) :
    value s (p * swap i j) = value s p * s i j := by
  rcases lt_or_gt_of_ne (p.injective.ne (by omega : i ≠ j)) with lt | gt
  · have d : (p * swap i j) j < (p * swap i j) i := by
      rw [Perm.mul_apply, Perm.mul_apply, swap_apply_left, swap_apply_right]
      exact lt
    simpa only [mul_swap_mul_self] using all_descents s far braid _ i j ij d
  · rw [all_descents s far braid p i j ij gt, mul_assoc, sq i j ij, mul_one]

/-- The Coxeter presentation of the symmetric group, for an arbitrary
target monoid. Adjacent involutions are units even when the target
also contains noninvertible elements. -/
theorem lift {n : ℕ} {M : Type*} [Monoid M] (s : Fin n → Fin n → M)
    (sq : ∀ i j : Fin n, i.val + 1 = j.val → s i j * s i j = 1)
    (far : ∀ i j k l : Fin n, i.val + 1 = j.val → k.val + 1 = l.val →
      j < k → s i j * s k l = s k l * s i j)
    (braid : ∀ i j k : Fin n, i.val + 1 = j.val → j.val + 1 = k.val →
      s i j * s j k * s i j = s j k * s i j * s j k) :
    ∃ f : Perm (Fin n) →* M, ∀ i j : Fin n, i.val + 1 = j.val →
      f (swap i j) = s i j := by
  have one : value s 1 = 1 := by rw [value, dif_pos rfl]
  have st := step_value s far braid sq
  have mul (p q : Perm (Fin n)) : value s (p * q) = value s p * value s q := by
    induction q using Fourier.PermLift.induction with
    | one => rw [one, mul_one, mul_one]
    | step q i j ij h => rw [← mul_assoc, st _ i j ij, st q i j ij, h, mul_assoc]
  refine ⟨⟨⟨value s, one⟩, mul⟩, ?_⟩
  intro i j ij
  change value s (swap i j) = _
  simpa only [one, one_mul] using st 1 i j ij

/-- The extension is unique, even if different sorting strategies are used. -/
theorem hom_ext {f g : Perm (Fin n) →* M}
    (h : ∀ i j : Fin n, i.val + 1 = j.val → f (swap i j) = g (swap i j)) :
    f = g := by
  apply MonoidHom.ext
  intro p
  induction p using Fourier.PermLift.induction with
  | one => rw [map_one, map_one]
  | step p i j ij ih => rw [map_mul, map_mul, ih, h i j ij]

open scoped Matrix in
/-- When adjacent generators are symmetric, the transpose on every group
element realizes the inverse permutation. -/
theorem inv_eq_transpose {ι : Type*} [Fintype ι] [DecidableEq ι]
    (f : Perm (Fin n) →* Matrix ι ι ℝ)
    (h : ∀ i j : Fin n, i.val + 1 = j.val → (f (swap i j))ᵀ = f (swap i j))
    (p : Perm (Fin n)) : f p⁻¹ = (f p)ᵀ := by
  induction p using Fourier.PermLift.induction with
  | one => rw [inv_one, map_one, Matrix.transpose_one]
  | step p i j ij ih =>
    rw [mul_inv_rev, swap_inv, map_mul, map_mul, Matrix.transpose_mul, ih, h i j ij]

end Fourier.PermLift
