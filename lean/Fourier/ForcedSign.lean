import Fourier.ForcedMinor

/-!
# Shuffle phases from the ranks of selected free letters

Within each alphabet the order is unchanged. Inversions therefore
count forced letters strictly above each selected free letter.
-/

noncomputable section
open scoped Classical
namespace Fourier.Exterior.Split
open Equiv Finset

variable {A B F : Type} [Fintype F] [LinearOrder F] {h : ℕ} (le : Fintype.card F ≤ h)

theorem positions_left (i j : F) :
    positions le (.inl i) < positions le (.inl j) ↔ i < j :=
  (Fintype.orderIsoFinOfCardEq F rfl).symm.lt_iff_lt

theorem positions_right (i j : Fin (h-Fintype.card F)) :
    positions le (.inr i) < positions le (.inr j) ↔ i < j := by
  change Fintype.card F + i.val < Fintype.card F + j.val ↔ i.val < j.val
  exact Nat.add_lt_add_iff_left

theorem positions_across (i : F) (j : Fin (h-Fintype.card F)) :
    positions le (.inl i) < positions le (.inr j) :=
  Fin.lt_def.mpr (lt_of_lt_of_le ((Fintype.orderIsoFinOfCardEq F rfl).symm i).isLt (Nat.le_add_right _ j.val))

private def inversion (σ : Perm (Fin h)) (i j : Fin h) : ℤˣ :=
  if i < j then (if σ i < σ j then 1 else -1) else 1

private theorem pairs (σ : Perm (Fin h)) :
    Perm.sign σ = ∏ i, ∏ j, inversion σ i j := by
  rw [Perm.sign_eq_prod_prod_Ioi]
  apply prod_congr rfl
  intro i _
  have hh : Ioi i = univ.filter (fun j => i < j) := by ext; simp
  rw [hh, prod_filter]
  rfl

variable [LinearOrder A] [LinearOrder B] (e : (F ⊕ A) ≃ B) (P : Full e h)
    (fixed : StrictMono (fun i => e (.inl i))) (free : StrictMono (fun j => e (.inr j)))

private def cross (i j : F ⊕ Fin (h-Fintype.card F)) :=
  inversion (shuffle e P) (positions (fits e P) i) (positions (fits e P) j)

private theorem cross_iff (i j : F ⊕ Fin (h-Fintype.card F)) :
    cross e P i j = if positions (fits e P) i < positions (fits e P) j then
      (if splitWord e P i < splitWord e P j then 1 else -1) else 1 := by
  have mono : StrictMono (word P.val) := (P.val.val.orderEmbOfFin P.val.property).strictMono
  unfold cross inversion
  rw [← shuffle_at e P i, ← shuffle_at e P j]
  simp only [mono.lt_iff_lt]

include fixed in
private theorem left_left (i j : F) : cross e P (.inl i) (.inl j) = 1 := by
  simp only [cross_iff,positions_left]
  split
  · next hij => exact if_pos (fixed hij)
  · rfl

include free in
private theorem right_right (i j : Fin (h-Fintype.card F)) :
    cross e P (.inr i) (.inr j) = 1 := by
  simp only [cross_iff,positions_right]
  split
  · next hij =>
      exact if_pos (free (((strip e P).val.orderEmbOfFin (strip e P).property).strictMono hij))
  · rfl

private theorem right_left (i : Fin (h-Fintype.card F)) (j : F) :
    cross e P (.inr i) (.inl j) = 1 := by
  rw [cross_iff,if_neg (not_lt.mpr (positions_across _ _ _).le)]

def above (e : (F ⊕ A) ≃ B) (x : B) : ℕ := #{i : F | x < e (.inl i)}

private theorem left_right (i : F) (j : Fin (h-Fintype.card F)) :
    cross e P (.inl i) (.inr j) =
      if e (.inr (word (strip e P) j)) < e (.inl i) then -1 else 1 := by
  rw [cross_iff,if_pos (positions_across _ _ _)]
  have ne : e (.inl i) ≠ e (.inr (word (strip e P) j)) := e.injective.ne (by simp)
  change (if e (.inl i) < e (.inr (word (strip e P) j)) then 1 else -1) = _
  rcases ne.lt_or_gt with lt | gt
  · rw [if_pos lt,if_neg (not_lt.mpr lt.le)]
  · rw [if_neg (not_lt.mpr gt.le),if_pos gt]

include fixed free in
theorem sign_count :
    Perm.sign (shuffle e P) =
      (-1 : ℤˣ) ^ ∑ j, above e (e (.inr (word (strip e P) j))) := by
  let L := positions (fits e P)
  have re : Perm.sign (shuffle e P) = ∏ i, ∏ j, cross e P i j := by
    rw [pairs,← Equiv.prod_comp L]
    apply prod_congr rfl
    intro i _
    exact (Equiv.prod_comp L (inversion (shuffle e P) (L i))).symm
  rw [re, Fintype.prod_sum_type]
  simp only [Fintype.prod_sum_type, left_left e P fixed, right_right e P free, right_left,
    left_right, prod_const_one,one_mul,mul_one]
  rw [prod_comm]
  refine Eq.trans ?_ (Finset.prod_pow_eq_pow_sum _ (fun j =>
    above e (e (.inr (word (strip e P) j)))) (-1 : ℤˣ))
  apply prod_congr rfl
  intro j _
  rw [above,← prod_filter,prod_const]

include fixed free in
theorem phase_count :
    phase (shuffle e P) = (-1 : ℂ) ^ ∑ j, above e (e (.inr (word (strip e P) j))) := by
  rw [phase,sign_count e P fixed free]
  change (↑((-1 : ℤ) ^ ∑ j, above e (e (.inr (word (strip e P) j)))) : ℂ) = _
  rw [Int.cast_pow, Int.cast_neg,Int.cast_one]

end Fourier.Exterior.Split
