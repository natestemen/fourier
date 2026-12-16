import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Pi
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.GroupTheory.Perm.Finite

/-!
# Factorial digits in the input order

The digit for position i counts the earlier images strictly below its
image. All registers are zero based. Padding uses radix one, so a fixed
bank of slots also represents a permutation of a coherently varying size.
-/

namespace Fourier.Factorial
open Equiv Finset

abbrev Digits (a : ℕ) := (i : Fin a) → Fin (i.val+1)

variable {a s : ℕ}

def smaller (g : Perm (Fin a)) (cut i : Fin a) : Finset (Fin a) :=
  (Iio cut).filter (fun j => g j < g i)

def digits (g : Perm (Fin a)) : Digits a := fun i =>
  ⟨(smaller g i i).card, Nat.lt_succ_of_le ((card_filter_le _ _).trans_eq (Fin.card_Iio i))⟩

theorem rank_lt (g : Perm (Fin a)) (cut i j : Fin a) (hi : i < cut) :
    (smaller g cut i).card < (smaller g cut j).card ↔ g i < g j := by
  constructor
  · intro e
    by_contra! h
    exact e.not_ge (card_le_card (fun r hr => by
      rw [smaller,mem_filter] at hr ⊢
      exact ⟨hr.1,hr.2.trans_le h⟩))
  · intro h
    apply card_lt_card
    constructor
    · intro r hr
      rw [smaller,mem_filter] at hr ⊢
      exact ⟨hr.1,hr.2.trans h⟩
    · intro bad
      have := bad (show i ∈ smaller g cut j by simp [smaller,hi,h])
      simp [smaller] at this

private theorem insert_order {g h : Perm (Fin a)} (e : digits g = digits h)
    (k : ℕ) (old : ∀ i j : Fin a, i.val < k → j.val < k → (g i < g j ↔ h i < h j))
    (i j : Fin a) (hi : i.val < k) (hj : j.val = k) : g i < g j ↔ h i < h j := by
  have lt : i < j := by omega
  have ec : smaller g j i = smaller h j i :=
    filter_congr fun r hr => old r i (by have := mem_Iio.mp hr; omega) hi
  have ej : (smaller g j j).card = (smaller h j j).card := congrArg Fin.val (congrFun e j)
  rw [← rank_lt g j i j lt,← rank_lt h j i j lt,ec,ej]

theorem order_eq {g h : Perm (Fin a)} (e : digits g = digits h)
    (k : ℕ) (i j : Fin a) (hi : i.val < k) (hj : j.val < k) :
    g i < g j ↔ h i < h j := by
  induction k generalizing i j with
  | zero => omega
  | succ k ih =>
    rcases lt_trichotomy i j with l|l|l
    · by_cases t : j.val < k
      · exact ih i j (by omega) t
      · exact insert_order e k ih i j (by omega) (by omega)
    · simp [l]
    · have t : g j < g i ↔ h j < h i := by
        by_cases u : i.val < k
        · exact ih j i (by omega) u
        · exact insert_order e k ih j i (by omega) (by omega)
      have hg : g i ≠ g j := g.injective.ne l.ne'
      have hh : h i ≠ h j := h.injective.ne l.ne'
      exact ⟨fun u => lt_of_le_of_ne (not_lt.mp (mt t.mpr u.not_gt)) hh,
        fun u => lt_of_le_of_ne (not_lt.mp (mt t.mp u.not_gt)) hg⟩

theorem image_rank (g : Perm (Fin a)) (i : Fin a) :
    (univ.filter fun j => g j < g i).card = (g i).val := by
  rw [← Fin.card_Iio]
  refine card_bij (fun j _ => g j) (by simp) (fun _ _ _ _ e => g.injective e) ?_
  intro x hx
  exact ⟨g.symm x,by simpa using (mem_Iio.mp hx),g.apply_symm_apply x⟩

theorem digits_injective : Function.Injective (digits (a := a)) := by
  intro g h e
  ext i
  rw [← image_rank,← image_rank]
  exact congrArg Finset.card (filter_congr (fun j _ => order_eq e a j i j.isLt i.isLt))

theorem radix_product (a : ℕ) : (∏ i : Fin a, (i.val+1)) = a.factorial := by
  induction a with
  | zero => simp
  | succ a ih => rw [Fin.prod_univ_castSucc,Nat.factorial_succ,mul_comm]; simp [ih]

theorem digits_bijective : Function.Bijective (digits (a := a)) := by
  refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨digits_injective,?_⟩
  simp [Fintype.card_perm,Digits,Fintype.card_pi,radix_product]

noncomputable def equiv (a : ℕ) : Perm (Fin a) ≃ Digits a :=
  Equiv.ofBijective digits digits_bijective

def radix (a : ℕ) (i : Fin s) := if i.val < a then i.val+1 else 1

theorem radix_pos (a : ℕ) (i : Fin s) : 0 < radix a i := by unfold radix; split <;> omega
theorem radix_le (a : ℕ) (i : Fin s) : radix a i ≤ s := by unfold radix; split <;> omega

abbrev Bank (a s : ℕ) := (i : Fin s) → Fin (radix a i)

def pad (d : Digits a) : Bank a s := fun i =>
  if hi : i.val < a then ⟨(d ⟨i.val,hi⟩).val,by rw [radix,if_pos hi]; exact (d _).isLt⟩
  else ⟨0,radix_pos _ _⟩

def trim (h : a ≤ s) (d : Bank a s) : Digits a := fun i =>
  ⟨(d (i.castLE h)).val,by simpa [radix,i.isLt] using (d (i.castLE h)).isLt⟩

def padded (h : a ≤ s) : Digits a ≃ Bank a s where
  toFun := pad
  invFun := trim h
  left_inv d := by
    funext i
    apply Fin.ext
    simp [trim,pad,i.isLt]
  right_inv d := by
    funext i
    apply Fin.ext
    by_cases h' : i.val < a
    · simp [pad,h',trim]
    · have : (d i).val < 1 := (d i).isLt.trans_eq (if_neg h')
      simp [pad,h']
      omega

noncomputable def bankEquiv (h : a ≤ s) : Perm (Fin a) ≃ Bank a s :=
  (equiv a).trans (padded h)

theorem bank_product (h : a ≤ s) : (∏ i : Fin s, radix a i) = a.factorial := by
  simpa [Bank,Fintype.card_pi,Fintype.card_perm] using (Fintype.card_congr (bankEquiv h)).symm

/-- Several independent coherently sized groups may use the same public capacity. -/
noncomputable def groupEquiv {ι : Type*} (a : ι → ℕ) (cap : ∀ i, a i ≤ s) :
    ((i : ι) → Perm (Fin (a i))) ≃ ((i : ι) → Bank (a i) s) :=
  Equiv.piCongrRight fun i => bankEquiv (cap i)

end Fourier.Factorial
