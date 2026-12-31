import Fourier.StaircaseProfilePulse
import Fourier.OpenRadixClean
import Fourier.PermutationPreparation
import Fourier.SignalReflection

/-!
# Phase of the actual factorial-rank register

The rank at position j counts smaller previous images. The phase
therefore reads the low bit of each digit and the second bit of the
length. Every skipped digit is zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Parity
open Equiv Finset

variable {n : ℕ}

private theorem pair_product (g : Perm (Fin n)) :
    g.sign = ∏ j, ∏ i ∈ Iio j, if g i < g j then (1 : ℤˣ) else -1 := by
  rw [Perm.sign_eq_prod_prod_Ioi]
  have left (i : Fin n) : Ioi i = univ.filter (fun j => i < j) := by ext; simp
  have right (j : Fin n) : Iio j = univ.filter (fun i => i < j) := by ext;simp
  simp only [left,right,prod_filter]
  exact prod_comm

private theorem digits (g : Perm (Fin n)) (j : Fin n) :
    (∏ i ∈ Iio j, if g i < g j then (1 : ℤˣ) else -1) =
      (-1 : ℤˣ)^j.val * (-1 : ℤˣ)^(Factorial.smaller g j j).card := by
  have a : (-1 : ℤˣ)^j.val = ∏ _ ∈ Iio j, (-1 : ℤˣ) := by rw [prod_const,Fin.card_Iio];rfl
  have b : (-1 : ℤˣ)^(Factorial.smaller g j j).card =
      ∏ _ ∈ Factorial.smaller g j j, (-1 : ℤˣ) := by rw [prod_const];rfl
  rw [a,b,Factorial.smaller,prod_filter,← prod_mul_distrib]
  refine prod_congr rfl fun i _ => ?_
  split <;> simp

private theorem triangle (n : ℕ) :
    (∏ i : Fin n, (-1 : ℤˣ)^i.val) = (-1 : ℤˣ)^(n/2) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Fin.prod_univ_castSucc]
    simp only [Fin.val_castSucc,Fin.val_last,ih]
    erw [← pow_add (-1 : ℤˣ)]
    rw [show n/2+n = (n+1)/2+2*(n/2) by omega,pow_add,pow_mul]
    simp
    rfl

private theorem negative (k : ℕ) : ((((-1 : ℤˣ)^k : ℤˣ) : ℤ) : ℂ) = (-1:ℂ)^k := by
  have h := map_pow (Units.coeHom ℤ) (-1:ℤˣ) k
  change (((-1 : ℤˣ)^k : ℤˣ) : ℤ) = (-1 : ℤ)^k at h
  rw [h,Int.cast_pow,Int.cast_neg,Int.cast_one]

theorem sign (g : Perm (Fin n)) :
    ((g.sign:ℤ):ℂ) = (-1:ℂ)^(n/2) * ∏ i, (-1:ℂ)^(Factorial.smaller g i i).card := by
  rw [pair_product]
  simp_rw [digits]
  rw [prod_mul_distrib,triangle]
  have e := map_prod (Units.coeHom ℤ) (fun i => (-1 : ℤˣ)^(Factorial.smaller g i i).card) univ
  simp only [Units.coeHom_apply] at e
  rw [Units.val_mul,e,Int.cast_mul,Int.cast_prod]
  simp only [negative]

theorem padded {s : ℕ} (g : Perm (Fin n)) (le : n ≤ s) :
    ((g.sign:ℤ):ℂ) = (-1:ℂ)^(n/2) *
      ∏ i : Fin s, (-1:ℂ)^((Factorial.pad (Factorial.digits g) i).val) := by
  rw [sign]
  apply congrArg (_ * ·)
  refine Fintype.prod_of_injective (Fin.castLE le) (Fin.castLE_injective _) _ _ ?_ ?_
  · intro i h
    have ne : ¬ i.val < n := fun lt => h ⟨⟨i.val,lt⟩,rfl⟩
    simp [Factorial.pad,ne]
  · intro i
    rw [Factorial.pad,dif_pos (show (i.castLE le).val < n from i.isLt)]
    rfl

end Fourier.Staircase.Profile.Parity
