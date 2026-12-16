import Fourier.SignedCut

/-!
# Pending signs under a stable exchange

Exchanging two ordered lists of occurrences of the same negative color
reverses exactly the cross pairs. Compute its actual permutation sign,
then combine independent colors and apply the character transport law.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Equiv

variable {n k : ℕ}

theorem two_hits {z : Label (n+k) → ℂ} (a : Mask n k)
    (i j : Fin (n+k)) (hi : n ≤ i.val) (hj : n ≤ j.val)
    (neg : right (swap i j) z = (-1 : ℂ) • z)
    (pos : left (swap (base a i) (base a j)) z = z) :
    reverse n k z a = 0 := by
  refine opposite_zero ?_ neg a ?_ pos
  · intro m
    exact swap_apply_of_ne_of_ne
      (fun e => (Nat.not_le.mpr m.isLt) ((congrArg Fin.val e).symm ▸ hi))
      (fun e => (Nat.not_le.mpr m.isLt) ((congrArg Fin.val e).symm ▸ hj))
  · apply Equiv.ext
    intro t
    simp only [Perm.mul_apply, swap_apply_def, (base a).injective.eq_iff]
    split_ifs <;> rfl

def exchange (a b : ℕ) : GroupN (a+b) :=
  finAddFlip.trans (finCongr (Nat.add_comm b a))

private def crossing (p : GroupN n) (i j : Fin n) : ℤˣ :=
  if i < j then (if p i < p j then 1 else -1) else 1

private theorem sign_pairs (p : GroupN n) : Perm.sign p = ∏ i, ∏ j, crossing p i j := by
  rw [Perm.sign_eq_prod_prod_Ioi]
  apply Finset.prod_congr rfl
  intro i _
  have hh : Finset.Ioi i = Finset.univ.filter (fun j => i < j) := by ext; simp
  rw [hh, Finset.prod_filter]
  rfl

theorem exchange_sign (a b : ℕ) : Perm.sign (exchange a b) = (-1 : ℤˣ) ^ (a*b) := by
  have ll (i j : Fin a) : crossing (exchange a b) (i.castAdd b) (j.castAdd b) = 1 := by
    simp only [crossing, exchange, coe_trans, Function.comp_apply, finAddFlip_apply_castAdd,
      Fin.lt_def, Fin.val_castAdd, Fin.val_natAdd, finCongr_apply, Fin.val_cast]
    split_ifs <;> first | rfl | omega
  have lr (i : Fin a) (j : Fin b) : crossing (exchange a b) (i.castAdd b) (j.natAdd a) = -1 := by
    simp only [crossing, exchange, coe_trans, Function.comp_apply, finAddFlip_apply_castAdd,
      finAddFlip_apply_natAdd, Fin.lt_def, Fin.val_castAdd, Fin.val_natAdd, finCongr_apply,
      Fin.val_cast]
    split_ifs <;> first | rfl | omega
  have rl (i : Fin b) (j : Fin a) : crossing (exchange a b) (i.natAdd a) (j.castAdd b) = 1 := by
    apply if_neg
    simp only [Fin.lt_def, Fin.val_castAdd, Fin.val_natAdd]
    omega
  have rr (i j : Fin b) : crossing (exchange a b) (i.natAdd a) (j.natAdd a) = 1 := by
    simp only [crossing, exchange, coe_trans, Function.comp_apply, finAddFlip_apply_natAdd,
      Fin.lt_def, Fin.val_castAdd, Fin.val_natAdd, finCongr_apply, Fin.val_cast]
    split_ifs <;> first | rfl | omega
  rw [sign_pairs, Fin.prod_univ_add]
  simp_rw [Fin.prod_univ_add (a := a) (b := b), ll, lr, rl, rr]
  simp [← pow_mul, Nat.mul_comm]
  rfl

variable {I : Type} [Fintype I]

/-- Index I contains just the negative colors. -/
theorem pending_phase (x y : I → ℕ) :
    (∏ i, ((Perm.sign (exchange (x i) (y i)) : ℤ) : ℂ)) =
      (-1 : ℂ) ^ (∑ i, x i * y i) := by
  rw [← Finset.prod_pow_eq_pow_sum]
  apply Finset.prod_congr rfl
  intro i _
  rw [exchange_sign]
  change ((↑((-1 : ℤ) ^ (x i * y i))) : ℂ) = _
  rw [Int.cast_pow, Int.cast_neg, Int.cast_one]

theorem panel_transport (x y : I → ℕ) {b : GroupN (n+k)} (hb : Tail n k b)
    {z : Label (n+k) → ℂ}
    (signed : right b z = (∏ i, ((Perm.sign (exchange (x i) (y i)) : ℤ) : ℂ)) • z)
    (g : GroupN (n+k)) (a : Mask n k) :
    reverse n k (left g z) (rename b (move g a)) =
      ((-1 : ℂ) ^ (∑ i, x i * y i)) • left (rank g a) (reverse n k z a) := by
  rw [← pending_phase]
  exact transported hb signed g a

end Fourier.Young.Cut
