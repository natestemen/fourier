import Fourier.BenesSwitch
import Fourier.PanelRanks

/-!
# Placing Young permutations inside physical intervals

An interval permutation fixes the entire exterior. Placing a nested
call at its relative offset agrees exactly with placing it directly
at the sum of the two offsets.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.StripSeed Young.Cut Equiv
variable {m n h a d x y : ℕ}

def put (a : ℕ) (fit : a+m ≤ n) := (band a n m fit).embed

theorem put_inside (fit : a+m ≤ n) (p : GroupN m)
    (i : Fin n) (j : Fin m) (e : i.val = a+j.val) :
    (put a fit p i).val = a+(p j).val := by
  let I := band a n m fit
  have eq : i = I.slot j := Fin.ext e
  have he : put a fit p (I.slot j) = I.slot (p j) :=
    Perm.extendDomain_apply_image _ (Equiv.ofInjective I.slot I.inj) j
  rw [eq,he]
  rfl

theorem put_outside (fit : a+m ≤ n) (p : GroupN m)
    (i : Fin n) (out : i.val < a ∨ a+m ≤ i.val) :
    put a fit p i = i := by
  let I := band a n m fit
  have no : i ∉ Set.range I.slot := by
    rintro ⟨j,e⟩
    have : a+j.val = i.val := congrArg Fin.val e
    omega
  exact Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective I.slot I.inj) no

theorem put_bounds (fit : a+m ≤ n) (p : GroupN m)
    (i : Fin n) (lo : a ≤ i.val) (hi : i.val < a + m) :
    a ≤ (put a fit p i).val ∧ (put a fit p i).val < a + m := by
  let j : Fin m := ⟨i.val-a,by omega⟩
  rw [put_inside fit p i j (Nat.add_sub_of_le lo).symm]
  omega

theorem put_full (p : GroupN n) : put 0 (by omega : 0+n ≤ n) p = p := by
  apply Equiv.ext
  intro i
  exact Fin.ext ((put_inside _ p i i (by omega)).trans (Nat.zero_add _))

theorem put_put (fit : a+m ≤ n) (sub : d+h ≤ m) (p : GroupN h) :
    put a fit (put d sub p) = put (a+d) (by omega : a+d+h ≤ n) p := by
  apply Equiv.ext
  intro i
  by_cases out : i.val < a ∨ a+m ≤ i.val
  · rw [put_outside fit _ _ out,put_outside _ _ _ (by omega)]
  let j : Fin m := ⟨i.val-a,by omega⟩
  have eq : i.val = a+j.val := by simp only [j];omega
  apply Fin.ext
  rw [put_inside fit _ i j eq]
  by_cases inactive : j.val < d ∨ d+h ≤ j.val
  · rw [put_outside sub _ _ inactive,put_outside _ _ _ (by omega),eq]
  let l : Fin h := ⟨j.val-d,by omega⟩
  have el : j.val = d+l.val := by simp only [l];omega
  rw [put_inside sub p j l el,put_inside _ p i l (by omega),Nat.add_assoc]

theorem put_swap (fit : a+m ≤ n) (i j : Fin m) :
    put a fit (swap i j) = swap (⟨a+i.val,by omega⟩ : Fin n) ⟨a+j.val,by omega⟩ :=
  (band a n m fit).embed_swap i j

theorem exchange_at (i : Fin (x+y)) :
    (exchange x y i).val = if i.val < x then y+i.val else i.val-x := by
  cases i using Fin.addCases with
  | left i => simp [exchange,Nat.add_comm]
  | right i => simp [exchange]

theorem panel_at (fit : a+(x+y) ≤ n) (i : Fin n) :
    (put a fit (exchange x y) i).val =
      if i.val < a then i.val else if i.val < a+x then i.val+y
      else if i.val < a+(x+y) then i.val-x else i.val := by
  by_cases out : i.val < a ∨ a+(x+y) ≤ i.val
  · rw [put_outside _ _ _ out]
    split_ifs <;> omega
  let j : Fin (x+y) := ⟨i.val-a,by omega⟩
  have eq : i.val = a+j.val := by simp only [j];omega
  rw [put_inside fit _ i j eq,exchange_at]
  split_ifs <;> omega

end Fourier.Benes
