import Fourier.PlacementAction
import Fourier.PanelPhase
import Fourier.StripCharacter

/-!
# The star-free stream is the stable exchange of two adjacent bands

The initial prefix is fixed pointwise. Each of the two following
bands moves without any change of its internal order. We also compute
the sign in the full ambient permutation group.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Young Young.StripSeed Young.SignedInduction Equiv InputStrip

def exchange (m h k : ℕ) : GroupN (m+k+h) :=
  Placement.run (Nat.le_add_right m k) (show m+h = m+h from rfl) 1 .plain

variable (m h k : ℕ)

theorem exchange_prefix (i : Fin (m+k+h)) (lo : i.val < m) : exchange m h k i = i := by
  let a : Fin (m+k) := ⟨i.val,by omega⟩
  have hi : i = a.castAdd h := rfl
  let d := Placement.flow (Nat.le_add_right m k) (show m+h = m+h from rfl) .plain
  have ha : a.val < d.r 0 := by simp only [d,Placement.flow,Placement.count_zero,Nat.add_zero]; exact lo
  exact d.perm_prefix 1 a ha h le_rfl

theorem exchange_left (i : Fin (m+k+h)) (lo : m ≤ i.val) (hi : i.val < m+h) :
    (exchange m h k i).val = i.val + k := by
  let a : Fin h := ⟨i.val-m,by omega⟩
  have he := Placement.old_image (Nat.le_add_right m k) (show m+h = m+h from rfl) 1
    .plain a i (Nat.add_sub_of_le lo).symm
  rw [exchange,he,Fin.val_natAdd]
  simp only [Placement.slot,a]
  omega

theorem exchange_right (i : Fin (m+k+h)) (lo : m+h ≤ i.val) :
    (exchange m h k i).val = i.val - h := by
  let a : Fin (m+k) := ⟨i.val-h,by omega⟩
  let d := Placement.flow (Nat.le_add_right m k) (show m+h = m+h from rfl) .plain
  have hs : d.r 0 = m := by simp only [d,Placement.flow,Placement.count_zero,Nat.add_zero]
  have ha : d.r 0 ≤ a.val := by rw [hs]; dsimp only [a]; omega
  have hi : i.val = a.val + d.r h - d.r 0 := by
    rw [d.finish,hs]
    dsimp only [a]
    omega
  exact congrArg Fin.val (d.perm_suffix 1 a ha h le_rfl i hi)

def region := band m (m+k+h) (h+k) (by omega)

theorem exchange_embed : exchange m h k = (region m h k).embed (Cut.exchange h k) := by
  let A := region m h k
  apply Equiv.ext
  intro i
  by_cases hi : i.val < m
  · rw [exchange_prefix m h k i hi]
    have hn : i ∉ Set.range A.slot := by
      rintro ⟨j,rfl⟩
      exact (not_lt.mpr (Nat.le_add_right m j.val)) hi
    exact (Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective A.slot A.inj) hn).symm
  let j : Fin (h+k) := ⟨i.val-m,by omega⟩
  have e : i = A.slot j := Fin.ext (Nat.add_sub_of_le (not_lt.mp hi)).symm
  have act (j : Fin (h+k)) : A.embed (Cut.exchange h k) (A.slot j) =
      A.slot (Cut.exchange h k j) :=
    Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) j
  rw [e,act]
  generalize j = t
  cases t using Fin.addCases with
  | left a =>
    apply Fin.ext
    rw [exchange_left _ _ _ _ (Nat.le_add_right _ _) (by
      change m+a.val < m+h
      omega)]
    simp only [A,region,band,Cut.exchange,Equiv.trans_apply,finAddFlip_apply_castAdd,
      finCongr_apply,Fin.val_cast,Fin.val_natAdd,Fin.val_castAdd]
    omega
  | right a =>
    apply Fin.ext
    rw [exchange_right _ _ _ _ (by
      change m+h ≤ m+(h+a.val)
      omega)]
    simp only [A,region,band,Cut.exchange,Equiv.trans_apply,finAddFlip_apply_natAdd,
      finCongr_apply,Fin.val_cast,Fin.val_natAdd,Fin.val_castAdd]
    omega

theorem exchange_sign : Perm.sign (exchange m h k) = (-1 : ℤˣ) ^ (h*k) := by
  rw [exchange_embed,← Cut.exchange_sign]
  exact Perm.sign_extendDomain _ (Equiv.ofInjective (region m h k).slot (region m h k).inj)

end Fourier.DiagramWindow.Ribbon
