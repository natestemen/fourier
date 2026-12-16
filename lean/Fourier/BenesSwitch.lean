import Fourier.BenesPadding

/-!
# The two switch banks

Each full pair contributes one controlled adjacent transposition.
The singleton, if present, stays fixed. The product in increasing
pair order sends the upper color to the even wire and the lower
color to the odd wire of its own pair.
-/

noncomputable section
namespace Fourier.Benes
open Young Equiv

variable {n : ℕ}

def even (j : Fin (n/2)) : Fin n := ⟨2*j.val,by omega⟩
def odd (j : Fin (n/2)) : Fin n := ⟨2*j.val+1,by omega⟩

structure Switch (n : ℕ) where
  a : Fin n
  b : Fin n
  adj : a.val+1 = b.val
  enabled : Bool

def Switch.perm (s : Switch n) : GroupN n := if s.enabled then swap s.a s.b else 1

namespace Good
variable {c : Fin n → Bool} (v : Good c)

def send (v : Good c) (i : Fin n) : Fin n :=
  ⟨2*(i.val/2) + (c i).toNat,by
    cases e : c i
    · simp;omega
    · have fit : i.val/2 < n/2 := by
        by_contra! bad
        have := v.single i bad
        simp [e] at this
      simp;omega⟩

theorem pair (i : Fin n) : (v.send i).val/2 = i.val/2 := by
  simp only [send]
  cases c i <;> simp
  omega

theorem color (i : Fin n) : (v.send i).val%2 = (c i).toNat := by
  simp only [send]
  cases c i <;> simp

theorem fixed (i : Fin n) (last : n/2 ≤ i.val/2) : v.send i = i := by
  apply Fin.ext
  simp [send,v.single i last]
  omega

theorem inj : Function.Injective v.send := by
  intro i j e
  by_contra ne
  have eq : i.val/2 = j.val/2 := by rw [← v.pair i,← v.pair j,e]
  have diff := v.paired i j eq ne
  have h : (c i).toNat = (c j).toNat := by rw [← v.color i,← v.color j,e]
  cases a : c i <;> cases b : c j <;> simp_all

def bank (v : Good c) : GroupN n :=
  Equiv.ofBijective v.send (Finite.injective_iff_bijective.mp v.inj)

theorem bank_at (i : Fin n) : v.bank i = v.send i := rfl

def setting (c : Fin n → Bool) (j : Fin (n/2)) : Switch n :=
  ⟨even j,odd j,rfl,c (even j)⟩

theorem apply_setting (j : Fin (n/2)) (i : Fin n) :
    (setting c j).perm i = if i.val/2 = j.val then v.bank i else i := by
  have ne : even j ≠ odd j := by simp [even,odd]
  have flip := v.paired (even j) (odd j) (by simp [even,odd];omega) ne
  rw [bank_at,Switch.perm,setting]
  by_cases e : i.val/2 = j.val
  · rw [if_pos e]
    have alt : i = even j ∨ i = odd j := by
      simp only [Fin.ext_iff,even,odd]
      omega
    apply Fin.ext
    change _ = 2*(i.val/2) + (c i).toNat
    rw [e]
    rcases alt with rfl|rfl
    · cases a : c (even j) <;> simp [even,odd]
    · cases a : c (even j) <;> cases b : c (odd j) <;> simp [a,b] at flip
      all_goals simp [even,odd]
  · have ni : i ≠ even j := by intro h;rw [h] at e;simp [even] at e
    have nj : i ≠ odd j := by intro h;rw [h] at e;simp [odd] at e;omega
    rw [if_neg e]
    split
    · exact swap_apply_of_ne_of_ne ni nj
    · rfl

def stage (c : Fin n → Bool) (j : ℕ) : GroupN n :=
  if h : j < n/2 then (setting c ⟨j,h⟩).perm else 1

def layers (c : Fin n → Bool) : ℕ → GroupN n
  | 0 => 1
  | j+1 => stage c j * layers c j

theorem layer_at (j : ℕ) (hj : j ≤ n/2) (i : Fin n) :
    layers c j i = if i.val/2 < j then v.bank i else i := by
  induction j with
  | zero => simp [layers]
  | succ j ih =>
    rw [layers,Perm.mul_apply,stage,dif_pos (show j < n/2 from hj),ih (by omega),v.apply_setting]
    have eq : (v.bank i).val/2 = i.val/2 := v.pair i
    split_ifs <;> simp_all <;> omega

theorem realized : layers c (n/2) = v.bank := by
  apply Equiv.ext
  intro i
  rw [v.layer_at _ le_rfl]
  split
  · rfl
  · rename_i late
    exact (v.fixed i (not_lt.mp late)).symm

end Good
end Fourier.Benes
