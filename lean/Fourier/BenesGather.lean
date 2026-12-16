import Fourier.BenesSplit

/-!
# Stable even/odd gather from two subgathers and one panel

The split point is even. The two subgathers therefore use the same
parity convention, and exchanging the middle two intervals completes
the stable order. The only nontrivial small leaf is width three.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut Equiv

variable {n a : ℕ}

def destination (i : Fin n) : Fin n :=
  ⟨if i.val%2 = 0 then i.val/2 else (n+1)/2+i.val/2,by split <;> omega⟩

theorem destination_inj : Function.Injective (@destination n) := by
  intro i j e
  have h := congrArg Fin.val e
  simp only [destination] at h
  apply Fin.ext
  split_ifs at h <;> omega

def gather (n : ℕ) : GroupN n :=
  Equiv.ofBijective destination (Finite.injective_iff_bijective.mp destination_inj)

theorem gather_at (i : Fin n) :
    (gather n i).val = if i.val%2 = 0 then i.val/2 else (n+1)/2 + i.val/2 := rfl

def leaf (n : ℕ) : GroupN n :=
  if h : n = 3 then swap ⟨1,by omega⟩ ⟨2,by omega⟩ else 1

theorem leaf_spec (small : n < 4) : leaf n = gather n := by
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [gather_at,leaf]
  split
  · rw [swap_apply_def]
    simp only [Fin.ext_iff,apply_ite Fin.val]
    split_ifs <;> omega
  · rw [Perm.one_apply]
    split <;> omega

theorem split_gather (fit : a ≤ n) (even : a%2 = 0) :
    put (a/2) (by omega : a/2+(a/2+(n-a+1)/2) ≤ n) (exchange (a/2) ((n-a+1)/2)) *
      put a (by omega : a+(n-a) ≤ n) (gather (n-a)) *
      put 0 (by omega : 0+a ≤ n) (gather a) = gather n := by
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Perm.mul_apply,Perm.mul_apply,panel_at,gather_at]
  by_cases low : i.val < a
  · let j : Fin a := ⟨i.val,low⟩
    have e := put_inside (by omega : 0+a ≤ n) (gather a) i j (by simp [j])
    have hi := (gather a j).isLt
    rw [put_outside _ _ _ (Or.inl (by omega)),e,gather_at]
    simp only [j]
    split_ifs <;> omega
  · let j : Fin (n-a) := ⟨i.val-a,by omega⟩
    rw [put_outside (by omega : 0+a ≤ n) (gather a) i (Or.inr (by omega)),
      put_inside (by omega : a+(n-a) ≤ n) (gather (n-a)) i j (by simp only [j];omega),gather_at]
    simp only [j]
    split_ifs <;> omega

def split (n : ℕ) := 2*(n/4)
def backWidth (n : ℕ) := n - split n
def middle (n : ℕ) := split n / 2 + (backWidth n + 1)/2

theorem split_le (n : ℕ) : split n ≤ n := by unfold split;omega
theorem split_even (n : ℕ) : split n%2 = 0 := by unfold split;omega
theorem middle_size (n : ℕ) : middle n = (n+1)/2 := by
  unfold middle backWidth split
  omega

theorem gather_step (n : ℕ) :
    put (split n/2) (by unfold middle backWidth split;omega : split n/2 + middle n ≤ n)
      (exchange (split n/2) ((backWidth n+1)/2)) *
    put (split n) (by unfold backWidth split;omega : split n + backWidth n ≤ n) (gather (backWidth n)) *
    put 0 (by have := split_le n;omega : 0+split n ≤ n) (gather (split n)) = gather n :=
  split_gather (split_le n) (split_even n)

end Fourier.Benes
