import Fourier.SignedStream

/-!
# Stable shuffle semantics of the signed induction permutation

A cut has two contiguous source blocks, the old letters followed by
the stars. The destination of a letter is its time in the emitted
word. The initial permutation can be arbitrary. Its old arguments
stay fixed, and its suffix arguments move right as new old letters
are inserted.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.SignedInduction.Stream
open Equiv

variable {n h M k N : ℕ}

private theorem inverse_cast (p : GroupN n) (m k : ℕ) (le : m ≤ n) (j : Fin n) :
    (extend p m k le).symm j.castSucc =
      if k = m then (p.symm j).castSucc
      else cycle ⟨m,Nat.lt_succ_of_le le⟩ (p.symm j).castSucc := by
  rw [Equiv.symm_apply_eq, extend]
  split
  · rw [fixLast_cast, Equiv.apply_symm_apply]
  · simp [Perm.mul_apply, PieriMove.move, fixLast_cast]

private theorem inverse_last (p : GroupN n) (m k : ℕ) (le : m ≤ n) :
    ((extend p m k le).symm (Fin.last n)).val = if k = m then n else m := by
  have he : (extend p m k le).symm (Fin.last n) =
      if k = m then Fin.last n else ⟨m,Nat.lt_succ_of_le le⟩ := by
    rw [Equiv.symm_apply_eq, extend]
    split
    · rw [fixLast_last]
    · rw [Perm.mul_apply, PieriMove.move_self, fixLast_last]
  rw [he]
  split <;> rfl

private theorem inverse_step (p : GroupN n) {m k : ℕ} (le : m ≤ n)
    (step : k = m ∨ k = m+1) (j : Fin n) :
    ((extend p m k le).symm j.castSucc).val =
      if (p.symm j).val < m then (p.symm j).val else (p.symm j).val + k - m := by
  rw [inverse_cast]
  by_cases hk : k = m
  · simp [hk]
  rw [if_neg hk, cycle_cast]
  split <;> simp only [Fin.val_castSucc, Fin.val_succ]
  omega

variable (d : Stream n h M) (p : GroupN n)

theorem mono {a b : ℕ} (ab : a ≤ b) (bh : b ≤ h) : d.r a ≤ d.r b := by
  induction b, ab using Nat.le_induction with
  | base => exact le_rfl
  | succ b hb ih =>
    have := ih (by omega)
    have := d.step b bh
    omega

/-- Rank of any previously emitted letter at a later cut. -/
theorem carry {u t : ℕ} (ut : u ≤ t) (ht : t ≤ h) (a : Fin (n+u)) (b : Fin (n+t))
    (eq : b.val = a.val) :
    ((d.perm p t ht).symm b).val =
      if ((d.perm p u (ut.trans ht)).symm a).val < d.r u then
        ((d.perm p u (ut.trans ht)).symm a).val
      else ((d.perm p u (ut.trans ht)).symm a).val + d.r t - d.r u := by
  induction t, ut using Nat.le_induction with
  | base =>
    rw [show b = a from Fin.ext eq]
    simp
  | succ t hut ih =>
    let j : Fin (n+t) := ⟨a.val,by omega⟩
    have hj : b = j.castSucc := Fin.ext eq
    rw [hj, perm, inverse_step _ _ (d.step _ ht), ih (by omega) j rfl]
    have := d.mono hut (show t ≤ h by omega)
    have := d.step t ht
    split_ifs <;> omega

/-- The old inputs of the starting word retain their original images. -/
theorem perm_prefix (i : Fin n) (hi : i.val < d.r 0) (t : ℕ) (ht : t ≤ h) :
    d.perm p t ht (i.castAdd t) = (p i).castAdd t := by
  apply ((d.perm p t ht).eq_symm_apply).mp
  symm
  apply Fin.ext
  have hc := d.carry p (Nat.zero_le t) ht (p i) ((p i).castAdd t) rfl
  simpa only [perm, Equiv.symm_apply_apply, if_pos hi, Fin.val_castAdd] using hc

/-- Old letters inserted later all precede the existing star block.
A displaced input still has the image assigned by the starting permutation. -/
theorem perm_suffix (i : Fin n) (hi : d.r 0 ≤ i.val) (t : ℕ) (ht : t ≤ h)
    (j : Fin (n+t)) (hj : j.val = i.val + d.r t - d.r 0) :
    d.perm p t ht j = (p i).castAdd t := by
  apply ((d.perm p t ht).eq_symm_apply).mp
  symm
  apply Fin.ext
  rw [hj]
  have hc := d.carry p (Nat.zero_le t) ht (p i) ((p i).castAdd t) rfl
  simpa only [perm, Equiv.symm_apply_apply, if_neg (not_lt.mpr hi)] using hc

/-- Explicit inverse permutation at the birth time of a letter, read
at any later cut. Stars keep their rank relative to all earlier stars. -/
theorem new_rank {t : ℕ} (ht : t ≤ h) (j : Fin t) :
    ((d.perm p t ht).symm ⟨n+j.val,by omega⟩).val =
      if d.r (j.val+1) = d.r j.val then n+j.val+d.r t-d.r j.val else d.r j.val := by
  have hc := d.carry p (u := j.val+1) j.isLt ht (Fin.last (n+j.val))
    (⟨n+j.val,by omega⟩ : Fin (n+t)) rfl
  have step := d.step j.val (j.isLt.trans_le ht)
  have le := d.fits (show j.val ≤ h by omega)
  have last : ((d.perm p (j.val+1) (j.isLt.trans_le ht)).symm (Fin.last (n+j.val))).val =
      if d.r (j.val+1) = d.r j.val then n+j.val else d.r j.val := by
    rw [perm]
    exact inverse_last (d.perm p j.val (j.isLt.le.trans ht)) _ _ _
  rw [last] at hc
  split_ifs at hc ⊢ <;> omega

/-- A new old letter is the next argument of the prefix block. -/
theorem perm_old {t : ℕ} (ht : t ≤ h) (j : Fin t)
    (old : d.r (j.val+1) = d.r j.val + 1) :
    d.perm p t ht ⟨d.r j.val,by have := d.fits (j.isLt.le.trans ht); omega⟩ =
      ⟨n+j.val,by omega⟩ := by
  apply ((d.perm p t ht).eq_symm_apply).mp
  exact Fin.ext ((d.new_rank p ht j).trans (if_neg (by omega))).symm

/-- A new star follows both the original suffix and all previous stars. -/
theorem perm_star {t : ℕ} (ht : t ≤ h) (j : Fin t)
    (star : d.r (j.val+1) = d.r j.val) (i : Fin (n+t))
    (hi : i.val = n + j.val + d.r t - d.r j.val) :
    d.perm p t ht i = ⟨n+j.val,by omega⟩ := by
  apply ((d.perm p t ht).eq_symm_apply).mp
  exact Fin.ext (hi.trans ((d.new_rank p ht j).trans (if_pos star)).symm)

/-- The inverse ranks at all original destinations, including those
belonging to the original star block. -/
theorem initial_rank (t : ℕ) (ht : t ≤ h) (a : Fin n) :
    ((d.perm p t ht).symm (a.castAdd t)).val =
      if (p.symm a).val < d.r 0 then (p.symm a).val
      else (p.symm a).val + d.r t - d.r 0 := by
  simpa only [perm] using d.carry p (Nat.zero_le t) ht a (a.castAdd t) rfl

end Fourier.Young.SignedInduction.Stream
