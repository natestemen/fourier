import Fourier.InputOrders
import Fourier.StableShuffle

/-!
# Adjacent exchanges in a stream with at most one star

Two adjacent old slots are the images of adjacent positions of the
input strip. Exchanging a star and an old slot changes only the star
placement, with no permutation of the pending positions. The proof
uses ranks of the inverse stream permutation, including all initial
positions of the incoming permutation.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip.Placement
open Young Young.SignedInduction Equiv

variable {m n k h M : ℕ} (start : m ≤ n) (len : M = m+k) (g : GroupN n)
  (p : Placement k h)

include start len p in
def flow : Stream n h M where
  r t := m + p.count t
  start := by simpa only [count_zero,Nat.add_zero] using start
  step t ht := by
    let j : Fin h := ⟨t,ht⟩
    by_cases e : ∃ i, p.slot i = j
    · obtain ⟨i,hi⟩ := e
      right
      change m + p.count (j.val+1) = m + p.count j.val + 1
      rw [← hi,p.count_next,p.count_slot,Nat.add_assoc]
    · push Not at e
      exact Or.inl (congrArg (m + ·) (p.count_idle j e))
  finish := by rw [count_full]; exact len.symm

def run : GroupN (n+h) := (flow start len p).perm g h le_rfl

include start len p in
theorem fits : M ≤ n+h := by
  have b := (flow start len p).fits (le_refl h)
  rw [(flow start len p).finish] at b
  exact b

theorem old_image (i : Fin k) (j : Fin (n+h)) (hj : j.val = m+i.val) :
    run start len g p j = Fin.natAdd n (p.slot i) := by
  let d := flow start len p
  have old : d.r ((p.slot i).val+1) = d.r (p.slot i).val + 1 := by
    simp only [d,flow,p.count_slot,p.count_next,Nat.add_assoc]
  have he := d.perm_old g (le_refl h) (p.slot i) old
  have eq : j.val = d.r (p.slot i).val := by simp only [hj,d,flow,p.count_slot]
  exact (congrArg (run start len g p) (Fin.ext eq)).trans he

private theorem star_rank (t r : Fin (k+1)) :
    ((run start len g (star t)).symm (Fin.natAdd n r)).val =
      if r = t then n+k else m + (r.val - if t < r then 1 else 0) := by
  have he := (flow start len (star t)).new_rank g (le_refl (k+1)) r
  change ((run start len g (star t)).symm (Fin.natAdd n r)).val = _ at he
  rw [he]
  simp only [flow,count,Fin.lt_def]
  split_ifs <;> omega

private theorem prior_rank (t : Fin (k+1)) (r : Fin n) :
    ((run start len g (star t)).symm (r.castAdd (k+1))).val =
      if (g.symm r).val < m then (g.symm r).val else (g.symm r).val + M - m := by
  have he := (flow start len (star t)).initial_rank g (k+1) le_rfl r
  rw [(flow start len (star t)).finish] at he
  simpa only [flow,count_zero,Nat.add_zero] using he

theorem move_star (i j : Fin (k+1)) (adj : i.val+1 = j.val) :
    swap (Fin.natAdd n i) (Fin.natAdd n j) * run start len g (star i) =
      run start len g (star j) := by
  apply Equiv.symm_bijective.injective
  apply Equiv.ext
  intro r
  change (run start len g (star i)).symm
    ((swap (Fin.natAdd n i) (Fin.natAdd n j)).symm r) = _
  rw [Equiv.symm_swap]
  apply Fin.ext
  by_cases old : r.val < n
  · let a : Fin n := ⟨r.val,old⟩
    have e : r = a.castAdd (k+1) := rfl
    rw [e,swap_apply_of_ne_of_ne,prior_rank,prior_rank] <;>
      simp only [ne_eq,Fin.ext_iff,Fin.val_castAdd,Fin.val_natAdd] <;> omega
  · let a : Fin (k+1) := ⟨r.val - n,by omega⟩
    have e : r = Fin.natAdd n a := Fin.ext (Nat.add_sub_of_le (not_lt.mp old)).symm
    rw [e]
    by_cases ai : a = i
    · rw [ai,swap_apply_left,star_rank,star_rank]
      split_ifs <;> omega
    by_cases aj : a = j
    · rw [aj,swap_apply_right,star_rank,star_rank]
      simp
    rw [swap_apply_of_ne_of_ne (by simp [ai]) (by simp [aj]),star_rank,star_rank]
    split_ifs <;> omega

end Fourier.DiagramWindow.InputStrip.Placement
