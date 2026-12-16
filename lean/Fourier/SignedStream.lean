import Fourier.SignedWeights

/-!
# Multiply a signed induction stream into one group element

At time t there are n+t emitted boxes and r(t) old boxes. The next
position is either an old letter or a star. A single group element
acts on the final vector, even if a strip at an intermediate cut
does not support the required character.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.SignedInduction
open Contents Strip StripSeed PieriDetour

structure Stream (n h M : ℕ) where
  r : ℕ → ℕ
  start : r 0 ≤ n
  step : ∀ t, t < h → r (t+1) = r t ∨ r (t+1) = r t + 1
  finish : r h = M

namespace Stream
variable {n h M : ℕ} (d : Stream n h M)

theorem fits {t : ℕ} (ht : t ≤ h) : d.r t ≤ n+t := by
  induction t with
  | zero => exact d.start
  | succ t ih =>
    have := ih (by omega)
    have := d.step t ht
    omega

theorem bound {t : ℕ} (ht : t ≤ h) : d.r t ≤ M := by
  induction ht using Nat.decreasingInduction with
  | self => exact d.finish.le
  | of_succ t ht ih =>
    have := d.step t ht
    omega

def extend {n : ℕ} (p : GroupN n) (m k : ℕ) (le : m ≤ n) : GroupN (n+1) :=
  if k = m then fixLast p else fixLast p * PieriMove.move ⟨m,Nat.lt_succ_of_le le⟩

def perm (p : GroupN n) : (t : ℕ) → t ≤ h → GroupN (n+t)
  | 0, _ => p
  | t+1, ht => extend (perm p t (by omega)) (d.r t) (d.r (t+1)) (d.fits (by omega))

variable {A : Shape M} {B : Shape (n+h)} (s : Orientation)
  (T : Tableau A) (U : Tableau B) (p : GroupN n)

def old (t : ℕ) (ht : t ≤ h) := (take T (d.bound ht)).1.val

def out (t : ℕ) (ht : t ≤ h) := (take U (Nat.add_le_add_left ht n)).1.val

def localWeight (j : Fin h) : ℝ :=
  weight s (d.old T j.val j.isLt.le) (d.old T (j.val+1) j.isLt)
    (out U j.val j.isLt.le) (out U (j.val+1) j.isLt)

def component (t : ℕ) (ht : t ≤ h) :=
  entry s (take T (d.bound ht)).2 (take U (Nat.add_le_add_left ht n)).2 (d.perm p t ht)

private theorem advance (t : ℕ) (ht : t < h) (k : ℕ) (hk : k ≤ M)
    (next : k = d.r t ∨ k = d.r t + 1) :
    entry s (take T hk).2 (take U (Nat.add_le_add_left (Nat.succ_le_of_lt ht) n)).2
        (extend (d.perm p t ht.le) (d.r t) k (d.fits ht.le)) =
      weight s (d.old T t ht.le) (take T hk).1.val
        (out U t ht.le) (out U (t+1) ht) * d.component s T U p t ht.le := by
  unfold component old out extend
  have hu : n+t+1 ≤ n+h := Nat.add_le_add_left ht n
  rw [take_next U hu]
  rcases next with rfl|rfl
  · rw [if_pos rfl]
    exact entry_star s (d.fits ht.le) (take_adds U hu) _ _ _
  · rw [if_neg (by omega), take_next T hk]
    exact entry_old s (d.fits ht.le) (take_adds T hk) (take_adds U hu) _ _ _

theorem advance_one (j : Fin h) :
    d.component s T U p (j.val+1) j.isLt =
      d.localWeight s T U j * d.component s T U p j.val j.isLt.le := by
  rw [component, perm]
  exact d.advance s T U p j.val j.isLt _ (d.bound j.isLt) (d.step _ j.isLt)

theorem partial_product (t : ℕ) (ht : t ≤ h) :
    d.component s T U p t ht =
      (∏ i : Fin t, d.localWeight s T U (Fin.castLE ht i)) * d.component s T U p 0 (by omega) := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [d.advance_one s T U p ⟨t,ht⟩, Fin.prod_univ_castSucc, ih (by omega)]
    exact (mul_left_comm _ _ _).trans (mul_assoc _ _ _).symm

private theorem last_old (k : ℕ) (hk : k ≤ M) (eq : k = M) (q : GroupN (n+h)) :
    entry s (take T hk).2 U q = entry s T U q := by
  subst k
  rw [take_full]

theorem product :
    entry s T U (d.perm p h le_rfl) =
      (∏ i, d.localWeight s T U i) * d.component s T U p 0 (Nat.zero_le _) := by
  have e := d.partial_product s T U p h le_rfl
  rw [component, take_full, last_old s T U _ _ d.finish] at e
  exact e

theorem global {m : ℕ} {κ : Shape m} {ν : Shape n} (e : d.r 0 = m)
    (V : Tableau κ) (W : Tableau ν) (pre : Extends V T) (image : Extends W U) :
    entry s T U (d.perm p h le_rfl) =
      (∏ i, d.localWeight s T U i) * entry s V W p := by
  subst m
  rw [product, component, take_eq _ _ V pre, take_eq _ _ W image]
  rfl

theorem cuts_valid (nz : (∏ i, d.localWeight s T U i) ≠ 0)
    (startOK : Valid s (d.old T 0 (Nat.zero_le _)) (out U 0 (Nat.zero_le _)))
    (t : ℕ) (ht : t ≤ h) : Valid s (d.old T t ht) (out U t ht) := by
  cases t with
  | zero => exact startOK
  | succ t =>
    have hf := (Finset.prod_ne_zero_iff.mp nz) ⟨t,ht⟩ (Finset.mem_univ _)
    exact (weight_valid hf).2

end Stream
end Fourier.Young.SignedInduction
