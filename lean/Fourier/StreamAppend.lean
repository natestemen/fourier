import Fourier.StableShuffle
import Fourier.Prefix

/-!
# Concatenation of signed induction masks

A second stream can start at the old count left by the first one.
The induced permutation is obtained by carrying the first result
through the second stream. The only transport is associativity of
addition in the rank of the symmetric group.
-/

noncomputable section
namespace Fourier.Young.SignedInduction.Stream

variable {n h M k N : ℕ} (d : Stream n h M) (e : Stream (n+h) k N)
  (join : e.r 0 = M)

private def joined (t : ℕ) := if t ≤ h then d.r t else e.r (t-h)

private theorem joined_left {t : ℕ} (ht : t ≤ h) : joined d e t = d.r t := if_pos ht

include join in
private theorem joined_right (t : ℕ) : joined d e (h+t) = e.r t := by
  cases t with
  | zero => rw [Nat.add_zero, joined_left d e le_rfl, d.finish, join]
  | succ t => simp [joined]

/-- Concatenate the old/star decisions, identifying the common cut. -/
def append (join : e.r 0 = M) : Stream n (h+k) N where
  r := joined d e
  start := (joined_left d e (Nat.zero_le _)).trans_le d.start
  finish := (joined_right d e join k).trans e.finish
  step t ht := by
    rcases lt_or_ge t h with lt | ge
    · rw [joined_left d e lt, joined_left d e lt.le]
      exact d.step t lt
    obtain ⟨a,rfl⟩ := Nat.exists_eq_add_of_le ge
    rw [Nat.add_assoc, joined_right d e join, joined_right d e join]
    exact e.step a (by omega)

theorem append_left {t : ℕ} (ht : t ≤ h) : (d.append e join).r t = d.r t :=
  joined_left d e ht

theorem append_right (t : ℕ) : (d.append e join).r (h+t) = e.r t :=
  joined_right d e join t

theorem perm_append_left (p : GroupN n) {t : ℕ} (ht : t ≤ h) :
    (d.append e join).perm p t (by omega) = d.perm p t ht := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [perm, append_left d e join ht, append_left d e join (show t ≤ h by omega),
      ih (by omega)]

def recast {a b : ℕ} (he : a = b) (p : GroupN a) : GroupN b := he ▸ p

@[simp] theorem recast_apply {a b : ℕ} (he : a = b) (p : GroupN a) (i : Fin a) :
    recast he p (Fin.cast he i) = Fin.cast he (p i) := by subst b; rfl

private theorem extend_congr {a b m m' l l' : ℕ} {p : GroupN a} {q : GroupN b}
    {h₁ : m ≤ a} {h₂ : m' ≤ b} (he : a = b)
    (hp : recast he p = q) (hm : m = m') (hl : l = l') :
    recast (congrArg Nat.succ he) (extend p m l h₁) = extend q m' l' h₂ := by
  subst b m' l' q
  rfl

/-- Composition holds at every prefix of the second stream. -/
theorem perm_append_right (p : GroupN n) (t : ℕ) (ht : t ≤ k) :
    recast (Nat.add_assoc n h t).symm ((d.append e join).perm p (h+t) (by omega)) =
      e.perm (d.perm p h le_rfl) t ht := by
  induction t with
  | zero => exact d.perm_append_left e join p le_rfl
  | succ t ih =>
    change recast (congrArg Nat.succ (Nat.add_assoc n h t).symm)
      ((d.append e join).perm p (h+t+1) (by omega)) = _
    rw [perm, perm]
    exact extend_congr (Nat.add_assoc n h t).symm (ih (by omega))
      (d.append_right e join t) (d.append_right e join (t+1))

theorem perm_append (p : GroupN n) :
    recast (Nat.add_assoc n h k).symm ((d.append e join).perm p (h+k) le_rfl) =
      e.perm (d.perm p h le_rfl) k le_rfl :=
  d.perm_append_right e join p k le_rfl

/-- The initial permutation acts on exactly the first n destinations. -/
theorem perm_factor (p : GroupN n) (t : ℕ) (ht : t ≤ h) :
    d.perm p t ht = Prefix.embed p t * d.perm 1 t ht := by
  induction t with
  | zero => exact (mul_one p).symm
  | succ t ih =>
    rw [perm, perm, Prefix.embed, ih (by omega)]
    unfold extend
    split <;> simp only [fixLast_mul, mul_assoc]

/-- The two shuffles multiply after fixing the k fresh destinations. -/
theorem perm_append_mul (p : GroupN n) :
    recast (Nat.add_assoc n h k).symm ((d.append e join).perm p (h+k) le_rfl) =
      Prefix.embed (d.perm p h le_rfl) k * e.perm 1 k le_rfl := by
  rw [perm_append, e.perm_factor]

end Fourier.Young.SignedInduction.Stream
