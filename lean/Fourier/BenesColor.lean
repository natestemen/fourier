import Mathlib.GroupTheory.Perm.Cycle.Factors
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Positivity

/-!
# Alternating Beneš colors by simultaneous orbit minima

Input and output pairings are fixed-point-free involutions of the
edges. Their product traverses the two color classes separately,
even on parallel-edge components. Each pointer-doubling round uses
one permutation of the preceding arrays.
-/

namespace Fourier.Benes
open Equiv Equiv.Perm
variable {α : Type}

structure Round (α : Type) where
  jump : Perm α
  value : α → ℕ

def Round.next (p : Round α) : Round α where
  jump := p.jump * p.jump
  value i := min (p.value i) (p.value (p.jump i))

def rounds (u : Perm α) (key : α → ℕ) : ℕ → Round α
  | 0 => ⟨u,key⟩
  | j+1 => (rounds u key j).next

variable (u : Perm α) (key : α → ℕ)

theorem jump (j : ℕ) : (rounds u key j).jump = u ^ (2^j) := by
  induction j with
  | zero => simp [rounds]
  | succ j ih => rw [rounds,Round.next];simp only [ih,pow_succ (2 : ℕ),mul_two,pow_add]

theorem reached (j : ℕ) (x : α) : ∃ a : ℕ, a < 2^j ∧
    (rounds u key j).value x = key ((u ^ a) x) := by
  induction j generalizing x with
  | zero => exact ⟨0,by simp,by simp [rounds]⟩
  | succ j ih =>
    simp only [rounds,Round.next,jump,pow_succ (2 : ℕ)]
    rcases le_total ((rounds u key j).value x) ((rounds u key j).value ((u ^ (2^j)) x)) with h|h
    · obtain ⟨a,lt,e⟩ := ih x
      exact ⟨a,by omega,(min_eq_left h).trans e⟩
    · obtain ⟨a,lt,e⟩ := ih ((u ^ (2^j)) x)
      refine ⟨a+2^j,by omega,?_⟩
      rw [min_eq_right h,pow_add,Perm.mul_apply,e]

theorem lower (j : ℕ) (x : α) (a : ℕ) (ha : a < 2^j) :
    (rounds u key j).value x ≤ key ((u ^ a) x) := by
  induction j generalizing x a with
  | zero =>
    obtain rfl : a = 0 := by simpa using ha
    simp [rounds]
  | succ j ih =>
    rw [pow_succ] at ha
    simp only [rounds,Round.next,jump]
    by_cases lt : a < 2^j
    · exact (min_le_left _ _).trans (ih x a lt)
    refine (min_le_right _ _).trans ?_
    have e := ih ((u ^ (2^j)) x) (a-2^j) (by omega)
    rwa [← Perm.mul_apply,← pow_add,Nat.sub_add_cancel (not_lt.mp lt)] at e

variable [Fintype α] [DecidableEq α] {j : ℕ} (cover : Fintype.card α ≤ 2^j)

include cover in
theorem minimum (x : α) (a : ℕ) :
    (rounds u key j).value x ≤ key ((u ^ a) x) := by
  by_cases fixed : u x = x
  · rw [pow_apply_eq_self_of_apply_eq_self fixed]
    simpa using lower u key j x 0 (by positivity)
  · have pos : 0 < (u.cycleOf x).support.card :=
      Finset.card_pos.mpr ⟨x,mem_support_cycleOf_iff.mpr ⟨SameCycle.refl _ _,mem_support.mpr fixed⟩⟩
    have bound := (Finset.card_le_univ (u.cycleOf x).support).trans cover
    have h := lower u key j x _ ((Nat.mod_lt a pos).trans_le bound)
    rwa [pow_mod_card_support_cycleOf_self_apply] at h

include cover in
theorem constant {x y : α} (rel : SameCycle u x y) :
    (rounds u key j).value x = (rounds u key j).value y := by
  have aux {x y : α} (r : SameCycle u x y) :
      (rounds u key j).value x ≤ (rounds u key j).value y := by
    obtain ⟨b,_,eq⟩ := reached u key j y
    obtain ⟨a,ha⟩ := r.exists_nat_pow_eq
    rw [eq,← ha,← Perm.mul_apply,← pow_add]
    exact minimum u key cover _ _
  exact le_antisymm (aux rel) (aux rel.symm)

omit [Fintype α] [DecidableEq α] in
theorem separated (inj : Function.Injective key) (j : ℕ) {x y : α}
    (ne : ¬ SameCycle u x y) : (rounds u key j).value x ≠ (rounds u key j).value y := by
  intro e
  obtain ⟨a,_,ha⟩ := reached u key j x
  obtain ⟨b,_,hb⟩ := reached u key j y
  have eq := inj (ha.symm.trans (e.trans hb))
  apply ne
  apply (sameCycle_pow_left (n := a)).mp
  apply (sameCycle_pow_right (n := b)).mp
  rw [eq]

structure Pairing (α : Type) where
  mate : Perm α
  twice : ∀ i, mate (mate i) = i
  moves : ∀ i, mate i ≠ i

namespace Pairing
variable (s t : Pairing α)

def orbit := s.mate * t.mate

omit [Fintype α] [DecidableEq α] in
theorem reflection (a : ℕ) (x : α) :
    (s.orbit t ^ a) (s.mate ((s.orbit t ^ a) x)) = s.mate x := by
  induction a with
  | zero => simp
  | succ a ih =>
    rw [pow_succ (s.orbit t) a,Perm.mul_apply,Perm.mul_apply]
    change (s.orbit t ^ a) (s.mate (t.mate (s.mate ((s.orbit t ^ a) (s.orbit t x))))) = _
    rw [show (s.orbit t ^ a) (s.orbit t x) = s.orbit t ((s.orbit t ^ a) x) by
      rw [← Perm.mul_apply,← Perm.mul_apply,← pow_succ,← pow_succ']]
    simp only [orbit,Perm.mul_apply,twice] at *
    exact ih

omit [DecidableEq α] in
theorem distinct (x : α) : ¬ SameCycle (s.orbit t) x (s.mate x) := by
  intro rel
  obtain ⟨a,e⟩ := rel.exists_nat_pow_eq
  let b := a/2
  have ref := s.reflection t b x
  rcases (show a = b+b ∨ a = b+(b+1) by unfold b;omega) with even|odd
  · rw [even,pow_add,Perm.mul_apply] at e
    exact s.moves _ ((s.orbit t ^ b).injective (ref.trans e.symm))
  · rw [odd,pow_add,Perm.mul_apply,pow_succ',Perm.mul_apply] at e
    have eq := (s.orbit t ^ b).injective (e.trans ref.symm)
    exact t.moves _ (s.mate.injective eq)

def low (key : α → ℕ) (j : ℕ) (x : α) : Prop :=
  (rounds (s.orbit t) key j).value x < (rounds (s.orbit t) key j).value (s.mate x)

omit [DecidableEq α] in
theorem opposite_s (inj : Function.Injective key) (j : ℕ) (x : α) :
    s.low t key j (s.mate x) ↔ ¬s.low t key j x := by
  have ne := separated (s.orbit t) key inj j (s.distinct t x)
  rw [low,low,s.twice]
  omega

include cover in
theorem opposite_t (inj : Function.Injective key) (x : α) :
    s.low t key j (t.mate x) ↔ ¬s.low t key j x := by
  have eq (y : α) : (rounds (s.orbit t) key j).value (s.orbit t y) =
      (rounds (s.orbit t) key j).value y :=
    constant _ _ cover (sameCycle_apply_left.mpr (SameCycle.refl _ _))
  have a := eq (t.mate x)
  have b := eq x
  rw [show s.orbit t (t.mate x) = s.mate x by simp [orbit,t.twice]] at a
  have ne := separated (s.orbit t) key inj j (s.distinct t x)
  rw [low,← a,show s.mate (t.mate x) = s.orbit t x from rfl,b,low]
  omega

omit [DecidableEq α] in
theorem unique_min (inj : Function.Injective key) (j : ℕ) (x : α)
    (zero : key x = 0) : s.low t key j x := by
  have lo := lower (s.orbit t) key j x 0 (by positivity)
  simp only [pow_zero,Perm.one_apply,zero] at lo
  have ne := separated (s.orbit t) key inj j (s.distinct t x)
  rw [low]
  omega

end Pairing
end Fourier.Benes
