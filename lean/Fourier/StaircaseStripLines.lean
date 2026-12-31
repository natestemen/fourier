import Fourier.StaircaseStripOrder
import Fourier.FmmSquareResidues

/-!
# A compact mutable strip register

Line i represents the half-open integer interval (lo i, hi i]. Both
endpoints are translated by one common integer. Empty lines remain
allocated. Only the upper endpoint of a nonempty line can be emitted.
Its line and the emitted coordinate reconstruct the previous register.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open Strip Finset Triangular

structure Lines (r : ℕ) where
  lo : Fin r → ℕ
  hi : Fin r → ℕ
  le : ∀ i, lo i ≤ hi i
  gap : ∀ {i j}, i < j → hi i < lo j

namespace Lines
variable {r k : ℕ} (B : Lines r)

abbrev Active := {i // B.lo i < B.hi i}

def present (t : ℕ) := ∃ i, B.lo i < t ∧ t ≤ B.hi i

/-- The labels are needed to specify and verify the matrix. They are
never expanded into a second physical array by the circuit. -/
structure Lists (w : Fin k → ℕ) : Prop where
  sorted : StrictMono w
  range : ∀ t, (∃ i, w i = t) ↔ B.present t

theorem unique {i j : Fin r} {t : ℕ}
    (li : B.lo i < t) (hi : t ≤ B.hi i)
    (lj : B.lo j < t) (hj : t ≤ B.hi j) : i = j := by
  rcases lt_trichotomy i j with l|e|g
  · have := B.gap l
    omega
  · exact e
  · have := B.gap g
    omega

theorem mono : StrictMono B.hi := fun _ j h => (B.gap h).trans_le (B.le j)

theorem active_count : Fintype.card B.Active ≤ r :=
  (Fintype.card_le_of_injective Subtype.val Subtype.val_injective).trans (Fintype.card_fin r).le

def drop (i : B.Active) : Lines r where
  lo := B.lo
  hi := Function.update B.hi i.val (B.hi i.val - 1)
  le j := by
    by_cases e : j = i.val
    · subst j
      rw [Function.update_self]
      exact Nat.le_sub_one_of_lt i.property
    · rw [Function.update_of_ne e]
      exact B.le _
  gap := by
    intro a b h
    apply lt_of_le_of_lt _ (B.gap h)
    rw [Function.update_apply]
    split
    · next e => subst a; omega
    · exact le_rfl

theorem recover (i : B.Active) :
    Function.update (B.drop i).hi i.val (B.hi i.val) = B.hi := by
  funext j
  by_cases e : j = i.val <;> simp [e,drop]

theorem present_drop (i : B.Active) (t : ℕ) :
    (B.drop i).present t ↔ B.present t ∧ t ≠ B.hi i.val := by
  simp only [present,drop,Function.update_apply]
  constructor
  · rintro ⟨j,lo,hi⟩
    by_cases e : j = i.val
    · subst j
      rw [if_pos rfl] at hi
      exact ⟨⟨_,lo,by omega⟩,by omega⟩
    rw [if_neg e] at hi
    exact ⟨⟨_,lo,hi⟩,fun eq => e (B.unique lo hi (eq.symm ▸ i.property) eq.le)⟩
  · rintro ⟨⟨j,lo,hi⟩,ne⟩
    refine ⟨_,lo,?_⟩
    split
    · next e => subst j; omega
    · exact hi

variable {B} {w : Fin k → ℕ} (e : B.Lists w)

def Lists.rank (e : B.Lists w) (i : B.Active) : Fin k :=
  ((e.range _).mpr ⟨i.val,i.property,le_rfl⟩).choose

theorem Lists.at_rank (i : B.Active) : w (e.rank i) = B.hi i.val :=
  ((e.range _).mpr ⟨i.val,i.property,le_rfl⟩).choose_spec

theorem Lists.rank_injective : Function.Injective e.rank := by
  intro i j eq
  have h := congrArg w eq
  rw [e.at_rank,e.at_rank] at h
  exact Subtype.ext (B.mono.injective h)

theorem Lists.split (l : Fin k) (h : l ∉ Set.range e.rank) :
    ∃ j, w j = w l + 1 := by
  obtain ⟨i,lo,hi⟩ := (e.range _).mp ⟨l,rfl⟩
  have ne : w l ≠ B.hi i := fun eq =>
    h ⟨⟨i,lo.trans_le hi⟩,e.sorted.injective ((e.at_rank _).trans eq.symm)⟩
  exact (e.range _).mpr ⟨i,by omega,by omega⟩

def labels {h : ℕ} (o : ℕ) (t : Fin h → ℕ) (l : Fin h) : ℝ := (t l : ℝ) - o

include e in
theorem Lists.spaced (o : ℕ) : Separated (labels o w) := by
  have inj : Function.Injective (fun j => (w j : ℤ) - o) :=
    fun i j he => e.sorted.injective (by dsimp at he; omega)
  simpa [labels] using separated_of_int _ inj

theorem Lists.unavailable (o : ℕ) (l : Fin k) (h : l ∉ Set.range e.rank) :
    mass (labels o w) l = 0 := by
  obtain ⟨j,hj⟩ := e.split l h
  apply prod_eq_zero (mem_univ j)
  rw [show labels o w l - labels o w j = -1 by unfold labels; rw [hj]; push_cast; ring]
  norm_num

variable {z : Fin (k+1) → ℕ} (f : B.Lists z)

theorem Lists.after (i : B.Active) :
    (B.drop i).Lists (z ∘ (f.rank i).succAbove) := by
  refine ⟨f.sorted.comp (Fin.strictMono_succAbove _),fun t => ?_⟩
  rw [present_drop,← f.range,← f.at_rank i]
  constructor
  · rintro ⟨j,rfl⟩
    exact ⟨⟨_,rfl⟩,f.sorted.injective.ne (Fin.succAbove_ne _ _)⟩
  · rintro ⟨⟨l,rfl⟩,h⟩
    obtain ⟨j,rfl⟩ := Fin.exists_succAbove_eq (f.sorted.injective.ne_iff.mp h)
    exact ⟨j,rfl⟩

end Lines
end Fourier.Staircase.Peel
