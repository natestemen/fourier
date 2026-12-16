import Fourier.VirtualPanel

/-!
# From a list of unequal runs to the two stable exchanges

The run-level and position-level permutations have corresponding
cuts. Prefix positions have distinct labels and are fixed by both
permutations. Empty runs retain their label in the transported order.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv

variable {m n N r : ℕ}

structure Aligned (P : Plan N) (Q : Plan m) (L : Fin N → Fin m) : Prop where
  a : ∀ i, (L i).val < Q.a ↔ i.val < P.a
  b : ∀ i, (L i).val < Q.b ↔ i.val < P.b
  c : ∀ i, (L i).val < Q.c ↔ i.val < P.c

namespace Aligned
variable {P : Plan N} {Q : Plan m} {L : Fin N → Fin m} (u : Aligned P Q L)

def routed (P : Plan N) (Q : Plan m) (L : Fin N → Fin m) (j : Fin N) :=
  Q.perm (L (P.perm.symm j))

def reorder (P : Plan N) (Q : Plan m) (L : Fin N → Fin m) :
    Reorder L (routed P Q L) P.perm where
  names := Q.perm
  pos i := by simp [routed]

def bands : Bands L P where
  start := Q.initial
  first := Q.X
  second := Q.Y
  startPos i := by simp [Plan.initial,segment,u.a]
  firstPos i := by simp only [Plan.X,segment,mem_filter,mem_univ,true_and,← not_lt,u.a,u.b]
  secondPos i := by simp only [Plan.Y,segment,mem_filter,mem_univ,true_and,← not_lt,u.b,u.c]

include u in
theorem monotone (inc : Monotone L) : Monotone (routed P Q L) := by
  intro a b le
  obtain ⟨i,rfl⟩ := P.perm.surjective a
  obtain ⟨j,rfl⟩ := P.perm.surjective b
  simp only [routed,Equiv.symm_apply_apply]
  rcases lt_trichotomy i j with lt|e|gt
  · rcases (inc lt.le).eq_or_lt with same|strict
    · rw [same]
    apply not_lt.mp
    rw [Q.inverts strict,u.a,u.b,u.b,u.c,← P.inverts lt]
    exact le.not_gt
  · rw [e]
  · rcases (inc gt.le).eq_or_lt with same|strict
    · rw [same]
    apply le_of_lt
    rw [Q.inverts strict,u.a,u.b,u.b,u.c,← P.inverts gt]
    exact le.lt_of_ne (P.perm.injective.ne gt.ne')

end Aligned

namespace Series
variable (X : Series N r)

def labels (t : Fin N) : Fin (X.cut 0 + r) :=
  if h : t.val < X.cut 0 then ⟨t.val,by omega⟩
  else ⟨X.cut 0 + (X.locate t (not_lt.mp h)).choose.val,by
    have := (X.locate t (not_lt.mp h)).choose.isLt
    omega⟩

theorem threshold (d : ℕ) (hd : d ≤ r) (t : Fin N) :
    (X.labels t).val < X.cut 0 + d ↔ t.val < X.cut d := by
  rw [labels]
  split
  · have := X.mono (Nat.zero_le d) hd
    dsimp
    omega
  · rename_i h
    let i := (X.locate t (not_lt.mp h)).choose
    obtain ⟨j,he⟩ := (X.locate t (not_lt.mp h)).choose_spec
    have bounds : X.cut i.val ≤ t.val ∧ t.val < X.cut (i.val+1) := by
      have b := X.bounds i j
      rwa [show (X.interval i).slot j = t from he] at b
    change X.cut 0 + i.val < X.cut 0 + d ↔ _
    constructor
    · intro lt
      exact bounds.2.trans_le (X.mono (show i.val+1 ≤ d by omega) hd)
    · intro lt
      by_contra! ge
      have := X.mono (show d ≤ i.val by omega) i.isLt.le
      omega

theorem labels_mono : Monotone X.labels := by
  intro t u le
  by_cases h : u.val < X.cut 0
  · have lt := lt_of_le_of_lt (Fin.le_def.mp le) h
    simp only [labels,dif_pos h,dif_pos lt,Fin.le_def]
    exact le
  · let i := (X.locate u (not_lt.mp h)).choose
    obtain ⟨j,he⟩ := (X.locate u (not_lt.mp h)).choose_spec
    have b := (X.bounds i j).2
    rw [show (X.interval i).slot j = u from he] at b
    have lt := (X.threshold _ i.isLt t).mpr (lt_of_le_of_lt (Fin.le_def.mp le) b)
    have e : (X.labels u).val = X.cut 0 + i.val := by rw [labels,dif_neg h]
    rw [Fin.le_def,e]
    omega

theorem labels_within : X.Within X.labels := by
  intro t u eq
  by_cases ht : t.val < X.cut 0
  · have hu := ((X.threshold 0 (Nat.zero_le _) u).mp (by
      rw [← eq,X.threshold 0 (Nat.zero_le _)]; exact ht))
    left
    apply Fin.ext
    simpa only [labels,dif_pos ht,dif_pos hu] using congrArg Fin.val eq
  · right
    obtain ⟨i,j,he⟩ := X.locate t (not_lt.mp ht)
    have b := X.bounds i j
    rw [he] at b
    refine ⟨i,⟨j,he⟩,X.contains i u ?_ ?_⟩
    · rw [← not_lt,← X.threshold _ i.isLt.le,← eq,X.threshold _ i.isLt.le]
      exact not_lt.mpr b.1
    · rw [← X.threshold _ i.isLt,← eq,X.threshold _ i.isLt]
      exact b.2

variable (Z : Plan r)

def physical : Plan N :=
  ⟨X.cut Z.a,X.cut Z.b,X.cut Z.c,X.mono Z.ab (Z.bc.trans Z.fit),X.mono Z.bc Z.fit,
    (X.mono Z.fit le_rfl).trans_eq X.final⟩

def columns : Plan (X.cut 0 + r) :=
  ⟨X.cut 0 + Z.a,X.cut 0 + Z.b,X.cut 0 + Z.c,Nat.add_le_add_left Z.ab _,
    Nat.add_le_add_left Z.bc _,Nat.add_le_add_left Z.fit _⟩

theorem alignment : Aligned (X.physical Z) (X.columns Z) X.labels :=
  ⟨X.threshold _ (Z.ab.trans (Z.bc.trans Z.fit)),X.threshold _ (Z.bc.trans Z.fit),X.threshold _ Z.fit⟩

end Series
end Fourier.Young.Cut.Panel
