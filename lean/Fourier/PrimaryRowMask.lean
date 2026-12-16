import Fourier.PrimaryBands

/-!
# Transporting the old and new row cuts at once

For a single column insertion, row lengths above the insertion are
exchanged by the prescribed run permutation. A moved assignment has
the destination cuts if and only if the lengths below the insertion
have the same exchange. This includes the old row prefix.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Series
variable {m k r : ℕ} {A B : Series m r} {X Y : Series (m+k) r} {Z : Plan r}
  {b : Mask m k}

structure RowMask (A : Series m r) (X : Series (m+k) r) (b : Mask m k) : Prop where
  fixed : ∀ t : Fin m, t.val < A.cut 0 → (slot b t).val = t.val
  cut : ∀ i ≤ r, ∀ t : Fin m, (slot b t).val < X.cut i ↔ t.val < A.cut i

namespace RowMask

theorem count (s : RowMask A X b) {i : ℕ} (hi : i ≤ r) :
    prior (slot b) (X.cut i) = A.cut i := by
  have high := (A.mono hi le_rfl).trans_eq A.final
  have eq (a : Fin m) : a.val < prior (slot b) (X.cut i) ↔ a.val < A.cut i :=
    (prior_iff (slots_increasing b) _ a).trans (s.cut i hi a)
  apply le_antisymm
  · by_contra! bad
    exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le (prior_le _ _)⟩).mp bad)
  · by_contra! bad
    exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le high⟩).mpr bad)

theorem plan (s : RowMask A X b) (Z : Plan r) :
    (X.physical Z).onList (slot b) = A.physical Z := by
  simp only [Plan.onList,physical,s.count Z.fit,s.count (Z.bc.trans Z.fit),
    s.count (Z.ab.trans (Z.bc.trans Z.fit))]

theorem carried (s : RowMask A X b) (Z : Plan r) (t : Fin m) :
    slot (move (X.physical Z).perm b) ((A.physical Z).perm t) = (X.physical Z).perm (slot b t) := by
  rw [← s.plan Z,← Plan.rank_action,move_active]

theorem inside (s : RowMask A X b) (i : Fin r) (t : Fin m) :
    slot b t ∈ X.block i ↔ t ∈ A.block i := by
  rw [mem_block,mem_block,← not_lt,s.cut _ i.isLt.le,s.cut _ i.isLt,not_lt]

theorem mass_eq (s : RowMask A X b) (i : Fin r) :
    mass (slot b) (X.block i) = A.amount i.val := by
  rw [block,segment_mass _ (X.mono (Nat.le_succ _) i.isLt),s.count i.isLt,
    s.count i.isLt.le]
  rfl

theorem fixed_image (s : RowMask A X b) (Z : Plan r) (t : Fin m) (lo : t.val < A.cut 0) :
    slot (move (X.physical Z).perm b) t = slot b t := by
  have e := s.carried Z t
  rw [A.earlier Z t lo,X.earlier Z _ ((s.cut 0 (Nat.zero_le r) t).mpr lo)] at e
  exact e

theorem after (s : RowMask A X b) (h : X.Follows Y Z) (a : A.Follows B Z) :
    RowMask B Y (move (X.physical Z).perm b) := by
  constructor
  · intro t ht
    rw [← a.start] at ht
    rw [s.fixed_image Z t ht,s.fixed t ht]
  · intro i hi t
    obtain ⟨u,rfl⟩ := (A.physical Z).perm.surjective t
    rw [s.carried]
    by_cases low : u.val < A.cut 0
    · have e := (s.cut _ (Nat.zero_le r) u).mpr low
      rw [A.earlier Z _ low,X.earlier Z _ e]
      exact iff_of_true (e.trans_le (h.start.le.trans (Y.mono (Nat.zero_le i) hi)))
        (low.trans_le (a.start.le.trans (B.mono (Nat.zero_le i) hi)))
    obtain ⟨j,hj⟩ := A.in_block u (not_lt.mp low)
    exact (Y.in_cut _ _ (h.moves j _ ((s.inside j u).mpr hj)) hi).trans
      (B.in_cut _ _ (a.moves j _ hj) hi).symm

theorem before (s : RowMask A X b) (h : X.Follows Y Z)
    (d : RowMask B Y (move (X.physical Z).perm b)) : A.Follows B Z := by
  constructor
  · have eq (t : Fin m) : t.val < A.cut 0 ↔ t.val < B.cut 0 := by
      rw [← s.cut 0 (Nat.zero_le r),← d.cut 0 (Nat.zero_le r)]
      constructor
      · intro lo
        rw [s.fixed_image Z t ((s.cut 0 (Nat.zero_le r) _).mp lo),← h.start]
        exact lo
      · intro lo
        obtain ⟨u,hu⟩ := (A.physical Z).perm.surjective t
        rw [← hu,s.carried,← h.start] at lo
        have lt : (slot b u).val < X.cut 0 := by
          by_contra! bad
          have high := X.mono (Nat.zero_le Z.a) (Z.ab.trans (Z.bc.trans Z.fit))
          have e := X.earlier Z _ lo
          exact bad.not_gt ((X.physical Z).perm.injective e ▸ lo)
        rw [A.earlier Z u ((s.cut 0 (Nat.zero_le r) u).mp lt)] at hu
        rwa [← hu]
    apply le_antisymm
    · by_contra! bad
      exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le ((A.mono (Nat.zero_le r) le_rfl).trans_eq
        A.final)⟩).mp bad)
    · by_contra! bad
      exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le ((B.mono (Nat.zero_le r) le_rfl).trans_eq
        B.final)⟩).mpr bad)
  · intro i
    rw [← d.mass_eq,← s.mass_eq,h.image]
    exact mass_move _ _ _ _ (s.carried Z) _

end RowMask
end Fourier.Young.Cut.Panel
