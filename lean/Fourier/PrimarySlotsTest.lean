import Fourier.PrimaryShuffle
import Fourier.OpenDraw

/-!
# Exact row thresholds of a live column

A one-star placement inserts all old row names in their own row
interval. Thus a row-boundary test after the insertion is the same
test at the previous seam. Renaming the pending slots does not
affect this statement.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.SignedInduction DiagramWindow InputStrip
variable {m n M k h t : ℕ}

theorem run_prior (start : m ≤ n) (len : M = m+k) (p : GroupN n) (u : Placement k h)
    (lo : t < m) : image (Placement.run start len p u) t = image p t := by
  let a : Fin n := ⟨t,lo.trans_le start⟩
  have h₀ : a.val < (Placement.flow start len u).r 0 := by
    simpa [a,Placement.flow] using lo
  exact (image_at _ (a.castAdd h)).trans
    ((congrArg Fin.val ((Placement.flow start len u).perm_prefix p a h₀ h le_rfl)).trans
      (image_at p a).symm)

theorem run_added (start : m ≤ n) (len : M = m+k) (p : GroupN n) (u : Placement k h)
    (lo : m ≤ t) (hi : t < M) :
    n ≤ image (Placement.run start len p u) t := by
  have := Placement.fits start len u
  let a : Fin k := ⟨t-m,by omega⟩
  let b : Fin (n+h) := ⟨t,by omega⟩
  have hb := Placement.old_image start len p u a b (by dsimp [a,b];omega)
  exact (Nat.le_add_right n (u.slot a).val).trans_eq
    ((image_at _ b).trans (congrArg Fin.val hb)).symm

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.Cut Young.SignedInduction DiagramWindow InputStrip Edge
variable {g : Geometry} {i j q r : ℕ}
    (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

theorem old_mono {l : ℕ} (lo : l ≤ i) (hi : i ≤ r) :
    (x.old l).card ≤ (x.old i).card := by
  induction i, lo using Nat.le_induction with
  | base => exact le_rfl
  | succ i _ ih => rw [x.oldLen hi]; exact (ih (by omega)).trans (Nat.le_add_right _ _)

theorem stage_test (hi : i ≤ r) (z : (x.stage s hj i hi).Index) (l : ℕ) (hl : l ≤ i)
    (t : ℕ) (ht : t < (x.old i).card) :
    image ((x.stage s hj i hi).perm z) t < x.count l ↔ t < (x.old l).card := by
  induction i with
  | zero =>
    obtain rfl := Nat.eq_zero_of_le_zero hl
    exact iff_of_true (image_lt _ (ht.trans_le (x.fit hj hi))) ht
  | succ i ih =>
    rcases hl.eq_or_lt with e|h
    · subst l
      exact iff_of_true (image_lt _ (ht.trans_le (x.fit hj hi))) ht
    let u : (x.stage s hj i (Nat.le_of_lt hi)).Index × Placement (x.oldLength i) (x.active i) := z
    change image (Placement.run (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi)
      ((x.stage s hj i (Nat.le_of_lt hi)).perm u.1) u.2) t < x.count l ↔ _
    by_cases earlier : t < (x.old i).card
    · rw [run_prior _ _ _ _ earlier]
      exact ih _ _ (by omega) earlier
    · have low : (x.old l).card ≤ (x.old i).card := x.old_mono (by omega) (by omega)
      have high : x.count l ≤ x.count i := x.count_mono (by omega)
      exact iff_of_false (not_lt.mpr (high.trans (run_added _ _ _ _ (not_lt.mp earlier) ht)))
        (by omega)

theorem record_old (z : x.Choices s hj) (t : ℕ) (ht : t < (x.old r).card) :
    wire (x.record s hj z) t = image ((x.stage s hj r le_rfl).perm z.1) t := by
  have eq : image ((tailBand (x.old r).card (g.capacity (col j))).embed z.2) t = t :=
    (image_at _ ((⟨t,ht⟩ : Fin (x.old r).card).castAdd _)).trans
      (congrArg Fin.val (tail_fixed z.2 _))
  rw [record,wire_rename _ (tail_fixed _),Function.comp_apply,eq,wire,
    base_readMask _ _ ((x.stage s hj r le_rfl).sorted z.1),image_recast]

theorem assignment_test (b : Mask (x.old r).card (g.capacity (col j)))
    (nz : x.assignment s hj b ≠ 0) (hi : i ≤ r) (t : ℕ) (ht : t < (x.old r).card) :
    wire b t < x.count i ↔ t < (x.old i).card := by
  obtain ⟨z,rfl,_⟩ := (x.assignment_iff s hj b).mp nz
  rw [record_old x s hj z t ht]
  exact x.stage_test s hj _ _ _ hi t ht

end Fourier.RectangleSchedule.Geometry.ColumnStart
