import Fourier.PrimaryStageShape
import Fourier.MaskPositions

/-!
# Necessary and sufficient tests for the one-column matching support

A mask is present exactly when its active slots satisfy the old-prefix
and row-cut tests. The inactive names can be restored by a permutation
within this column, with no condition on their internal order.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.Cut Young.SignedInduction DiagramWindow InputStrip Edge
variable {g : Geometry} {i j q r : ℕ}
    (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

theorem stage_fixed (hi : i ≤ r) (z : (x.stage s hj i hi).Index) {t : ℕ}
    (ht : t < (x.old 0).card) : image ((x.stage s hj i hi).perm z) t = t := by
  induction i with
  | zero => change image (1 : GroupN x.live.card) t = _;rw [image_id];rfl
  | succ i ih =>
    let u : (x.stage s hj i (Nat.le_of_lt hi)).Index × Placement (x.oldLength i) (x.active i) := z
    change image (Placement.run (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi)
      ((x.stage s hj i (Nat.le_of_lt hi)).perm u.1) u.2) t = _
    rw [run_prior _ _ _ _ (ht.trans_le (x.old_le (Nat.le_of_lt hi)))]
    exact ih _ _

theorem wire_increasing {m k : ℕ} (b : Mask m k) {a t : ℕ} (lt : a < t) (ht : t < m) :
    wire b a < wire b t := by
  let i : Fin m := ⟨a,lt.trans ht⟩
  let j : Fin m := ⟨t,ht⟩
  exact (wire_slot b i).trans_lt ((Fin.lt_def.mp (slots_increasing b (show i < j from lt))).trans_eq
    (wire_slot b j).symm)

theorem assignment_pattern (b : Mask (x.old r).card (g.capacity (col j))) :
    x.assignment s hj b ≠ 0 ↔ x.Pattern r (wire b) := by
  constructor
  · intro nz
    refine ⟨?_,fun _ _ lt ht => wire_increasing b lt ht,
      fun _ hi => x.assignment_test s hj b nz hi⟩
    intro t ht
    obtain ⟨z,rfl,_⟩ := (x.assignment_iff s hj b).mp nz
    rw [x.record_old s hj z t (ht.trans_le (x.old_le le_rfl))]
    exact x.stage_fixed s hj _ _ ht
  · intro h
    obtain ⟨z,hz⟩ := x.stage_recover s hj le_rfl (wire b) h
    let stage := x.stage s hj r le_rfl
    let a := readMask (x.length_eq s hj) (stage.perm z)
    have e : slot a = slot b := by
      funext i
      apply Fin.ext
      rw [← wire_slot,← wire_slot]
      change image (base (readMask (x.length_eq s hj) (stage.perm z))) i.val = _
      rw [base_readMask _ _ (stage.sorted z),image_recast]
      exact hz _ i.isLt
    obtain ⟨p,hp⟩ := (same_slots a b).mp e
    exact (x.assignment_iff s hj b).mpr ⟨(z,p),hp,fun t ht =>
      x.record_injective s hj (ht.trans hp.symm)⟩

end Fourier.RectangleSchedule.Geometry.ColumnStart
