import Fourier.PrimaryRowMask
import Fourier.PrimaryTail

/-!
# Exact one-column weights from the order of the pending images

For horizontal rows a hit contributes the inverse square root of the
row length, independent of its position. The sole sign is that of
the permutation of this column's pending names. Both factors are
readable before expanding either tableau.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel
open RectangleSchedule.Geometry.ColumnStart
variable {m k r : ℕ}

def starScore (a b : ℕ) : ℝ := if a = b then 1 else (Real.sqrt (b : ℝ))⁻¹

def rowScore (A : Series m r) (X : Series (m+k) r) :=
  ∏ i : Fin r, starScore (A.amount i.val) (X.amount i.val)

structure Scored (A : Series m r) (X : Series (m+k) r) (f : Mask m k → ℂ) : Prop where
  support : ∀ b, f b ≠ 0 ↔ RowMask A X b
  value : ∀ b, f b ≠ 0 → ∃ p : GroupN k,
    StrictMono (fun i => tailSlots b (p⁻¹ i)) ∧
    f b = ((rowScore A X * (Strip.Orientation.vertical.character p /
      Real.sqrt (k.factorial : ℝ)) : ℝ) : ℂ)

end Fourier.Young.Cut.Panel

namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Young.Cut Young.Cut.Panel Young.SignedInduction DiagramWindow InputStrip Edge Strip
variable {g : Geometry} {i j q r m n k : ℕ} (s : g.Opposite r q) (hj : j < q)
    (pos : ∀ i < r, g.sign (row i) = .horizontal) (neg : g.sign (col j) = .vertical)

namespace ColumnStart
variable (x : g.ColumnStart r q j)

private theorem weight_eq {a b : ℕ} (p : Placement a b) :
    p.weight .horizontal = starScore a b := by
  cases p <;> simp [Placement.weight,starScore,Orientation.phase]

include pos in
theorem draw_score (hi : i ≤ r) (z : (x.stage s hj i hi).Index) :
    x.draw s hj i hi z = ∏ t ∈ Finset.range i, starScore (x.oldLength t) (x.active t) := by
  induction i with
  | zero => simp [draw]
  | succ i ih =>
    let u : (x.stage s hj i (Nat.le_of_lt hi)).Index × Placement (x.oldLength i) (x.active i) := z
    change u.2.weight (g.sign (row i)) * x.draw s hj i (Nat.le_of_lt hi) u.1 = _
    rw [pos i hi,weight_eq,ih,Finset.prod_range_succ,mul_comm]

end ColumnStart

private theorem rebase_wire (e : m = n) (f : Mask m k → ℂ) (b : Mask n k) :
    ∃ a, rebase e f b = f a ∧ wire b = wire a ∧
      ∀ i, (ColumnStart.tailSlots b i).val = (ColumnStart.tailSlots a i).val := by
  subst n;exact ⟨b,rfl,rfl,fun _ => rfl⟩

variable (x : g.Seam r q j)

theorem first_pattern (b : g.Slots j) :
    firstMask s hj x b ≠ 0 ↔ RowMask x.bands (following s hj x).bands b := by
  let u := g.openSeam r hj x
  obtain ⟨a,hb,e,_⟩ := rebase_wire (u.rank_eq hj) (u.assignment s hj) b
  have size := u.rank_eq hj
  have old (i : ℕ) : (u.old i).card = x.bands.cut i := by
    rw [show u = _ from rfl,x.row_shapes hj];rfl
  have new (i : ℕ) (hi : i ≤ r) : u.count i = (following s hj x).bands.cut i :=
    (x.level_next s hj hi).symm
  change rebase _ _ b ≠ 0 ↔ _
  rw [hb,u.assignment_pattern s hj a]
  constructor
  · intro p
    refine ⟨fun t ht => ?_,fun i hi t => ?_⟩
    · rw [← wire_slot,e,p.fixed _ (ht.trans_eq (old 0).symm)]
    · erw [← wire_slot,e,← new _ hi,← old i]
      exact p.cut i hi _ (t.isLt.trans_eq size.symm)
  · intro p
    refine ⟨?_,fun _ _ h lt => ColumnStart.wire_increasing a h lt,?_⟩
    · intro t ht
      let i : Fin (g.rank j) := ⟨t,ht.trans_le ((u.old_le le_rfl).trans_eq size)⟩
      exact (congrFun e t).symm.trans ((wire_slot b i).trans (p.fixed i (ht.trans_eq (old 0))))
    · intro i hi t ht
      let v : Fin (g.rank j) := ⟨t,ht.trans_eq size⟩
      rw [new _ hi,old i,← e]
      exact (congrArg (· < _) (wire_slot b v)).to_iff.trans (p.cut i hi v)

include pos neg in
theorem first_scored : Scored x.bands (following s hj x).bands (firstMask s hj x) := by
  refine ⟨first_pattern s hj x,?_⟩
  let u := g.openSeam r hj x
  have eq : rowScore x.bands (following s hj x).bands =
      ∏ i ∈ Finset.range r, starScore (u.oldLength i) (u.active i) := by
    rw [rowScore,← Fin.prod_univ_eq_prod_range]
    apply Finset.prod_congr rfl
    intro i _
    have new : (following s hj x).bands.amount i.val = u.active i.val := by
      rw [Series.amount,Seam.band_cut,Seam.band_cut,Seam.level_next s x hj i.isLt,
        Seam.level_next s x hj i.isLt.le,ColumnStart.count,Nat.add_sub_cancel_left]
    erw [new,ColumnStart.oldLength,show u = _ from rfl,x.row_shapes hj]
    rfl
  intro b nz
  obtain ⟨a,hb,_,e⟩ := rebase_wire (u.rank_eq hj) (u.assignment s hj) b
  have ea : firstMask s hj x b = u.assignment s hj a := hb
  rw [ea] at nz ⊢
  obtain ⟨z,rfl,_⟩ := (u.assignment_iff s hj a).mp nz
  refine ⟨z.2,?_,?_⟩
  · intro i l il
    rw [Fin.lt_def,e,e]
    exact u.tail_sorted s hj z il
  · rw [u.assignment_record,ColumnStart.weight,neg,ColumnStart.draw_score s hj pos,eq]

end Fourier.RectangleSchedule.Geometry
