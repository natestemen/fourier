import Fourier.PrimaryTrace

/-!
# Changes in row lengths read the pending-hit table

The increase of an individual run length across one virtual step is
exactly its bit in that column. Summing on either adjacent band gives
the two numbers in the physical pending phase.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Series
open Finset Equiv
variable {m n q i j : ℕ} (X : Series m q) (Y : Series n q)

theorem sum_to (hi : i ≤ q) :
    X.cut i = X.cut 0 + ∑ a ∈ range i, X.amount a := by
  induction i with
  | zero => simp
  | succ i ih =>
    rw [sum_range_succ,← Nat.add_assoc,← ih (by omega)]
    exact X.growth ⟨i,hi⟩

theorem sum_on (lo : i ≤ j) (hi : j ≤ q) :
    X.cut j - X.cut i = ∑ a ∈ Ico i j, X.amount a := by
  rw [X.sum_to hi,X.sum_to (lo.trans hi),← sum_range_add_sum_Ico _ lo,← Nat.add_assoc,
    Nat.add_sub_cancel_left]

theorem follows_of_sizes (Z : Plan q) (eq : n = m)
    (same : ∀ i : Fin q, Y.amount (Z.perm i).val = X.amount i.val) :
    X.Follows Y Z := by
  refine ⟨?_,same⟩
  have a := X.sum_to (le_refl q)
  have b := Y.sum_to (le_refl q)
  rw [← Fin.sum_univ_eq_sum_range,X.final] at a
  rw [← Fin.sum_univ_eq_sum_range,Y.final,← Equiv.sum_comp Z.perm] at b
  simp only [same] at b
  omega

end Fourier.Young.Cut.Panel.Series

namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Young.Cut.Panel Edge Finset
variable {g h : Geometry} {r q j i u : ℕ} {Z : Plan r} {z : List RectangleSchedule.Cell}
  (s : g.Opposite r q) (t : h.Opposite r q) (x : g.Seam r q j) (y : h.Seam r q j)

theorem Seam.next_width (hj : j < q) (hi : i < r) :
    (following s hj x).bands.amount i = x.bands.amount i + booked x.bits (i,j) := by
  let X := g.openSeam r hj x
  have hb : booked x.bits (i,j) = booked X.bits (i,j) := by
    have v : (i,j) ∈ column r j ++ remainingColumns r q (j+1) :=
      List.mem_append_left _ (mem_column.mpr ⟨hi,rfl⟩)
    rw [booked,booked,dif_pos v,dif_pos ((remaining_step r hj).symm ▸ v)]
    rw [show X.bits ⟨(i,j),v⟩ = _ from openSeam_bits x hj _ v]
  have old : X.oldLength i = x.bands.amount i := by
    rw [ColumnStart.oldLength,show X = _ from rfl,x.row_shapes hj];rfl
  rw [Series.amount,Seam.band_cut,Seam.band_cut,Seam.level_next s x hj hi,
    Seam.level_next s x hj hi.le,ColumnStart.count,Nat.add_sub_cancel_left,hb,← old]
  exact X.active_eq hi

theorem Seam.later_hit (hj : j < q) (hi : i < r) (lo : j < u) (up : u < q) :
    booked (following s hj x).bits (i,u) = booked x.bits (i,u) := by
  have b : (i,u) ∈ remainingColumns r q (j+1) :=
    List.mem_flatMap.mpr ⟨u,by simp only [List.mem_range'_1];omega,mem_column.mpr ⟨hi,rfl⟩⟩
  have a := List.mem_append_right (column r j) b
  rw [booked,booked,dif_pos b,dif_pos ((remaining_step r hj).symm ▸ a),
    ← (following_unchanged s hj x).bits ⟨_,b⟩,openSeam_bits]

theorem Seam.band_hits (hj : j < q) {a b : ℕ} (lo : a ≤ b) (hi : b ≤ r) :
    ((following s hj x).bands.cut b - (following s hj x).bands.cut a) -
      (x.bands.cut b - x.bands.cut a) = ∑ i ∈ Ico a b, booked x.bits (i,j) := by
  rw [Series.sum_on _ lo hi,Series.sum_on _ lo hi]
  have e : (∑ i ∈ Ico a b, (following s hj x).bands.amount i) =
      ∑ i ∈ Ico a b, (x.bands.amount i + booked x.bits (i,j)) :=
    sum_congr rfl fun i h => x.next_width s hj ((mem_Ico.mp h).2.trans_le hi)
  rw [e,sum_add_distrib,Nat.add_sub_cancel_left]

def pairHits (Z : Plan r) (v : BitTable z) (j : ℕ) :=
  (∑ i ∈ Ico Z.a Z.b, booked v (i,j)) * ∑ i ∈ Ico Z.b Z.c, booked v (i,j)

theorem Seam.pair_hits (Z : Plan r) (hj : j < q) :
    crosses (x.bands.physical Z) ((following s hj x).bands.physical Z) = pairHits Z x.bits j :=
  congrArg₂ (· * ·) (x.band_hits s hj Z.ab (Z.bc.trans Z.fit)) (x.band_hits s hj Z.bc Z.fit)

theorem Exchanged.test_widths (e : Exchanged g h Z q) (hj : j < q)
    (next : (following s hj x).bands.Follows (following t hj y).bands Z) :
    x.bands.Follows y.bands Z ↔
      ∀ i : Fin r, booked y.bits ((Z.perm i).val,j) = booked x.bits (i.val,j) := by
  have step (i : Fin r) := next.lengths i
  simp only [Seam.next_width s x hj (Fin.isLt _),Seam.next_width t y hj (Fin.isLt _)] at step
  constructor
  · intro h i
    have := h.lengths i
    specialize step i
    omega
  · intro bits
    apply Series.follows_of_sizes _ _ _ (e.ranks _ hj.le)
    intro i
    have := bits i
    specialize step i
    omega

end Fourier.RectangleSchedule.Geometry
