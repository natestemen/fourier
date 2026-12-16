import Fourier.OpenLaneTrace

/-!
# Addresses in the original product of signed permutations

After the unmatched names in a run come its hits in increasing
opposite-run order. Their indices are prefix sums of the matching
bits. They can be read without constructing any intermediate mask.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

def rowLabel (i j : ℕ) := (rowRuns x).amount i +
  ∑ t ∈ Finset.range j, booked x.bits (i,t)

def colLabel (i j : ℕ) := old x j + ∑ t ∈ Finset.range i, booked x.bits (t,j)

theorem row_next (i j : ℕ) : rowLabel x i (j+1) = rowLabel x i j + booked x.bits (i,j) := by
  rw [rowLabel,rowLabel,Finset.sum_range_succ,Nat.add_assoc]

theorem col_next (i j : ℕ) : colLabel x (i+1) j = colLabel x i j + booked x.bits (i,j) := by
  rw [colLabel,colLabel,Finset.sum_range_succ,Nat.add_assoc]

theorem booking (i j : ℕ) : booked x.bits (i,j) ≤ 1 := by
  unfold booked
  split_ifs <;> simp

theorem strip_prefix (g : Geometry) (b : Young.Cut.Mask m k) (i j : ℕ) :
    g.stripCount b i j = ∑ t ∈ Finset.range (g.rank j),
      if rowRank g i ≤ wire b t ∧ wire b t < rowRank g (i+1) then 1 else 0 := by
  rw [stripCount,Nat.sub_eq_iff_eq_add (g.box_mono b j (Nat.le_succ i))]
  simp only [boxCount,← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun t _ => ?_
  have h := rowRank_mono g (Nat.le_succ i)
  simp only [Nat.succ_eq_add_one] at h ⊢
  split_ifs <;> omega

theorem row_index (b : Live s x) (hi : i < r) (hj : j ≤ q) :
    g.stripCount b.val i j = rowLabel x i j := by
  induction j with
  | zero =>
    rw [stripCount,row_count s x _ b.property hi,row_count s x _ b.property hi.le]
    simp only [rowLabel,Finset.range_zero,Finset.sum_empty,Nat.add_zero]
    rfl
  | succ j ih =>
    have le : g.stripCount b.val i j ≤ g.stripCount b.val i (j+1) := by
      rw [strip_prefix,strip_prefix]
      exact Finset.sum_le_sum_of_subset (Finset.range_mono (g.rank_mono (Nat.le_succ j)))
    rw [row_next,← ih (by omega),read_bit s x _ b.property hi hj,Nat.add_sub_of_le le]

theorem col_index (b : Live s x) (hi : i ≤ r) (hj : j < q) :
    g.entered b.val i j = colLabel x i j := by
  induction i with
  | zero =>
    rw [entered,column_count s x _ b.property hj,column_count s x _ b.property hj.le]
    simp [colLabel,old]
  | succ i ih =>
    have a := g.box_mono b.val j (Nat.le_succ i)
    have c := g.box_mono b.val (j+1) (Nat.le_succ i)
    have d : g.boxCount b.val i j ≤ g.boxCount b.val i (j+1) :=
      Finset.sum_le_sum_of_subset (Finset.range_mono (g.rank_mono (Nat.le_succ j)))
    have one := row_index s x b hi hj.le
    have two := row_index s x b hi (show j+1 ≤ q from hj)
    rw [row_next] at two
    rw [col_next,← ih (by omega)]
    unfold stripCount at one two
    unfold entered
    simp only [Nat.succ_eq_add_one] at a c one two d ⊢
    omega

include s x in
theorem terminal_rank : rowRank g r = g.rank q := by
  have e : rectangle s (Pi.single x 1) ≠ 0 := by
    intro h
    have eq := (rectangle s).injective (h.trans (map_zero _).symm)
    exact one_ne_zero (by simpa using congrFun eq x : (1:ℂ) = 0)
  obtain ⟨u,_⟩ := Function.ne_iff.mp e
  exact (Slice.balance (g := g) (r := r) (q := q) u).symm

theorem full_column (b : Live s x) (hj : j < q) : colLabel x r j = g.capacity (col j) := by
  have e (u : ℕ) (hu : u ≤ q) : g.boxCount b.val r u = g.rank u := by
    have h (t : ℕ) (ht : t ∈ Finset.range (g.rank u)) : wire b.val t < rowRank g r := by
      rw [terminal_rank s x,g.rank_rest (Nat.zero_le q)]
      exact image_lt _ (((Finset.mem_range.mp ht).trans_le (g.rank_mono hu)).trans_eq
        (g.rank_rest (Nat.zero_le q)))
    rw [boxCount,Finset.sum_congr rfl (fun t ht => if_pos (h t ht))]
    simp
  rw [← col_index s x b le_rfl hj,entered,e _ hj,e _ hj.le,Geometry.rank,Nat.add_sub_cancel_left]

theorem hit_address (b : Live s x) (hj : j < q) {a : ℕ}
    (lo : old x j ≤ a) (hi : a < g.capacity (col j)) :
    ∃ i < r, booked x.bits (i,j) = 1 ∧ colLabel x i j = a := by
  rw [← full_column s x b hj] at hi
  suffices ∀ p ≤ r, a < colLabel x p j →
      ∃ i < r, booked x.bits (i,j) = 1 ∧ colLabel x i j = a from this r le_rfl hi
  intro p
  induction p with
  | zero => simp [colLabel,lo.not_gt]
  | succ p ih =>
    intro h up
    by_cases before : a < colLabel x p j
    · exact ih (by omega) before
    rw [col_next] at up
    have t := booking x p j
    exact ⟨p,h,by omega,by omega⟩

end Fourier.RectangleSchedule.Geometry.Inbound
