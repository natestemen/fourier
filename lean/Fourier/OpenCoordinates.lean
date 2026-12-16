import Fourier.OpenRecover

/-!
# The thin mask is the actual partial matching

In physical positions, keep the common prefix, send each unmatched
row or column to the next old position, and join the two incident
positions of each hit. These four rules characterize the whole mask.
The coordinate formulas bypass intermediate cuts and chronological
placement choices.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Young UnitGrid Young.Cut.Panel Edge EndSpace
variable {g : Geometry} {i j t r q : ℕ} {m k : ℕ}

theorem box_mono (g : Geometry) (b : Young.Cut.Mask m k) (j : ℕ) :
    Monotone (fun i => g.boxCount b i j) := by
  intro i u le
  apply Finset.sum_le_sum
  intro v _
  have h := rowRank_mono g le
  split_ifs <;> omega

theorem box_unit (b : Young.Cut.Mask m k) (colone : g.capacity (col j) = 1) (i : ℕ) :
    g.boxCount b i (j+1) = g.boxCount b i j +
      if wire b (g.rank j) < rowRank g i then 1 else 0 := by
  rw [boxCount,Geometry.rank,colone,Finset.sum_range_succ]
  rfl

theorem strip_unit (b : Young.Cut.Mask m k) (colone : g.capacity (col j) = 1) (i : ℕ) :
    g.stripCount b i (j+1) - g.stripCount b i j =
      if rowRank g i ≤ wire b (g.rank j) ∧ wire b (g.rank j) < rowRank g (i+1)
      then 1 else 0 := by
  rw [stripCount,stripCount,box_unit b colone,box_unit b colone]
  have h : g.boxCount b i j ≤ g.boxCount b (i+1) j := g.box_mono b j (Nat.le_succ _)
  have := rowRank_mono g (Nat.le_succ i)
  split_ifs <;> omega

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q) (thin : ∀ e, g.capacity e ≤ 1)

theorem row_boundary (b : g.Pending q 0) (nz : assignment s x b ≠ 0)
    (hi : i ≤ r) (t : ℕ) (ht : t < g.left.card) :
    wire b t < rowRank g i ↔ t < (inputRows x i).card := by
  have h := future_test s (g.firstSeam r q x) (Nat.zero_le q) hi b
    ((raw_live s x b).mpr nz) t ht
  rwa [Seam.level,firstSeam,transport_shapes,Nat.add_zero] at h

include thin in
theorem hit_slot (b : g.Pending q 0) (nz : assignment s x b ≠ 0)
    (hi : i < r) (hj : j < q) :
    booked x.bits (i,j) = 1 ↔
      g.capacity (row i) = 1 ∧ g.capacity (col j) = 1 ∧
      wire b (g.rank j) = rowRank g i := by
  rw [read_bit s x b nz hi hj]
  have h := thin (col j)
  rcases (show g.capacity (col j) = 0 ∨ g.capacity (col j) = 1 by omega) with e|e
  · have eq (u : ℕ) : g.boxCount b u (j+1) = g.boxCount b u j := by
      simp only [boxCount,Geometry.rank,e,Nat.add_zero]
    simp [stripCount,eq,e]
  rw [strip_unit b e,rowRank]
  have hr := thin (row i)
  rw [e]
  simp only [ite_eq_left_iff,true_and]
  omega
include thin in
theorem old_row_slot (b : g.Pending q 0) (nz : assignment s x b ≠ 0)
    (hi : i < r) (grow : (inputRows x i).card < (inputRows x (i+1)).card) :
    wire b (inputRows x i).card = rowRank g i := by
  have le : (inputRows x (i+1)).card ≤ g.left.card := by
    have h := (g.firstSeam r q x).level_mono (Nat.zero_le q) hi le_rfl
    rwa [Seam.level,Seam.level,firstSeam,transport_shapes,Nat.add_zero,Nat.sub_self,
      Nat.add_zero,x.start] at h
  have ht := grow.trans_le le
  have them := (row_boundary s x b nz hi _ ht).mpr grow
  rw [rowRank] at them
  have low := (row_boundary s x b nz hi.le _ ht).not.mpr (lt_irrefl _)
  have := thin (row i)
  omega

include thin in
theorem old_col_slot (b : g.Pending q 0) (nz : assignment s x b ≠ 0)
    (hj : j < q) (grow : (chain x j).card < (chain x (j+1)).card) :
    wire b (g.rank j) = (chain x j).card := by
  have h := thin (col j)
  have one : g.capacity (col j) = 1 := by
    by_contra nt
    have e : g.capacity (col j) = 0 := by omega
    have eq : g.boxCount b 0 (j+1) = g.boxCount b 0 j := by
      simp only [boxCount,Geometry.rank,e,Nat.add_zero]
    rw [column_count s x b nz (show j+1 ≤ q from hj),column_count s x b nz hj.le] at eq
    omega
  have e := box_unit b one 0
  rw [column_count s x b nz (show j+1 ≤ q from hj),column_count s x b nz hj.le,rowRank] at e
  have bound : wire b (g.rank j) < g.right.card := by
    split at e <;> first | assumption | omega
  have lt := (threshold s x (show j+1 ≤ q from hj) b nz _ bound).mpr
    (show g.rank j < g.rank (j+1) by rw [Geometry.rank,one];omega)
  have lo := (threshold s x hj.le b nz _ bound).not.mpr (lt_irrefl _)
  rw [if_pos bound] at e
  omega
theorem column_cases (hj : j < q) (active : g.capacity (col j) = 1) :
    (chain x j).card < (chain x (j+1)).card ∨ ∃ i < r, booked x.bits (i,j) = 1 := by
  have h : (initial r q)[r+j]? = some (col j) := by
    rw [initial,List.getElem?_append_right (by simp [rows])]
    simp [rows,cols,hj]
  have eq : (chain x (j+1)).card + pending Prod.snd j x.bits = (chain x j).card + 1 := by
    simpa only [chain,Nat.add_assoc,hits,active] using (x.link (r+j) _ h).2
  by_cases step : (chain x j).card < (chain x (j+1)).card
  · exact Or.inl step
  right
  have nz : pending Prod.snd j x.bits ≠ 0 := by omega
  obtain ⟨⟨i,l⟩,mem,ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have m := List.mem_toFinset.mp mem
  rw [dif_pos m] at ne
  split at ne
  · rename_i he
    obtain ⟨rfl,he⟩ := he
    exact ⟨i,(mem_cells.mp m).1,by rw [booked,dif_pos m,if_pos he]⟩
  · contradiction

structure Physical (f : ℕ → ℕ) : Prop where
  prefix_id : ∀ t < (chain x 0).card, f t = t
  row_slot : ∀ i < r, (inputRows x i).card < (inputRows x (i+1)).card →
    f (inputRows x i).card = rowRank g i
  col_slot : ∀ j < q, (chain x j).card < (chain x (j+1)).card →
    f (g.rank j) = (chain x j).card
  incident : ∀ i < r, ∀ j < q, booked x.bits (i,j) = 1 → f (g.rank j) = rowRank g i

include thin in
theorem ticket_physical : Physical x (wire (ticket s x)) := by
  have nz : assignment s x (ticket s x) ≠ 0 := by
    change (data s x).assign (ticket s x) ≠ 0
    rw [assignment_delta s x thin,Pi.single_eq_same]
    exact one_ne_zero
  exact ⟨(assignment_frame s x _ nz).fixed,fun _ hi => old_row_slot s x thin _ nz hi,
    fun _ hj => old_col_slot s x thin _ nz hj,
    fun _ hi _ hj e => ((hit_slot s x thin _ nz hi hj).mp e).2.2⟩

include thin in
theorem Physical.unique {a b : g.Pending q 0} (p : Physical x (wire a))
    (v : Physical x (wire b)) : a = b := by
  apply wire_injective
  funext t
  have prefix_equal (i : ℕ) (hi : i ≤ r) (ht : t < (inputRows x i).card) :
      wire a t = wire b t := by
    induction i with
    | zero => exact (p.prefix_id t ht).trans (v.prefix_id t ht).symm
    | succ i ih =>
      by_cases h : t < (inputRows x i).card
      · exact ih (by omega) h
      have hstep := row_small x thin hi
      have grow : (inputRows x i).card < (inputRows x (i+1)).card := by omega
      rw [show t = (inputRows x i).card by omega,p.row_slot _ hi grow,v.row_slot _ hi grow]
  have total (j : ℕ) (hj : j ≤ q) (ht : t < g.rank j) : wire a t = wire b t := by
    induction j with
    | zero =>
      apply prefix_equal r le_rfl
      rw [row_top];exact ht
    | succ j ih =>
      by_cases lo : t < g.rank j
      · exact ih (by omega) lo
      rw [Geometry.rank] at ht
      have := thin (col j)
      have active : g.capacity (col j) = 1 := by omega
      rw [show t = g.rank j by omega]
      rcases column_cases x hj active with h|⟨i,hi,e⟩
      · rw [p.col_slot _ hj h,v.col_slot _ hj h]
      · rw [p.incident _ hi _ hj e,v.incident _ hi _ hj e]
  rcases lt_or_ge t (g.rank q) with lt|ge
  · exact total _ le_rfl lt
  rw [g.rank_rest (Nat.zero_le q)] at ge
  exact (image_ge (Young.Cut.base a) ge).trans (image_ge (Young.Cut.base b) ge).symm

include thin in
theorem ticket_iff (b : g.Pending q 0) : b = ticket s x ↔ Physical x (wire b) :=
  ⟨fun e => e.symm ▸ ticket_physical s x thin,
    fun h => Physical.unique x thin h (ticket_physical s x thin)⟩

end Inbound
end Fourier.RectangleSchedule.Geometry
