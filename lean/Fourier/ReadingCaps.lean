import Fourier.ReadingChunk
import Fourier.Layout

/-!
# Actual dyadic run capacities

The horizontal and vertical caps hold for every slab of the chosen
chunk tableau. At the packing scale every indivisible line uses at most
half of the slab budget. Band pairs in increasing order have at most
one chunk's worth of intersections before the slab factors.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Finset
variable {n w b i j k : ℕ} {D : YoungDiagram}

theorem length_anti (s : Orientation) (D : YoungDiagram) : Antitone (length s D) := by
  cases s
  · exact fun a b h => YoungDiagram.colLen_anti D a b h
  · exact fun a b h => YoungDiagram.rowLen_anti D a b h

theorem length_bound (s : Orientation) (D : YoungDiagram) (i : ℕ) :
    (i+1) * length s D i ≤ D.card := by
  have aux (j : ℕ) (hj : j ≤ i+1) : j * length s D i ≤ offset s D j := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [offset_next,Nat.succ_mul]
      exact Nat.add_le_add (ih (by omega)) (length_anti s D (by omega))
  exact (aux _ le_rfl).trans (offset_le _ _ _)

theorem line_bound (s : Orientation) {a : Cell} (ha : a ∈ D) :
    line s a < D.card := by
  have le : withinLine s a < length s D (line s a) := (mem s).mp (by rwa [cell_eta])
  exact Nat.lt_of_succ_le ((Nat.le_mul_of_pos_right _ (by omega : 0 < length s D (line s a))).trans
    (length_bound s D _))

theorem final_offset (s : Orientation) (h : D.card ≤ i) : offset s D i = D.card :=
  congrArg Finset.card (filter_true_of_mem fun _ ha => (line_bound s ha).trans_le h)

theorem band_end (A : Shape n) (bound : n ≤ w) (stop : w < 2^j) :
    offset .horizontal A.val (first j) = n := by
  rw [final_offset _ (by unfold first; rw [A.property]; omega),A.property]

theorem slice_le (s : Orientation) (lo h : ℕ) (D : YoungDiagram) :
    (slice s lo h D).card ≤ D.card := card_le_card (filter_subset _ _)

def H (j : ℕ) := width j
def V (w j : ℕ) := w / width j
def direction (w j : ℕ) : Orientation :=
  if H j ≤ V w j then .vertical else .horizontal

theorem intersections (w : ℕ) (ord : j ≤ k) : H j * V w k ≤ w := by
  have h : H j ≤ H k := Nat.pow_le_pow_right (by decide : 0 < 2) ord
  exact (Nat.mul_le_mul_right _ h).trans (Nat.mul_div_le _ _)

variable (A : Shape n) (bound : n ≤ w)

include bound in
theorem inside_block {a : Cell} (e : a ∈ block A j) : a.1 < H j ∧ a.2 < V w j := by
  obtain ⟨h,f⟩ := (in_slice .horizontal (first j) (width j)).mp e
  have hmem : (a.1 + first j, a.2) ∈ A.val := f
  have row := YoungDiagram.mem_iff_lt_rowLen.mp hmem
  have sz : (a.1 + first j + 1) * A.val.rowLen (a.1 + first j) ≤ w :=
    (length_bound .horizontal A.val _).trans (A.property.trans_le bound)
  have pos : 0 < width j := by unfold width; positivity
  refine ⟨h,lt_of_lt_of_le row ((Nat.le_div_iff_mul_le pos).mpr ?_)⟩
  rw [Nat.mul_comm]
  exact (Nat.mul_le_mul_right _ (by unfold first width at *;omega)).trans sz

include bound in
theorem slab_caps (c : Orientation) (lo h : ℕ) {a : Cell}
    (e : a ∈ slice c lo h (block A j)) : a.1 < H j ∧ a.2 < V w j :=
  inside_block A bound (mem_filter.mp e).1

include bound in
theorem harmonic (c d : Orientation) (lo h i : ℕ) :
    length d (slice c lo h (block A j)) i ≤ w / (i+1) := by
  rw [Nat.le_div_iff_mul_le (by omega),mul_comm]
  exact (length_bound _ _ _).trans ((slice_le _ _ _ _).trans
    ((slice_le .horizontal (first j) (width j) A.val).trans (A.property.trans_le bound)))

include bound in
theorem item (j i : ℕ) :
    length (direction w j) (block A j) i ^ 2 ≤ w := by
  have cap := intersections w (j := j) le_rfl
  unfold direction
  split
  next small =>
    have hl : length .vertical (block A j) i ≤ H j := by
      by_contra! e
      exact (Nat.lt_irrefl _ (inside_block A bound ((mem .vertical).mpr e)).1)
    rw [pow_two]
    exact (Nat.mul_le_mul hl (hl.trans small)).trans cap
  next large =>
    have hl : length .horizontal (block A j) i ≤ V w j := by
      by_contra! e
      exact Nat.lt_irrefl _ (inside_block A bound ((mem .horizontal).mpr e)).2
    rw [pow_two]
    exact (Nat.mul_le_mul (hl.trans (le_of_not_ge large)) hl).trans cap

theorem half_item (sch : Layout.Schedule b) (fit : n ≤ Layout.w b) (j i : ℕ) :
    2 * length (direction (Layout.w b) j) (block A j) i ≤ Layout.u b := by
  have hi := item A fit j i
  have cap := sch.pack
  nlinarith

end Fourier.Contents.Reading
