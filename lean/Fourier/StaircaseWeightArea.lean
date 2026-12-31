import Fourier.StaircaseWeightBands

/-!
# Counting the two triangular regions on actual shapes

A horizontal run is a nonempty row of a dyadic band and a vertical run
is a nonempty column. We count the finite sets of their pairs using the
actual lengths of the first row and first column of each band. This
bounds all events even if a large fraction of the bands are empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading Finset

variable {n m : ℕ} (X : Shape n) (Y : Shape m)

def rows (j : ℕ) := (Reading.block X j).colLen 0
def cols (j : ℕ) := (Reading.block X j).rowLen 0

theorem row_nonempty {j i : ℕ} : i < rows X j ↔ 0 < (Reading.block X j).rowLen i := by
  rw [rows, ← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]

theorem col_nonempty {j i : ℕ} : i < cols X j ↔ 0 < (Reading.block X j).colLen i := by
  rw [cols, ← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]

theorem rows_le (j : ℕ) : rows X j ≤ 2^j := by
  by_contra! h
  have cell : (2^j,0) ∈ Reading.block X j := YoungDiagram.mem_iff_lt_colLen.mpr h
  exact (lt_irrefl _ ((in_slice .horizontal (first j) (width j)).mp cell).1)

theorem cols_eq (j : ℕ) : cols X j = length .horizontal X.val (first j) :=
  slice_length .horizontal (first j) (width j) X.val
    (i := 0) (by unfold width; positivity)

theorem row_sum (t : ℕ) : (∑ j ∈ range t, rows X j) < 2^t := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [sum_range_succ,pow_succ]
    have := rows_le X t
    omega

private theorem slice_charge (a k : ℕ) :
    offset .horizontal X.val a + k * length .horizontal X.val (a+k-1) ≤
      offset .horizontal X.val (a+k) := by
  have aux (b : ℕ) (hb : a+b ≤ a+k) :
      offset .horizontal X.val a + b * length .horizontal X.val (a+k-1) ≤
        offset .horizontal X.val (a+b) := by
    induction b with
    | zero => simp
    | succ b ih =>
      rw [Nat.succ_mul,← add_assoc,← Nat.add_assoc,offset_next]
      exact Nat.add_le_add (ih (by omega)) (length_anti _ _ (by omega))
  exact aux k le_rfl

private theorem col_sum_step (t : ℕ) :
    (∑ j ∈ range (t+1), 2^j * cols X j) ≤ 2 * offset .horizontal X.val (2^t) := by
  induction t with
  | zero =>
    rw [sum_range_one,cols_eq,first,pow_zero,one_mul,Nat.sub_self]
    rw [show 1 = 0+1 by rfl,offset_next]
    omega
  | succ t ih =>
    rw [sum_range_succ,cols_eq,first,pow_succ,show 2^t * 2 = 2^t + 2^t by omega,add_mul]
    have h := slice_charge X (2^t) (2^t)
    omega

/-- The shorter plateau of rows preceding each band pays twice its width. -/
theorem col_sum (t : ℕ) : (∑ j ∈ range t, 2^j * cols X j) ≤ 2 * n := by
  cases t with
  | zero => simp
  | succ t =>
    exact (col_sum_step X t).trans
      (Nat.mul_le_mul_left _ ((offset_le .horizontal X.val _).trans_eq X.property))

/-- A pair is named by the column band, row band, and the two run numbers. -/
abbrev Crossing := Σ _k : ℕ, Σ _j : ℕ, ℕ × ℕ

def region (t δ : ℕ) : Finset Crossing :=
  (range t).sigma fun k => (range (k+δ)).sigma fun j =>
    range (rows X j) ×ˢ range (cols Y k)

theorem in_region {t δ k j a b : ℕ} :
    (⟨k,j,a,b⟩ : Crossing) ∈ region X Y t δ ↔
      k < t ∧ j < k+δ ∧ a < rows X j ∧ b < cols Y k := by
  simp [region]

private theorem region_card (t δ : ℕ) :
    (region X Y t δ).card ≤ 2^δ * (2*m) := by
  simp only [region,card_sigma,card_product,card_range]
  apply le_trans _ (Nat.mul_le_mul_left (2^δ) (col_sum Y t))
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k _
  rw [← Finset.sum_mul,← mul_assoc,← pow_add,Nat.add_comm δ]
  exact Nat.mul_le_mul_right _ (row_sum X (k+δ)).le

/-- The strict region has the smaller coefficient. It is listed second. -/
def crossings (t : ℕ) := (region X Y t 1).disjSum (region Y X t 0)

theorem crossing_count (t : ℕ) : (crossings X Y t).card ≤ 4*m + 2*n := by
  rw [crossings,Finset.card_disjSum]
  have h := region_card X Y t 1
  have h' := region_card Y X t 0
  omega

end Fourier.Staircase.Bands
