import Fourier.ColumnAssignment

/-!
# Public ranks and mask amplitudes at a seam

The rank at the apex depends only on completed column lengths. Matching
bits fix the sizes of all other diagrams on the seam as well. Thus the
physical assignment of the next column is common to every superposed
diagram with those bits.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry

open Edge DiagramWindow Young
variable {m n i j r q : ℕ} {g : Geometry} {cs : List RectangleSchedule.Cell} {a : Frontier}

def rank (g : Geometry) : ℕ → ℕ
  | 0 => g.left.card
  | j+1 => rank g j + g.capacity (col j)

def rest (g : Geometry) (q j : ℕ) : ℕ := g.rank q - g.rank j

theorem rank_mono (g : Geometry) : Monotone g.rank :=
  monotone_nat_of_le_succ fun i => by rw [rank]; exact Nat.le_add_right _ _

theorem rank_rest (g : Geometry) (hj : j ≤ q) :
    g.rank q = g.rank j + g.rest q j :=
  (Nat.add_sub_of_le (g.rank_mono hj)).symm

theorem rest_step (g : Geometry) (hj : j < q) :
    g.rest q j = g.capacity (col j) + g.rest q (j+1) := by
  have h := g.rank_rest (j := j+1) hj
  rw [rank] at h
  have := g.rank_rest hj.le
  omega

@[simp] theorem rest_end (g : Geometry) (q : ℕ) : g.rest q q = 0 := Nat.sub_self _

theorem Cut.same_card {x y : g.Cut a cs} (eq : x.bits = y.bits) (i : ℕ) :
    (x.shape i).card = (y.shape i).card := by
  induction i with
  | zero => rw [x.start,y.start]
  | succ i ih =>
    by_cases hi : i < a.length
    · have he := List.getElem?_eq_getElem hi
      have hx := x.link _ _ he
      have hy := y.link _ _ he
      rw [eq] at hx
      generalize a[i] = edge at hx hy
      cases edge <;> simp only [Link] at hx hy <;> omega
    · rw [x.finish _ (by omega),y.finish _ (by omega)]

private theorem earlier (hi : i < j) (r q : ℕ) : (seam r q j)[i]? = some (col i) := by
  rw [seam,List.getElem?_append_left (by simp [cols,rows];omega),
    List.getElem?_append_left (by simp [cols,hi])]
  simp [cols,hi]

private theorem none_left (hi : i < j) (T : BitTable (remainingColumns r q j)) :
    pending Prod.snd i T = 0 := by
  unfold pending
  apply Finset.sum_eq_zero
  intro t ht
  obtain ⟨k,hk,h⟩ := List.mem_flatMap.mp (List.mem_toFinset.mp ht)
  have ne : t.2 ≠ i := by
    rw [(mem_column.mp h).2]
    simp only [List.mem_range'_1] at hk
    omega
  simp [ne]

theorem Seam.completed (x : g.Seam r q j) (hi : i < j) :
    Young.StripSeed.Valid (g.sign (col i)) (x.shape i) (x.shape (i+1)) ∧
      (x.shape (i+1)).card = (x.shape i).card + g.capacity (col i) := by
  simpa only [Link,hits,none_left hi,Nat.add_zero] using x.link _ _ (earlier hi r q)

theorem Seam.rank_at (x : g.Seam r q j) (hi : i ≤ j) : (x.shape i).card = g.rank i := by
  induction i with
  | zero => rw [x.start,rank]
  | succ i ih => rw [(x.completed hi).2,rank,ih (by omega)]

theorem Seam.rank_eq (x : g.Seam r q j) : (x.shape j).card = g.rank j := x.rank_at le_rfl

namespace ColumnStart
variable (x : g.ColumnStart r q j) (signs : g.Opposite r q) (hj : j < q)

include hj in
theorem rank_eq : (x.old r).card = g.rank j := by
  obtain ⟨u,rfl⟩ := (g.openSeam r hj).surjective x
  rw [old,openSeam_shape,Nat.sub_self,Nat.zero_add,u.rank_eq]

include signs hj in
theorem count_eq : x.count r = g.rank (j+1) := by
  rw [x.length_eq signs hj,x.rank_eq hj,rank]

variable {x} {z : g.ColumnStart r q j}

theorem old_card (eq : x.bits = z.bits) (i : ℕ) : (x.old i).card = (z.old i).card :=
  Cut.same_card eq _

theorem active_congr (eq : x.bits = z.bits) (i : ℕ) : x.active i = z.active i := by
  simp only [active,width,Cut.same_card eq,eq]

theorem count_congr (eq : x.bits = z.bits) (i : ℕ) : x.count i = z.count i := by
  induction i with
  | zero => exact Cut.same_card eq _
  | succ i ih => rw [count,count,ih,active_congr eq]

theorem history_congr (eq : x.bits = z.bits) (hi : i ≤ r) :
    HEq (x.history hj i hi) (z.history hj i hi) := by
  induction i with
  | zero =>
    have h : x.live.card = z.live.card := Cut.same_card eq _
    exact (show ∀ a b : ℕ, a = b → HEq (show Law a from fun F => F 1)
      (show Law b from fun F => F 1) from by rintro _ _ rfl; rfl) _ _ h
  | succ i ih =>
    rw [history,history]
    exact Law.push_congr (old_card eq i) (count_congr eq i) (old_card eq (i+1))
      (active_congr eq i) (ih (by omega))

theorem assignment_congr (eq : x.bits = z.bits) :
    HEq (x.assignment signs hj) (z.assignment signs hj) :=
  Law.mask_congr (old_card eq r) (history_congr hj eq (le_refl r))

end ColumnStart


theorem openSeam_bits_eq {x y : g.Seam r q j} (hj : j < q) (h : x.bits = y.bits) :
    (g.openSeam r hj x).bits = (g.openSeam r hj y).bits := by
  funext u
  rw [openSeam_bits,openSeam_bits,h]

abbrev rebase {k : ℕ} (e : m = n) (v : Young.Cut.Mask m k → ℂ) :
    Young.Cut.Mask n k → ℂ := e ▸ v

private theorem rebase_congr {m' k : ℕ} {v : Young.Cut.Mask m k → ℂ}
    {w : Young.Cut.Mask m' k → ℂ} (em : m = n) (em' : m' = n) (h : HEq v w) :
    rebase em v = rebase em' w := by
  subst m m'
  exact eq_of_heq h

variable (signs : g.Opposite r q) (hj : j < q)

def firstMask (x : g.Seam r q j) : Young.Cut.Mask (g.rank j) (g.capacity (col j)) → ℂ :=
  let u := g.openSeam r hj x
  rebase (u.rank_eq hj) (u.assignment signs hj)

theorem firstMask_eq {x y : g.Seam r q j} (h : x.bits = y.bits) :
    firstMask signs hj x = firstMask signs hj y :=
  rebase_congr _ _ (ColumnStart.assignment_congr signs hj (openSeam_bits_eq hj h))

def following (x : g.Seam r q j) : g.Seam r q (j+1) :=
  Classical.choose (column_continuation (g.openSeam r hj x) signs hj)

theorem following_unchanged (x : g.Seam r q j) :
    Unchanged r (column r j) (g.openSeam r hj x) (following signs hj x) :=
  Classical.choose_spec (column_continuation (g.openSeam r hj x) signs hj)

theorem following_bits {x z : g.Seam r q j} (h : x.bits = z.bits)
    {y : g.Seam r q (j+1)} (e : Unchanged r (column r j) (g.openSeam r hj z) y) :
    (following signs hj x).bits = y.bits := by
  funext u
  rw [← (following_unchanged signs hj x).bits,← e.bits,openSeam_bits_eq hj h]

theorem Seam.row_shapes (x : g.Seam r q j) (hj : j < q) :
    (g.openSeam r hj x).old = fun i => x.shape (r-i+j) := by
  funext i
  rw [ColumnStart.old,openSeam_shape]

theorem next_rows (y : g.ColumnEnd r q j) (hj : j+1 < q) :
    (g.openSeam r hj y).old = y.emitted := by
  rw [Seam.row_shapes]
  rfl

end Fourier.RectangleSchedule.Geometry
