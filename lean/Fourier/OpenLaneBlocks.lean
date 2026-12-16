import Fourier.OpenLaneIndices

/-!
# The original independent permutations give the actual endpoints

The position of an old name is its inverse permutation entry.
For each booked cell, the two inverse entries at its row and column
prefix counts are incident in the physical assignment. This description
uses only the initial data and the independent permutation registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

abbrev Full (g : Geometry) (r q : ℕ) :=
  ((i : Fin r) → GroupN (g.capacity (row i.val))) ×
  ((j : Fin q) → GroupN (g.capacity (col j.val)))

def value (p : Full g r q) :=
  (Shuffle.full (g := g) (r := r) (q := q)).amp p

structure Explains (u : A s x) (p : Full g r q) : Prop where
  earlier : ∀ i : Fin r, ∀ t < (rowRuns x).amount i.val,
    wire u.1.val ((inputRows x i.val).card + image (u.2 i)⁻¹ t) =
      rowRank g i.val + image (p.1 i)⁻¹ t
  fresh : ∀ j : Fin q, ∀ t < old x j.val,
    wire u.1.val (g.rank j.val + image (p.2 j)⁻¹ t) = (chain x j.val).card + t
  hit : ∀ (i : Fin r) (j : Fin q), booked x.bits (i.val,j.val) = 1 →
    wire u.1.val (g.rank j.val + image (p.2 j)⁻¹ (colLabel x i.val j.val)) =
      rowRank g i.val + image (p.1 i)⁻¹ (rowLabel x i.val j.val)

def current (p : (rowColors x).Names) (l : ℕ) : Lane :=
  if h : l < r then ⟨_,p ⟨l,h⟩⟩ else ⟨0,1⟩

theorem current_at (p : (rowColors x).Names) (i : Fin r) :
    current x p i.val = ⟨_,p i⟩ := by simp [current]

theorem current_amp (p : (rowColors x).Names) :
    g.laneRows (current x p) r = (Shuffle.oldRows x).amp p := by
  rw [laneRows,← Fin.prod_univ_eq_prod_range]
  simp only [current_at]
  rfl

theorem value_lanes (Q C : ℕ → Lane) (a : ∀ i < r, (Q i).n = g.capacity (row i))
    (b : ∀ j < q, (C j).n = g.capacity (col j)) :
    value (g := g) (r := r) (q := q)
      (fun i => (Q i.val).ofSize (a _ i.isLt),fun j => (C j.val).ofSize (b _ j.isLt)) =
        g.laneRows Q r * g.laneCols C 0 q := by
  rw [laneRows,laneCols,← Finset.range_eq_Ico,← Fin.prod_univ_eq_prod_range,
    ← Fin.prod_univ_eq_prod_range]
  change (∏ i : Fin r, (Lane.mk _ ((Q i.val).ofSize (a _ i.isLt))).amp (g.sign (row i.val))) *
    (∏ j : Fin q, (Lane.mk _ ((C j.val).ofSize (b _ j.isLt))).amp (g.sign (col j.val))) = _
  simp only [Lane.pack]

theorem explain (u : A s x) :
    ∃ p : Full g r q, Explains s x u p ∧
      value p = raw s x u.1.val * (Shuffle.oldRows x).amp u.2 := by
  let y := g.firstSeam r q x
  have level (i : ℕ) : y.level i = (inputRows x i).card := by
    simp only [y,firstSeam,Seam.level,transport_shapes,Nat.add_zero,inputRows]
  have fit (i : ℕ) (hi : i < r) :
      (current x u.2 i).n = y.level (i+1) - y.level i := by
    rw [level,level,current,dif_pos hi];rfl
  obtain ⟨Q,C,h,w⟩ := trace_sweep s y (Nat.zero_le q) u.1.val
    ((raw_live s x _).mpr u.1.property) (current x u.2) fit
  have c (j : ℕ) (hj : j < q) := h.cols _ (Nat.zero_le j) hj
  let p : Full g r q :=
    (fun i => (Q i.val).ofSize (h.rows _ i.isLt),fun j => (C j.val).ofSize (c _ j.isLt))
  have row (i : Fin r) : image (p.1 i)⁻¹ = (Q i.val).pos :=
    congrArg Lane.pos ((Q i.val).pack (h.rows _ i.isLt))
  have col (j : Fin q) : image (p.2 j)⁻¹ = (C j.val).pos :=
    congrArg Lane.pos ((C j.val).pack (c _ j.isLt))
  refine ⟨p,⟨?_,?_,?_⟩,?_⟩
  · intro i t ht
    have old := h.old _ i.isLt
    rw [level,level,current_at] at old
    rw [row]
    exact old t ht
  · intro j t ht
    have fresh := h.fresh _ (Nat.zero_le j.val) j.isLt
    rw [col_index s x u.1 (Nat.zero_le r) j.isLt,
      column_count s x _ u.1.property j.isLt.le] at fresh
    simp only [colLabel,Finset.range_zero,Finset.sum_empty,Nat.add_zero] at fresh
    rw [col]
    exact fresh t ht
  · intro i j bit
    have hit := h.hit _ (Nat.zero_le j.val) j.isLt _ i.isLt
    rw [row_index s x u.1 i.isLt j.isLt.le,row_index s x u.1 i.isLt j.isLt,
      col_index s x u.1 i.isLt.le j.isLt,row_next,bit] at hit
    rw [row,col]
    exact hit (Nat.lt_succ_self _)
  · exact (value_lanes Q C h.rows c).trans
      (w.trans (congrArg (_ * ·) (current_amp x u.2)))

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
