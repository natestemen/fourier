import Fourier.PrimaryMotion
import Fourier.PanelSandwich

/-!
# Stable exchange through every pending column

At each reverse seam, compare the two lists of surviving row widths.
Every failed comparison annihilates the target amplitude. Every
successful comparison contributes just the dot-product sign for the
column that was removed. The formula refers only to the seam profiles.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Young.Cut.Panel Edge
variable {g h : Geometry} {r q j N : ℕ} {Z : Plan r}
  (s : g.Opposite r q) (t : h.Opposite r q)

def toll {j : ℕ} (Z : Plan r) (x : g.Seam r q j) (y : h.Seam r q j) : ℂ :=
  if hj : j < q then
    (if x.bands.Follows y.bands Z then
      (-1 : ℂ)^crosses (x.bands.physical Z) ((following s hj x).bands.physical Z) else 0) *
        toll Z (following s hj x) (following t hj y)
  else if x.bands.Follows y.bands Z then 1 else 0
termination_by q-j
decreasing_by omega

theorem toll_zero (x : g.Seam r q j) (y : h.Seam r q j) (bad : ¬x.bands.Follows y.bands Z) :
    toll s t Z x y = 0 := by
  rw [toll]
  split <;> simp

structure RowPlan (g : Geometry) (Z : Plan r) (P : Plan N) : Prop where
  a : P.a = rowRank g Z.a
  b : P.b = rowRank g Z.b
  c : P.c = rowRank g Z.c

theorem RowPlan.last {P : Plan N} (e : RowPlan g Z P) (x : g.Seam r q q) :
    image P.perm = image (x.bands.physical Z).perm :=
  same_image (e.a.trans (Slice.row_card x (Z.ab.trans (Z.bc.trans Z.fit))).symm)
    (e.b.trans (Slice.row_card x (Z.bc.trans Z.fit)).symm)
    (e.c.trans (Slice.row_card x Z.fit).symm)

theorem last_width (x : g.Seam r q q) (i : Fin r) :
    x.bands.amount i.val = g.capacity (row i.val) := by
  rw [Series.amount,Seam.band_cut,Seam.band_cut,Seam.level,Seam.level,Slice.row_card x i.isLt,
    Slice.row_card x i.isLt.le,rowRank,Nat.add_sub_cancel_left]

theorem Exchanged.last_follows (e : Exchanged g h Z q) (x : g.Seam r q q) (y : h.Seam r q q) :
    x.bands.Follows y.bands Z := by
  constructor
  · exact (Slice.row_card x (Nat.zero_le r)).trans
      (e.old.symm.trans (Slice.row_card y (Nat.zero_le r)).symm)
  · intro i;rw [last_width,last_width,e.rows]

private theorem end_wire {n k : ℕ} (e : k = 0) (a : Young.Cut.Mask n k) : wire a = id := by
  subst k
  have h : a = emptyMask n 0 := Subsingleton.elim (α := Unit) _ _
  rw [h,wire_emptyMask]

variable (e : Exchanged g h Z q) {P : Plan N} (plan : RowPlan g Z P)
  (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
  (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)

include e plan hs ht vs vt in
theorem future_move {j : ℕ} (hj : j ≤ q) (x : g.Seam r q j) (y : h.Seam r q j)
    (b : g.Pending q j) (nz : future s hj x b ≠ 0) :
    ∃ c : h.Pending q j, Motion P (x.bands.physical Z) b c ∧
      future t hj y c = toll s t Z x y * future s hj x b := by
  rcases hj.eq_or_lt with he|lt
  · subst j
    refine ⟨emptyMask _ _,?_,?_⟩
    · intro i
      rw [end_wire (g.rest_end _),wire_emptyMask,plan.last x];rfl
    · rw [future_end,future_end,toll,dif_neg (lt_irrefl q),if_pos (e.last_follows x y),one_mul]
  obtain ⟨⟨d,a⟩,rfl⟩ := (g.joinMask lt).surjective b
  rw [future_first] at nz ⊢
  obtain ⟨c,hc,score⟩ := future_move lt (following s lt x) (following t lt y) d
    (left_ne_zero_of_mul nz)
  obtain ⟨a',ha,value⟩ := motion_column Z (first_scored s lt hs (vs _ lt) x)
    (first_scored t lt ht (vt _ lt) y) (e.ranks _ hj).symm (e.cols _ lt).symm
    (right_ne_zero_of_mul nz)
  refine ⟨h.joinMask lt (c,a'),hc.join ha (wire_join _ d a) (wire_join _ c a'),?_⟩
  rw [future_first,toll,dif_pos lt,score]
  by_cases next : (following s lt x).bands.Follows (following t lt y).bands Z
  · rw [value next,mul_mul_mul_comm,mul_comm (toll s t Z (following s lt x) (following t lt y))]
    rfl
  · rw [toll_zero s t _ _ next];ring
termination_by q-j
decreasing_by omega

end Fourier.RectangleSchedule.Geometry
