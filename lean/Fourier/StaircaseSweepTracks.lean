import Fourier.StaircaseSweepTrack

/-!
# Strip tracks at both inputs and both outputs of a mixed rectangle

Every run has its original public length from the saved shape. Its
actual change may be shorter because of a match, including one with
an index outside the meeting. All four tracks fit the same corner
and coordinate allocation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound Strip Contents Young Young.Cut.Panel Young.StripSeed

variable {n b : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b)

def reserved (c : Bool) (i : ℕ) := Reading.length (sign d c) (A c).val i

theorem widths_reserved (c : Bool) :
    widths (sign d c) (A c) = (List.range (W.runs A d c)).map (W.reserved A d c) := rfl

include fit in
theorem reserved_bound (c : Bool) (i : ℕ) : W.reserved A d c i ≤ b :=
  (Nat.le_add_left _ _).trans ((Reading.fits _ _ i).trans
    ((Nat.le_add_left _ _).trans ((W.side c).fit.trans fit)))

theorem degree_bound (c : Bool) (i : ℕ) : W.degree Y A d c i ≤ W.reserved A d c i := by
  have lip (j k : ℕ) : W.legRank Y c (j+k) ≤ W.legRank Y c j + k := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [← Nat.add_assoc,← Nat.add_assoc]
      exact (W.leg_step Y c _).trans (Nat.add_le_add_right ih _)
  rw [degree,boundary,boundary,Reading.offset_next]
  exact Nat.sub_le_iff_le_add'.mpr (lip _ _)

variable (x : W.Packed Y A d) (y : W.Crossed Y A d)

private theorem row_edge {g : Geometry} {r q : ℕ} (v : g.OpenInput r q) (i : ℕ) (hi : i < r) :
    (EndSpace.inputRows v (i+1)).card - (EndSpace.inputRows v i).card ≤ g.capacity (.row i) := by
  have e := seam_row q 0 hi
  rw [show seam r q 0 = initial r q by simp [RectangleSchedule.seam,initial,cols,List.range_eq_range']] at e
  have h := (v.link _ _ e).2
  rw [Nat.add_zero,show r-(i+1)+1 = r-i by omega] at h
  exact Nat.sub_le_iff_le_add'.mpr ((Nat.le_add_right _ _).trans_eq h)

private theorem col_edge {g : Geometry} {r q : ℕ} (v : g.OpenInput r q) (i : ℕ) (hi : i < q) :
    (chain v (i+1)).card - (chain v i).card ≤ g.capacity (.col i) := by
  have e : (initial r q)[r+i]? = some (.col i) := by
    rw [initial,List.getElem?_append_right (by simp [rows])]
    simp [rows,cols,hi]
  have h := (v.link _ _ e).2
  exact Nat.sub_le_iff_le_add'.mpr ((Nat.le_add_right _ _).trans_eq h)

include fit in
theorem old_rows :
    Track b (W.bundle Y A d) (EndSpace.inputRows x) (W.runs A d false)
      (W.reserved A d false) where
  valid _ hi := row_valid x hi
  size _ _ := (x.rank_bound (ready_initial _ _) _).trans ((W.packed_le Y A d).trans fit)
  active i hi := (row_edge x i hi).trans (W.degree_bound Y A d false i)
  publicWidth i _ := W.reserved_bound A d fit false i

include fit in
theorem old_cols :
    Track b (W.bundle Y A d).byColumn (chain x) (W.runs A d true)
      (W.reserved A d true) where
  valid _ hi := Inbound.valid x hi
  size _ _ := (x.rank_bound (ready_initial _ _) _).trans ((W.packed_le Y A d).trans fit)
  active i hi := (col_edge x i hi).trans (W.degree_bound Y A d true i)
  publicWidth i _ := W.reserved_bound A d fit true i

def up (i : ℕ) := y.shape (W.runs A d false-i+W.runs A d true)

private theorem later_row {g : Geometry} {r q : ℕ} (v : g.OpenOutput r q) (i : ℕ) (hi : i < r) :
    Valid (g.sign (.row i)) (v.shape (r-i+q)) (v.shape (r-(i+1)+q)) ∧
    (v.shape (r-(i+1)+q)).card - (v.shape (r-i+q)).card ≤ g.capacity (.row i) := by
  have e := seam_row q q hi
  rw [show seam r q q = finalPath r q by simp [RectangleSchedule.seam,finalPath]] at e
  have h := v.link _ _ e
  rw [show r-(i+1)+q+1 = r-i+q by omega] at h
  exact ⟨h.1,Nat.sub_le_iff_le_add'.mpr ((Nat.le_add_right _ _).trans_eq h.2)⟩

private theorem later_col {g : Geometry} {r q : ℕ} (v : g.OpenOutput r q) (i : ℕ) (hi : i < q) :
    Valid (g.sign (.col i)) (v.shape i) (v.shape (i+1)) ∧
    (v.shape (i+1)).card - (v.shape i).card ≤ g.capacity (.col i) := by
  have e : (finalPath r q)[i]? = some (.col i) := by
    rw [finalPath,List.getElem?_append_left (by simp [cols,hi])]
    simp [cols,hi]
  have h := v.link _ _ e
  exact ⟨h.1,Nat.sub_le_iff_le_add'.mpr ((Nat.le_add_right _ _).trans_eq h.2)⟩

include fit in
theorem new_rows :
    Track b (W.bundle Y A d) (W.up Y A d y) (W.runs A d false)
      (W.reserved A d false) where
  valid i hi := (later_row y i hi).1
  size _ _ := (y.rank_bound (Slice.Place.end_ready _ _) _).trans ((W.packed_le Y A d).trans fit)
  active i hi := (later_row y i hi).2.trans (W.degree_bound Y A d false i)
  publicWidth i _ := W.reserved_bound A d fit false i

include fit in
theorem new_cols :
    Track b (W.bundle Y A d).byColumn y.shape (W.runs A d true)
      (W.reserved A d true) where
  valid i hi := (later_col y i hi).1
  size _ _ := (y.rank_bound (Slice.Place.end_ready _ _) _).trans ((W.packed_le Y A d).trans fit)
  active i hi := (later_col y i hi).2.trans (W.degree_bound Y A d true i)
  publicWidth i _ := W.reserved_bound A d fit true i

theorem exit_rows (l : Label (W.top Y)) : rowChain y l =
    (W.bundle Y A d).rowWave (W.up Y A d y) (W.runs A d false) l.2.1 := by
  rw [rowChain,← Slice.last_shape,Equiv.apply_symm_apply]
  rfl

theorem exit_cols (l : Label (W.top Y)) : colChain y l =
    (W.bundle Y A d).byColumn.rowWave y.shape (W.runs A d true) l.2.2 := by
  rw [colChain,← Slice.last_shape,Equiv.apply_symm_apply]
  rfl

end Fourier.Staircase.Sweep.Tile
