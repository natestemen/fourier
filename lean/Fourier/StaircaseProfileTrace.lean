import Fourier.StaircaseProfileExit

/-!
# Reading the discarded output cut from its two tableau words

Every vertex is a prefix at a public rank. These rank formulas include
all zero-length changes. They make the input to the final layout
permutation a condition on classical labels only.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Exit
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Sweep Strip Young Young.Cut.Panel Young.StripSeed Young.SignedInduction Contents

variable {n : ℕ} {s : Orientation}
    (W : Sweep.Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (z : (W.place.active Y).Ends) (v : W.Crossed Y A d)

def read {k : ℕ} {B : Shape k} (P S : Tableau B) (i : ℕ) :=
  let g := W.bundle Y A d
  let q := W.runs A d true
  let r := W.runs A d false
  if i ≤ q then path S (g.rank i)
  else if i ≤ r+q then path P (rowRank g (r+q-i)) else g.right

theorem trace {k : ℕ} {B : Shape k} {P S : Tableau B} (nz : weight W Y A d z v P S ≠ 0) :
    read W Y A d P S = v.shape := by
  let g := W.bundle Y A d
  let q := W.runs A d true
  let r := W.runs A d false
  have hx : g.rowWave (W.up Y A d v) r P ≠ 0 := left_ne_zero_of_mul (left_ne_zero_of_mul nz)
  have hy : g.byColumn.rowWave v.shape q S ≠ 0 := left_ne_zero_of_mul (right_ne_zero_of_mul nz)
  have e := Slice.last_shape ((g.lastSeam r q).symm v)
  rw [Equiv.apply_symm_apply] at e
  funext i
  change (if i ≤ q then path S (g.rank i)
    else if i ≤ r+q then path P (rowRank g (r+q-i)) else g.right) = _
  split
  · next hi =>
    have card : (v.shape i).card = g.rank i := by rw [e];exact Seam.rank_at _ hi
    obtain ⟨le,h⟩ := row_prefix S hy hi
    rw [← card,path_at _ le,h]
  split
  · next hi =>
    have l : r+q-i ≤ r := by omega
    obtain ⟨le,h⟩ := row_prefix P hx l
    have card : (W.up Y A d v (r+q-i)).card = rowRank g (r+q-i) := by
      rw [Sweep.Tile.up,e]
      exact Slice.row_card _ l
    rw [← card,path_at _ le,h]
    change v.shape (r-(r+q-i)+q) = _
    rw [show r-(r+q-i)+q=i by omega]
  · rw [e]
    exact (Seam.end_shape _ _ (by omega)).symm

def Readable (P S : Fill (bothPeak W Y A d v)) :=
  Extends z.1 P ∧ Extends z.2 S ∧ read W Y A d P S = v.shape

theorem readable (P S : Fill (bothPeak W Y A d v)) (nz : exitWeight W Y A d z v P S ≠ 0) :
    Readable W Y A d z v P S := by
  have l : (W.place.active Y).left.card ≤ (bothPeak W Y A d v).card :=
    ((W.place.active Y).rank_mono (Nat.zero_le W.cols.size)).trans_eq (rank W Y A d v).symm
  have r : (W.place.active Y).right.card ≤ (bothPeak W Y A d v).card :=
    ((rowRank_mono _ (Nat.zero_le W.rows.size)).trans_eq (W.balance Y).symm).trans_eq
      (rank W Y A d v).symm
  refine ⟨?_,?_,trace W Y A d z v nz⟩
  · rw [exitWeight,chainAmp,W.up_zero] at nz
    exact Slice.old_prefix _ r (right_ne_zero_of_mul (left_ne_zero_of_mul nz))
  · rw [exitWeight,chainAmp,chainAmp,v.start] at nz
    exact Slice.old_prefix _ l (right_ne_zero_of_mul (right_ne_zero_of_mul nz))

end Fourier.Staircase.Profile.Exit
