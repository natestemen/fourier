import Fourier.SliceOutputs

/-!
# Reading a tableau through a chain of zero- and one-box edges

Flat positions retain their public names and repeat the preceding
diagram. An occupied slot reads the next tableau box. The two legs
have equal total rank whenever an exit exists.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Young Young.Cut.Panel Young.StripSeed Young.SignedInduction Contents Geometry Edge
open Geometry.EndSpace DiagramWindow Strip

variable {n r q i : ℕ} {g : Geometry} {B : Shape n} {T : Fill g.right}

theorem row_card (x : g.Seam r q q) (hi : i ≤ r) :
    (x.shape (r-i+q)).card = rowRank g i := by
  induction i with
  | zero => rw [Nat.sub_zero,x.end_shape _ le_rfl,rowRank]
  | succ i ih =>
    have e := (x.link _ _ (seam_row q q hi)).2
    rw [show r-(i+1)+q+1 = r-i+q by omega,ih (by omega)] at e
    simpa [rowRank,remainingColumns,hits,pending] using e

theorem balance (x : g.OpenOutput r q) : g.rank q = rowRank g r := by
  let y := (g.lastSeam r q).symm x
  have h := row_card y (le_refl r)
  rw [Nat.sub_self,zero_add,y.rank_eq] at h
  exact h

def readPath (g : Geometry) (X : Tableau B) (i : ℕ) := path X (rowRank g i)

theorem card_at (X : Tableau B) (h : i ≤ n) : (path X i).card = i := by
  rw [path_at X h]
  exact (take X h).1.property

theorem path_step (s : Orientation) (X : Tableau B) {i j : ℕ} (lo : i ≤ j)
    (up : j ≤ i+1) (fit : j ≤ n) : Valid s (path X i) (path X j) := by
  rcases lo.eq_or_lt with h | h
  · subst j
    exact small_valid _ le_rfl (Nat.le_succ _)
  · rw [show j = i+1 by omega]
    exact adds_valid _ (path_adds X (by omega))

theorem reading (last : n = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    {X : Tableau B} (hx : Extends T X) : Profile g r B (readPath g X) := by
  have fit (i : ℕ) (hi : i ≤ r) : rowRank g i ≤ n := (rowRank_mono g hi).trans_eq last.symm
  constructor
  · rw [readPath,path_at X (fit 0 (Nat.zero_le _))]
    exact congrArg (fun w : Young.SignedInduction.Path g.right.card => w.1.val)
      (take_eq X (fit 0 (Nat.zero_le _)) T hx)
  · rw [readPath,← last,path_full]
  · intro i hi
    exact card_at X (fit i hi)
  · intro i hi
    refine path_step _ _ (rowRank_mono g (Nat.le_succ i)) ?_ (fit _ hi)
    rw [rowRank]
    exact Nat.add_le_add_left (thin _) _

end Fourier.RectangleSchedule.UnitGrid.Slice
