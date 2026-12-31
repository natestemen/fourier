import Fourier.StaircaseWeightFrontier

/-!
# Local realization of the pivot

Every permuted band on either axis has a common reach. Thus the
conjugations in the semantic proof can be replaced by the physical
skew kernels with their explicit renaming of pending partners.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Contents Contents.Reading Young Carrier.Circuit Strip Bands RectangleSchedule
open RectangleSchedule.UnitGrid

variable {n b k : ℕ}

def current (r : Branch n) (side : Bool) : ℕ → ℕ := if side then r.keys.col else r.keys.row

theorem constant (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) (x : ℕ) (hx : (target m p a ha j).offset ≤ x)
    (h : x < (target m p a ha j).offset + area a.1 j) :
    current (branch m) p.1 x = j := by
  let i : Fin (area a.1 j) := ⟨x - (target m p a ha j).offset,by omega⟩
  have atx : x = (point (target m p a ha j) i).val := (Nat.add_sub_of_le hx).symm
  rw [atx,← translated]
  apply Eq.trans _ (keyOf_band m p a ha j i)
  cases e : p.1
  · exact sorted_row _ _ _
  · exact sorted_col _ _ _

theorem equal_reach (r : Branch n) (T : Slots n k) (side : Bool) (j : ℕ)
    (h : ∀ x, T.offset ≤ x → x < T.offset+k → current r side x = j) :
    EqualReach T.offset (T.offset+k) (if side then UnitGrid.turn r.seam else r.seam) := by
  intro x xl xu y yl yu i
  have eq := (h x xl xu).trans (h y yl yu).symm
  have hx := xu.trans_le T.fit
  have hy := yu.trans_le T.fit
  cases side
  · change r.keys.row x = r.keys.row y at eq
    simp only [Bool.false_eq_true,ite_false,← r.reached.live,Keys.after,
      List.mem_filter,mem_cells,Keys.first,hx,hy,eq]
  · change r.keys.col x = r.keys.col y at eq
    simp only [ite_true,turn_live,← r.reached.live,Keys.after,List.mem_filter,
      mem_cells,Keys.first,Prod.fst_swap,Prod.snd_swap,hx,hy,eq]
    rfl

def applyKernel (r : Branch n) (s : Orientation) (side : Bool)
    (D : BandKernel) (v : r.State s → ℂ) :=
  if side then D.columnAct v else D.act v

theorem physical_at (r : Branch n) (T : Slots n k) (side : Bool)
    (same : EqualReach T.offset (T.offset+k) (if side then UnitGrid.turn r.seam else r.seam)) :
    ∃ h, ∃ hh : h ≤ n, ∀ (s : Orientation) (g : GroupN k) (v : r.State s → ℂ),
      T.anyCarrier (axis side) s r.reached g v =
        applyKernel r s side (T.rowBand s hh g).kernel v := by
  cases side
  · obtain ⟨h,hh,localRow⟩ := common_rows r.reached T same
    exact ⟨h,hh,fun s g v => localRow s g r.reached v⟩
  · obtain ⟨h,hh,localCol⟩ := common_cols r.reached T same
    exact ⟨h,hh,fun s g v => localCol s g r.reached v⟩

/-- All permutations of a selected band can be applied on the physical
skew interval, at one shared height, for every input vector. -/
theorem local_pivot (m : File n b) (p : Key b) (a : Index (count n p)) (ha : m p = some a)
    (j : ℕ) :
    ∃ h, ∃ hh : h ≤ n, ∀ (s : Orientation) (g : GroupN (area a.1 j))
      (v : (branch m).State s → ℂ), atFile s m p a.1 j g v =
        applyKernel (branch m) s p.1 ((target m p a ha j).rowBand s hh g).kernel v := by
  have same := equal_reach (branch m) (target m p a ha j) p.1 j (constant m p a ha j)
  obtain ⟨h,hh,act⟩ := physical_at _ _ _ same
  refine ⟨h,hh,fun s g v => ?_⟩
  rw [carrier s m p a ha j]
  exact act s g v

end Fourier.Staircase.Cut.Axes
