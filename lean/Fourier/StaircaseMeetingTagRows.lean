import Fourier.StaircaseMeetingTagPath

/-!
# The comparator circuit for exterior row addresses

The row index is public. For a row in the active band, two comparisons
with the stored column determine whether to keep the entry. Both
coordinates are erased together.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Exchange.OpenRun.Padding.Active

variable {n b u : ℕ} {s : Orientation} (W : Tile n)

def pairs (b : ℕ) (z : First W s) (i : Fin b) : Cell :=
  if h : i.val < n then (first W).matching (W.before s z) ⟨i.val,h⟩ else (0,0)

theorem pairs_fit (fit : n ≤ b) (z : First W s) (i : Fin b) : Binary.Fits b (pairs W b z i) := by
  unfold pairs
  split
  · exact (first W).match_fit _ fit _
  exact ⟨Nat.zero_le _,Nat.zero_le _⟩

theorem masked (z : First W s) (i : Fin b) :
    (if h : i.val < n then (frame W).matching (W.view z.1) ⟨i.val,h⟩ else (0,0)) =
      outsidePair W i.val (pairs W b z i) := by
  rw [pairs]
  split
  · exact first_match _ _ _
  simp [outsidePair]

theorem positive (pos : 0 < b) : 0 < Position.cutBits b := by
  have : 0 < sizeBits b := Nat.add_pos_left (by decide) _
  unfold Position.cutBits Binary.width
  positivity

variable (s : Orientation) (pos : 0 < b) (fit : n ≤ b)
    (lib : Library b (sizeBits b) u)

def street : Input (First W s) :=
  ⟨Position.cutBits b,sizeBits b,b,u,incoming W b,positive pos,Nat.add_pos_left (by decide) _,lib⟩

def cellNum (c : Bool) (p : Cell) := if c then p.2 else p.1

def values (c : Bool) : (street W s pos lib).Has (fun z i => cellNum c (pairs W b z i)) := by
  let X := street W s pos lib
  refine ⟨X.wire _ ?_,?_,le_rfl⟩
  · change Wires (fun z : First W s => (first W).encode (W.before s z) b)
      (fun z => Exchange.OpenRun.Padding.Active.pack (sizeBits b) (fun i => cellNum c (pairs W b z i)))
    intro j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    cases c with
    | false =>
      refine .inl ⟨(finProdFinEquiv (i,t.castAdd (sizeBits b))).castAdd _,fun z => ?_⟩
      simp only [Position.encode]
      erw [Fin.append_left]
      simp only [Exchange.OpenRun.Padding.Active.pack,Binary.field_at,Fin.append_left,Binary.array,
        Binary.pair,pairs,Binary.number,cellNum,Bool.false_eq_true,↓reduceIte,first]
    | true =>
      refine .inl ⟨(finProdFinEquiv (i,Fin.natAdd (sizeBits b) t)).castAdd _,fun z => ?_⟩
      simp only [Position.encode]
      erw [Fin.append_left]
      simp only [Exchange.OpenRun.Padding.Active.pack,Binary.field_at,Fin.append_right,
        Binary.array,Binary.pair,pairs,Binary.number,cellNum,↓reduceIte,first]
  · intro z i
    have h := pairs_fit W fit z i
    apply lt_of_le_of_lt _ (dim_lt b)
    cases c
    · exact h.1
    · exact h.2

def keep : Formula :=
  .choose .zero .fifth
    (.choose .third .right (.choose .fourth .right .left .zero) .left)
    .left

def cleanValues (c : Bool) :
    (street W s pos lib).Has (fun z (i : Fin b) => cellNum c (outsidePair W i.val (pairs W b z i))) :=
  let X := street W s pos lib
  let lo := X.fixed (fun _ : Fin b => W.cols.lo) le_rfl
    (fun _ => W.cols.order.trans_lt (W.cols.bound.trans_lt (fit.trans_lt (dim_lt b))))
  let hi := X.fixed (fun _ : Fin b => W.cols.hi) le_rfl
    (fun _ => W.cols.bound.trans_lt (fit.trans_lt (dim_lt b)))
  let active := X.fixed (fun i : Fin b => if W.rows.Inside i.val then 1 else 0) le_rfl
    (fun i => by
      change (if W.rows.Inside i.val then 1 else 0) < 2^sizeBits b
      split
      · exact lt_of_le_of_lt pos (dim_lt b)
      · exact Nat.two_pow_pos _)
  (values W s pos fit lib c).scalar (values W s pos fit lib true) lo hi active keep (by decide) _
    (fun z i => by
      by_cases hit : W.rows.Inside i.val
      · simp only [Formula.value,keep,cellNum,↓reduceIte,outsidePair,internal,hit,true_and]
        split_ifs <;> omega
      · simp [Formula.value,keep,cellNum,outsidePair,internal,hit])
    (fun z i => by
      rw [←masked W z i]
      split
      · next h =>
        have e := (frame W).match_fit (W.view z.1) fit ⟨i.val,h⟩
        cases c
        · exact e.1.trans_lt (dim_lt b)
        · exact e.2.trans_lt (dim_lt b)
      · cases c <;> exact Nat.two_pow_pos _)

include pos fit lib in
theorem write_match : CanWrite u 13 (incoming W (s := s) b)
    (fun z => Binary.array b b ((frame W).matching (W.view z.1))) := by
  let left := cleanValues W s pos fit lib false
  let right := cleanValues W s pos fit lib true
  have ep : 0 < b*(sizeBits b)+b*(sizeBits b) :=
    Nat.add_pos_left (Nat.mul_pos pos (Nat.add_pos_left (by decide) _)) _
  refine (show CanWrite u 12 (incoming W (s := s) b) _ from
    CanWrite.ofTask (left.work.append right.work) (show 12 ≤ 12 from le_rfl)).follow
      (w := 1) (CanWrite.wires lib ep ?_)
  intro j
  obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
  cases t using Fin.addCases with
  | left t =>
    refine .inl ⟨(finProdFinEquiv (i,t)).castAdd _,fun z => ?_⟩
    simp only [street]
    erw [Fin.append_left]
    simp only [Exchange.OpenRun.Padding.Active.pack,Binary.array,Binary.field_at,masked W,
      Binary.pair,Fin.append_left,cellNum,Bool.false_eq_true,↓reduceIte,Binary.number]
  | right t =>
    refine .inl ⟨Fin.natAdd _ (finProdFinEquiv (i,t)),fun z => ?_⟩
    simp only [street]
    erw [Fin.append_right]
    simp only [Exchange.OpenRun.Padding.Active.pack,Binary.array,Binary.field_at,masked W,
      Binary.pair,Fin.append_right,cellNum,↓reduceIte,Binary.number]
    exact (Binary.field_at (fun i : Fin b => Digit.binary (sizeBits b)
      (outsidePair W i.val (pairs W b z i)).2) i t).symm

include pos fit lib in
theorem write_first : CanWrite u 14 (incoming W (s := s) b) (fun z => tag W z.1 b) :=
  (write_match W s pos fit lib).append (CanWrite.wires lib (positive pos) (first_path W b))

include pos lib in
theorem write_last : CanWrite u 1 (outgoing W (s := s) b) (fun z => tag W z.1 b) :=
  CanWrite.wires lib (positive pos) (last_tag W b)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
