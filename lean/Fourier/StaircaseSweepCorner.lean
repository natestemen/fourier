import Fourier.StaircaseSweepTile

/-!
# An available singleton exposes an entire pair of runs

When no current run is split by the frontier, the row on the left of
an available corner is the last of its run. The column on its right
is the first of the other run. This is true on the two exterior shuffles,
without a straight boundary on either side.
-/

namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Edge

variable {n i j : ℕ} {a b p q : Frontier} {cs : List Cell}

private theorem split_unique {α : Type} {x : α} {l r l' r' : List α}
    (nd : (l ++ x :: r).Nodup) (eq : l ++ x :: r = l' ++ x :: r') :
    l = l' ∧ r = r' := by
  induction l generalizing l' with
  | nil =>
    cases l' with
    | nil => simpa using eq
    | cons y ys =>
      obtain ⟨rfl,rfl⟩ := List.cons.inj eq
      exact False.elim ((List.nodup_cons.mp nd).1 (List.mem_append_right _ List.mem_cons_self))
  | cons y ys ih =>
    cases l' with
    | nil =>
      obtain ⟨rfl,_⟩ := List.cons.inj eq
      exact False.elim ((List.nodup_cons.mp nd).1 (List.mem_append_right _ List.mem_cons_self))
    | cons z zs =>
      obtain ⟨rfl,tail⟩ := List.cons.inj eq
      obtain ⟨rfl,rfl⟩ := ih (List.nodup_cons.mp nd).2 tail
      exact ⟨rfl,rfl⟩

private theorem column_head {l r u : ℕ} (w : Weave l r u n (col j :: q)) : u = j := by
  cases w
  rfl

private theorem aligned_row (av : Reachable n a cs) (X : Run n)
    (same : Cut.EqualReach X.lo X.hi a) (inside : X.Inside i)
    (eq : a = p ++ row i :: col j :: q) :
    ∃ u, Weave X.hi n 0 j u ∧ i = X.lo ∧
      p ++ [row i] = u ++ rowList X.lo X.hi := by
  obtain ⟨h,u,v,low,high,form⟩ := Cut.exterior av X.slots same
  change Weave X.hi n 0 h u at low
  change Weave 0 X.lo h n v at high
  change a = u ++ rowList X.lo X.hi ++ v at form
  have roweq : rowList X.lo X.hi = rowList (i+1) X.hi ++ row i :: rowList X.lo i := by
    rw [← rowList_join (Nat.le_succ_of_le inside.1) inside.2,rowList_step inside.1]
  rw [roweq,← List.append_assoc,List.append_assoc (u ++ _),List.cons_append] at form
  obtain ⟨he,tail⟩ := split_unique (eq ▸ av.nodup : (p ++ row i :: col j :: q).Nodup)
    (eq.symm.trans form)
  have start : i = X.lo := by
    by_contra ne
    obtain ⟨l,rfl⟩ := Nat.exists_eq_succ_of_ne_zero
      (show i ≠ 0 from by have := inside.1; omega)
    have hl : X.lo ≤ l := by have := inside.1;omega
    rw [rowList_step hl,List.cons_append] at tail
    cases tail
  rw [start,show rowList X.lo X.lo = [] by simp [rowList],List.nil_append] at tail
  have heq : h = j := by
    subst v
    exact column_head high
  refine ⟨u,heq ▸ low,start,?_⟩
  rw [he,roweq,start,show rowList X.lo X.lo = [] by simp [rowList],List.append_assoc]

theorem available (av : Reachable n a cs) (X Y : Run n)
    (rowSame : Cut.EqualReach X.lo X.hi a)
    (colSame : Cut.EqualReach Y.lo Y.hi (UnitGrid.turn a))
    (hx : X.Inside i) (hy : Y.Inside j) (adj : Adjacent n (i,j) a b) :
    ∃ W : Frame n, W.entry = a ∧ W.rows = X ∧ W.cols = Y := by
  obtain ⟨p,q,_,eq,_⟩ := adj
  change a = p ++ row i :: col j :: q at eq
  obtain ⟨u,lo,xi,front⟩ := aligned_row av X rowSame hx eq
  have back : UnitGrid.turn a = UnitGrid.turn q ++ row j :: col i :: UnitGrid.turn p := by
    simp [eq,UnitGrid.turn,opposite]
  obtain ⟨v,hi,yj,tail⟩ := aligned_row av.turn Y colSame hy back
  have tail' := congrArg UnitGrid.turn tail
  simp only [turn_append,turn_turn,turn_rowList] at tail'
  have top : Weave 0 X.lo Y.hi n (UnitGrid.turn v) := xi ▸ hi.mirror
  let W : Frame n := ⟨X,Y,u,UnitGrid.turn v,yj ▸ lo,top⟩
  refine ⟨W,?_,rfl,rfl⟩
  change u ++ rowList X.lo X.hi ++ colList Y.lo Y.hi ++ UnitGrid.turn v = a
  rw [← front,List.append_assoc _ (colList _ _),← tail',eq]
  simp [UnitGrid.turn,opposite]

theorem Frame.mem_cells (W : Frame n) (i j : ℕ) :
    (i,j) ∈ W.cells ↔ W.rows.Inside i ∧ W.cols.Inside j := by
  simp only [Frame.cells,Chunks.square,Chunks.stripe,List.mem_flatMap,List.mem_map,
    Prod.mk.injEq,List.mem_range'_1,Run.Inside]
  have := W.rows.order
  have := W.cols.order
  constructor
  · rintro ⟨_,hu,_,hr,rfl,rfl⟩
    omega
  · intro h
    exact ⟨j,by omega,i,by omega,rfl,rfl⟩

end Fourier.Staircase.Sweep
