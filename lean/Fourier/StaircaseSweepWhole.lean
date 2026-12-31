import Fourier.StaircaseSweepCorner

/-!
# Regions that meet each pair of runs in all cells or none

The invariant is stable under relisting the pending table, taking the
union of the two halves and removing the next exposed rectangle. It
implies equal reach along either axis at every intermediate cut.
-/

namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid

variable {n i j : ℕ} {a b f : Frontier} {cs ds ts : List Cell}

structure Partition (n : ℕ) where
  has : Bool → Run n → Prop
  cover : ∀ c i, i < n → ∃ X, has c X ∧ X.Inside i
  unique : ∀ c X Y, has c X → has c Y → ∀ i, X.Inside i → Y.Inside i → X = Y

namespace Partition
variable (R : Partition n)

def Whole (cs : List Cell) : Prop :=
  ∀ X Y, R.has false X → R.has true Y → ∀ i j l k,
    X.Inside i → Y.Inside j → X.Inside l → Y.Inside k → ((i,j) ∈ cs ↔ (l,k) ∈ cs)

theorem empty : R.Whole [] := fun _ _ _ _ _ _ _ _ _ _ _ _ => by simp

namespace Whole
variable {R} (h : R.Whole cs)
include h

theorem perm (p : cs.Perm ds) : R.Whole ds := by
  intro X Y hx hy i j l k xi yj xl yk
  rw [← p.mem_iff,← p.mem_iff]
  exact h X Y hx hy i j l k xi yj xl yk

theorem append (g : R.Whole ds) : R.Whole (cs ++ ds) := by
  intro X Y hx hy i j l k xi yj xl yk
  rw [List.mem_append,List.mem_append,h X Y hx hy i j l k xi yj xl yk,
    g X Y hx hy i j l k xi yj xl yk]

theorem remove (p : cs.Perm (ds ++ ts)) (g : R.Whole ds) (nd : cs.Nodup) : R.Whole ts := by
  have dis := List.disjoint_of_nodup_append (p.nodup_iff.mp nd)
  have sub (t : Cell) : t ∈ ts ↔ t ∈ cs ∧ t ∉ ds := by
    rw [p.mem_iff,List.mem_append]
    exact ⟨fun a => ⟨Or.inr a,fun b => dis b a⟩, fun a => a.1.resolve_left a.2⟩
  intro X Y hx hy i j l k xi yj xl yk
  rw [sub,sub,h X Y hx hy i j l k xi yj xl yk,g X Y hx hy i j l k xi yj xl yk]

theorem row (av : Reachable n a cs) {X : Run n} (hx : R.has false X) :
    Cut.EqualReach X.lo X.hi a := by
  intro i li iu l ll lu j
  rw [← av.live,← av.live]
  by_cases hj : j < n
  · obtain ⟨Y,hy,yj⟩ := R.cover true j hj
    exact h X Y hx hy _ _ _ _ ⟨li,iu⟩ yj ⟨ll,lu⟩ yj
  obtain ⟨us,e,_⟩ := av
  have outside (k : ℕ) : (k,j) ∉ cs := fun mem => hj
    (mem_cells.mp (e.mem_iff.mpr (List.mem_append_right us mem))).2
  exact iff_of_false (outside _) (outside _)

theorem col (av : Reachable n a cs) {Y : Run n} (hy : R.has true Y) :
    Cut.EqualReach Y.lo Y.hi (UnitGrid.turn a) := by
  intro j lj ju k lk ku i
  simp only [turn_live,Prod.swap_prod_mk,← av.live]
  by_cases hi : i < n
  · obtain ⟨X,hx,xi⟩ := R.cover false i hi
    exact h X Y hx hy _ _ _ _ xi ⟨lj,ju⟩ xi ⟨lk,ku⟩
  obtain ⟨us,e,_⟩ := av
  have outside (l : ℕ) : (i,l) ∉ cs := fun mem => hi
    (mem_cells.mp (e.mem_iff.mpr (List.mem_append_right us mem))).1
  exact iff_of_false (outside _) (outside _)

theorem includes (W : Frame n) (hr : R.has false W.rows) (hc : R.has true W.cols)
    (t : Cell) (inF : t ∈ W.cells) (inS : t ∈ cs) : W.cells ⊆ cs := by
  rcases t with ⟨i,j⟩
  obtain ⟨xi,yj⟩ := (W.mem_cells i j).mp inF
  rintro ⟨l,k⟩ hk
  obtain ⟨xl,yk⟩ := (W.mem_cells l k).mp hk
  exact (h _ _ hr hc _ _ _ _ xi yj xl yk).mp inS

end Whole

theorem whole_frame (W : Frame n) (hr : R.has false W.rows) (hc : R.has true W.cols) :
    R.Whole W.cells := by
  have inside (c : Bool) (U V : Run n) (h : R.has c U) (k : R.has c V)
      (i j : ℕ) (a : V.Inside i) (b : V.Inside j) : U.Inside i ↔ U.Inside j := by
    constructor
    · exact fun x => (R.unique c U V h k i x a).symm ▸ b
    · exact fun x => (R.unique c U V h k j x b).symm ▸ a
  intro X Y hx hy i j l k xi yj xl yk
  rw [W.mem_cells,W.mem_cells,inside false _ _ hr hx _ _ xi xl,inside true _ _ hc hy _ _ yj yk]

end Partition

/-- Put a whole rectangle first by repeatedly commuting available cells.
The resulting suffix ends on the originally prescribed frontier. -/
theorem pull_prefix (r : Route n a cs f) (p : Route n a ds b)
    (sub : ds ⊆ cs) (nd : a.Nodup) :
    ∃ ts, cs.Perm (ds ++ ts) ∧ Route n b ts f := by
  induction p generalizing cs with
  | nil => exact ⟨_,List.Perm.refl _,r⟩
  | @cons a b d c ds adj p ih =>
    have fresh : (cs ++ []).Nodup := by simpa using Live.unique r nd
    obtain ⟨us,s,e,_⟩ := Arbitrary.pull .horizontal r adj (sub List.mem_cons_self) nd fresh
    have dis := (List.nodup_cons.mp (Live.unique (Route.cons adj p) nd)).1
    have sub' : ds ⊆ us := by
      intro t ht
      exact (List.mem_cons.mp (e.mem_iff.mp (sub (List.mem_cons_of_mem _ ht)))).resolve_left
        (fun h => dis (h ▸ ht))
    obtain ⟨ts,g,u⟩ := ih s sub' (adj.perm.nodup_iff.mp nd)
    exact ⟨ts,e.trans (g.cons c),u⟩

end Fourier.Staircase.Sweep
