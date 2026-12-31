import Fourier.StaircaseExchangeBankIndex
import Fourier.StaircaseExchangePanelGrid

/-!
# The actual midpoint of a public padded step

No routing address depends on a superposed word length. On each
branch the public triple projects onto either the actual three
neighbors of the cell, or a dummy row beside the column.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Edge

variable {c m q : ℕ} {a b : Frontier} {B : Banks c} {s : Array.Slot}
    {xs : List Array.Slot} {u v : Frame}

def pin (c : ℕ) (s : Array.Slot) := vertex (2*c) (unmasked c s)

structure Track (B : Banks c) (q m : ℕ) (a : Frontier) (xs : List Array.Slot) (u : Frame) : Prop where
  edgeCount : a.length = 2*c+q
  slots : xs.length ≤ 2*c*q
  projected : project B a = u.boundary
  hits : xs.filterMap (actual B) = u.pending
  bound : ∀ x : u.Key, ∀ i, (x.shape i).card ≤ m

def banks (A : Panel m c q) : Banks c := ⟨A.lo,A.hi,A.first,A.last⟩

theorem beginAt (A : Panel m c q) :
    Track (banks A) q m (initial (2*c) q) (Array.order c q) A.beginAt :=
  ⟨by simp [initial,rows,cols],(Array.order_length _ _).le,opening _ _,
    Array.order_filter A.first A.last _,(Fits.start A).size⟩

structure Here (B : Banks c) (s : Array.Slot) (a b : Frontier) {u v : Frame}
    (w : Tick m u v) : Prop where
  small : s.index < c
  pos : Adjacent (2*c) (unmasked c s) a b
  projected : project B a = u.boundary
  label : w.label = actual B s

private theorem locate (S : Sweep.Site m) (p t : Frontier)
    (e : S.src = p ++ row S.cell.1 :: col S.cell.2 :: t) :
    Spectators.middle S = p.length ∧ S.dst = p ++ col S.cell.2 :: row S.cell.1 :: t := by
  obtain ⟨l,r,index,x,y⟩ := S.step
  have nd := S.ready.nodup
  rw [x,List.nodup_append,List.nodup_cons] at nd
  have distinct : row S.cell.1 ∉ l := fun h => nd.2.2 _ h _ List.mem_cons_self rfl
  obtain ⟨rfl,_,same⟩ := (List.append_cons_inj_of_notMem distinct nd.2.1.1).mp (x.symm.trans e)
  have er := (List.cons.inj same).2
  rw [← er]
  exact ⟨by unfold Spectators.middle;omega,y⟩

namespace Here
variable {S : Sweep.Site m}

theorem hit (h : Here B s a b (.cell S)) :
    rank B (unmasked c s).1 = some S.cell.1 ∧ s.column = S.cell.2 := by
  have e := h.label.trans (live B s h.small)
  change some S.cell = _ at e
  cases f : rank B (unmasked c s).1 with
  | none => rw [f] at e;contradiction
  | some i =>
    rw [f,Option.map_some] at e
    rw [Option.some.inj e]
    exact ⟨rfl,rfl⟩

theorem miss (h : Here B s a b (.idle (m := m) u)) :
    rank B (unmasked c s).1 = none := by
  have e := h.label.trans (live B s h.small)
  change none = _ at e
  cases f : rank B (unmasked c s).1 with
  | none => rfl
  | some i => rw [f] at e;contradiction

theorem aligned (h : Here B s a b (.cell S)) {l r : Frontier}
    (e : a = l ++ row (unmasked c s).1 :: col (unmasked c s).2 :: r) :
    Spectators.middle S = (project B l).length ∧
      S.dst = project B l ++ col S.cell.2 :: row S.cell.1 :: project B r := by
  apply locate
  have f : project B a = S.src := h.projected
  have colEq : (unmasked c s).2 = S.cell.2 := h.hit.2
  rw [← f,e]
  simp only [project,List.filterMap_append,List.filterMap_cons,edge,h.hit.1,
    Option.map_some,colEq]

theorem leaves {w : Tick m u v} (h : Here B s a b w) : project B b = v.boundary := by
  obtain ⟨l,r,_,e,f⟩ := h.pos
  cases w with
  | cell S =>
    change project B b = S.dst
    have colEq : (unmasked c s).2 = S.cell.2 := h.hit.2
    rw [(h.aligned e).2,f]
    simp only [project,List.filterMap_append,List.filterMap_cons,edge,h.hit.1,
      Option.map_some,colEq]
  | idle =>
    rw [← h.projected,e,f]
    simp only [project,List.filterMap_append,List.filterMap_cons,edge,h.miss,Option.map_none]

end Here

theorem Track.advance (y : Track B q m a (s::xs) u) {w : Tick m u v} (h : Here B s a b w) :
    Track B q m b xs v := by
  refine ⟨h.pos.perm.length_eq.symm.trans y.edgeCount,(Nat.le_succ _).trans y.slots,
    h.leaves,?_,?_⟩
  · have e := y.hits
    rw [List.filterMap_cons,← h.label] at e
    cases w with
    | idle => exact e
    | cell S => exact (List.cons.inj e).2
  · cases w with
    | idle => exact y.bound
    | cell S => exact fun x i => (x.rank_bound (S.ready.advance S.step) i).trans S.cap

end Fourier.Staircase.Exchange.OpenRun.Padding
