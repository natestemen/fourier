import Fourier.StaircaseMeetingIdentity

/-!
# The cached diagram on a named frontier

The wire list for a step is independent of every Young diagram and of
the interior hit table. Only the current public frontier is addressed.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Shelf
open CliffordT Exterior.Batch Port RectangleSchedule RectangleSchedule.Geometry

variable {r q b N p t m : ℕ} {f : Frontier} {cs : List Cell} {g : Geometry}
    (R : Shelf (allocation N p t b) b r q)
    (fit : HandOff.count (allocation N p t b) ≤ m)
    (T : Lists.Format N p t b)

def atVertex (i : ℕ) (x : g.Cut f cs) : Bits (m+R.width) :=
  Fin.append (resident fit (image T (x.shape i))) (R.record x)

def move (av : Ready r q f cs) (j : ℕ) : Circuit (m+R.width) :=
  if h : j < f.length then
    directed fit (R.slot (member av ⟨j,h⟩)) (f.get ⟨j,h⟩)
  else []

theorem move_length (av : Ready r q f cs) (i : ℕ) :
    (R.move fit av i).length ≤ 44000*(allocation N p t b).K*(allocation N p t b).D^3 := by
  rw [move]
  split
  · exact directed_cost _ _ _
  · exact Nat.zero_le _

structure Fits (R : Shelf (allocation N p t b) b r q) (g : Geometry) : Prop where
  limit : g.rank q ≤ b
  covers : ∀ e, g.capacity e ≤ R.full e

variable (small : b ≤ 2*N) (normal : Lists.Canonical T) (good : R.Fits g)

include small normal good in
theorem by_slot (av : Ready r q f cs) (i : Fin f.length) (x : g.Cut f cs) (side : Bits R.width)
    (atField : side ∘ R.slot (member av i) = R.blocks x (f.get i)) :
    eval (R.move fit av i.val) (state fit (image T (x.shape i.val)) side) =
      state fit (image T (x.shape (i.val+1))) side := by
  rw [move,dif_pos i.isLt]
  rw [blocks,List.get_idxOf av.nodup] at atField
  exact MeetingEdge.next T small normal fit (R.slot (member av i))
    (x.link i.val (f.get i) (List.getElem?_eq_getElem i.isLt))
    ((x.rank_bound av _).trans good.limit) ((x.rank_bound av _).trans good.limit)
    (good.covers (f.get i)) side atField

include small normal good in
theorem step (av : Ready r q f cs) (i : ℕ) (hi : i < r+q) (x : g.Cut f cs) :
    eval (R.move fit av i) (ket (R.atVertex fit T i x)) = ket (R.atVertex fit T (i+1) x) :=
  R.by_slot fit T small normal good av ⟨i,by rw [span av];exact hi⟩ x (R.record x)
    (R.at_slot _ _ _)

include small normal good in
theorem neighbors (av : Ready r q f cs) (i : Fin f.length) (x y : g.Cut f cs)
    (eq : R.blocks x (f.get i) = R.blocks y (f.get i)) :
    x.shape i.val = y.shape i.val ↔ x.shape (i.val+1) = y.shape (i.val+1) := by
  let cap := Port.HandOff.count (allocation N p t b)
  let room : Port.HandOff.count (allocation N p t b) ≤ cap := le_rfl
  have u := R.by_slot room T small normal good av i x (R.record x) (R.at_slot _ _ _)
  have v := R.by_slot room T small normal good av i y (R.record x) ((R.at_slot _ _ _).trans eq)
  have same (j : ℕ) :
      state room (image T (x.shape j)) (R.record x) =
        state room (image T (y.shape j)) (R.record x) ↔ x.shape j = y.shape j := by
    constructor
    · exact fun e => image_unique T small ((x.rank_bound av j).trans good.limit)
        ((y.rank_bound av j).trans good.limit) (state_unique room _ _ _ e)
    · intro e
      rw [e]
  rw [← same,← same (i.val+1),← u,← v]
  exact ((eval _).injective.eq_iff).symm

include small normal good in
theorem injective (av : Ready r q f cs) (enough : cs.length ≤ bitReserve b) :
    Function.Injective (R.record (g := g) (f := f) (cs := cs)) := by
  intro x y e
  apply Cut.ext (Store.pending_inj enough (R.pending_eq e))
  funext j
  induction j with
  | zero => rw [x.start,y.start]
  | succ j ih =>
    by_cases h : j < f.length
    · let i : Fin f.length := ⟨j,h⟩
      exact (R.neighbors T small normal good av i x y (R.slots_eq e (member av i))).mp ih
    · rw [x.finish _ (by omega),y.finish _ (by omega)]

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Shelf
