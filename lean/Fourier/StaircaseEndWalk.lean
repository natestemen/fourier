import Fourier.StaircaseEndQuery

/-!
# Streaming the public endpoint code from cached charges

Advance one edge while holding a snapshot, write its coordinate pairs
to disjoint destinations, back up to clear the snapshot, and advance
again. A final traversal in reverse restores the initial cache. The
number of queries is the sum of the reservations, even when an edge
is empty on some branches.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open RectangleSchedule RectangleSchedule.Geometry
open Sweep Sweep.Mobile.MeetingEdge CliffordT Cauchy.Cuts.Runs

variable {b m r q k N p t : ℕ} {g H : Geometry} {f : Frontier} {cs : List Cell}
    (R : Shelf (allocation N p t b) b r q) (fit : Port.HandOff.count (allocation N p t b) ≤ m)
    (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (P : Query (allocation N p t b) b k)
    (i : Fin f.length)

def visit : Circuit (extent R m k) :=
  let F := glide R k (R.move fit av i.val)
  let save := snapshot R fit k
  save ++ F ++ line R fit room P i ++ reverse F ++ reverse save ++ F

def visitCost (N p t b : ℕ) := 2*one (allocation N p t b) + 3*moveCost N p t b

theorem visit_cost :
    (visit R fit av room P i).length ≤ visitCost N p t b + H.capacity (f.get i)*cost b k := by
  simp only [visit,List.length_append,reverse_length,glide_cost,visitCost]
  have h := snapshot_cost R fit k
  have l := line_cost R fit room P i
  have u : (R.move fit av i.val).length ≤ moveCost N p t b := R.move_length _ _ _
  omega

def outward : Circuit (extent R m k) := Factor.run (visit R fit av room P)

theorem outward_cost : (outward R fit av room P).length ≤
    (r+q)*visitCost N p t b + Store.count H f*cost b k := by
  let c := fun j => if h : j < f.length then H.capacity (f.get ⟨j,h⟩) else 0
  apply (Factor.run_price _ (fun j => visitCost N p t b+c j*cost b k) ?_).trans
  · rw [← Fin.sum_univ_eq_sum_range,Finset.sum_add_distrib,← Finset.sum_mul,
      Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul]
    have eq : ∑ i : Fin f.length, c i.val = Store.count H f := by
      simp only [c,dif_pos (Fin.isLt _),Fin.eta,Store.count]
    rw [eq,span av]
  · intro j
    simp only [c,dif_pos j.isLt,Fin.eta]
    exact visit_cost R fit av room P j

def expand : Circuit (extent R m k) :=
  pending R k ++ outward R fit av room P ++ reverse (glide R k (R.right fit av 0 (r+q)))

def total (N p t b r q s k : ℕ) :=
  bitReserve b + (r+q)*(2*one (allocation N p t b)+4*moveCost N p t b) + s*cost b k

theorem expand_cost :
    (expand R fit av room P).length ≤ total N p t b r q (Store.count H f) k := by
  rw [expand,List.length_append,List.length_append,reverse_length,glide_cost]
  apply (Nat.add_le_add (Nat.add_le_add (pending_cost _ _) (outward_cost _ _ _ _ _))
    (R.right_cost fit av 0 (r+q))).trans_eq
  rw [total,visitCost]
  ring

variable (T : Port.Lists.Format N p t b) (small : b ≤ 2*N) (norm : Port.Lists.Canonical T)
    (good : R.Fits g) (x : g.Cut f cs)

def stage (H : Geometry) (k s : ℕ) :=
  frame R (R.atVertex fit T s x) (blank _) k (page H b x s 0)

include small norm good in
theorem visit_at :
    eval (visit R fit av room P i) (stage R fit T x H k i.val) =
      stage R fit T x H k (i.val+1) := by
  have lt := i.isLt.trans_le (span av).le
  have move := R.step fit T small norm good av _ lt x
  have send (s y) := glide_at (k := k) R _ _ _ s y move
  have a₁ := line_at R fit av room P i T small good x
  rw [adjacent,adjacent,next_line] at a₁
  simp only [visit,eval_append,stage]
  rw [snapshot_at,send,a₁,undo (send _ _),undo (snapshot_at R fit _ _),send]

include small norm good in
theorem outward_at :
    eval (outward R fit av room P) (stage R fit T x H k 0) =
      stage R fit T x H k (r+q) := by
  have h := Factor.run_at (visit R fit av room P) (stage R fit T x H k)
    (fun i => visit_at R fit av room P i T small norm good x)
  exact h.trans (congrArg (stage R fit T x H k) (span av))

include small norm good in
theorem expand_at :
    eval (expand R fit av room P)
      (frame R (R.atVertex fit T 0 x) (blank _) k (blank _)) =
    frame R (R.atVertex fit T 0 x) (blank _) k (Reserve.code H b x) := by
  have init : eval (pending R k) (frame R (R.atVertex fit T 0 x) (blank _) k (blank _)) =
      stage R fit T x H k 0 :=
    pending_at R H x _
  have last : page H b x (r+q) 0 = Reserve.code H b x := by rw [← span av,finish]
  have endAt := R.right_at fit av T small norm good 0 (r+q) (by omega) x
  rw [zero_add] at endAt
  rw [expand,eval_append,eval_append,init,outward_at R fit av room P T small norm good,stage,last]
  exact undo (glide_at _ _ _ _ _ _ endAt)

end Fourier.Staircase.Profile.EdgeScan.Stream
