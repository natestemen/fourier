import Fourier.StaircaseSweepTag

/-!
# Section-by-section evaluation of an addressed crossing

The particle workspace occupies the first q wires. The code for the
spectator occupies the remaining wires, unchanged through the walk.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Site
open CliffordT RectangleSchedule.UnitGrid.Chunks.Binary

variable {b q : ℕ} (S : Site b)

def fullSize (b q : ℕ) := q + tagBits b

def stamp (q : ℕ) (z : S.Live) : Bits q ↪ Bits (fullSize b q) where
  toFun x := Fin.append x (S.tag z)
  inj' := fun _ _ h => (pieces h).1

def join (v : S.Joint q) : State (fullSize b q) :=
  ∑ z, Code.encode (S.stamp q z) (v.ofLp z)

variable (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (small : S.todo.length ≤ bitReserve b)

include bal small in
theorem disjoint (z u : S.Live) (x y : Bits q) (h : S.stamp q z x = S.stamp q u y) :
    z = u ∧ x = y :=
  ⟨S.tag_injective bal small (pieces h).2,(pieces h).1⟩

include bal small in
theorem present (v : S.Joint q) (z : S.Live) (x : Bits q) :
    S.join v (S.stamp q z x) = v.ofLp z x := by
  rw [join,WithLp.ofLp_sum,Finset.sum_apply,Fintype.sum_eq_single z]
  · exact Code.present _ _ _
  · intro u ne
    refine Code.outside _ _ _ ?_
    rintro ⟨y,h⟩
    exact ne (S.disjoint bal small u z y x h).1

def address (q : ℕ) (a : S.Live × Bits q) := S.stamp q a.1 a.2

theorem absent (v : S.Joint q) (x : Bits (fullSize b q))
    (h : x ∉ Set.range (S.address q)) : S.join v x = 0 := by
  rw [join,WithLp.ofLp_sum,Finset.sum_apply]
  refine Finset.sum_eq_zero fun z _ => Code.outside _ _ _ ?_
  rintro ⟨y,e⟩
  exact h ⟨(z,y),e⟩

include bal small in
set_option maxHeartbeats 1000000 in
theorem join_dist (v w : PiLp 2 (fun _ : S.Live => State q)) :
    dist (S.join v) (S.join w) = dist v w := by
  apply (sq_eq_sq₀ dist_nonneg dist_nonneg).mp
  rw [EuclideanSpace.dist_sq_eq,PiLp.dist_sq_eq_of_L2]
  have inj : Function.Injective (S.address q) := by
    rintro ⟨z,x⟩ ⟨u,y⟩ e
    exact Prod.ext (S.disjoint bal small z u x y e).1 (S.disjoint bal small z u x y e).2
  have h : (∑ a : S.Live × Bits q, dist (v.ofLp a.1 a.2) (w.ofLp a.1 a.2) ^ 2) =
      ∑ x, dist (S.join v x) (S.join w x) ^ 2 := by
    apply Fintype.sum_of_injective _ inj
    · intro x off
      rw [S.absent v x off,S.absent w x off,dist_self]
      norm_num
    · intro a
      rw [address,S.present bal small,S.present bal small]
  rw [← h,Fintype.sum_prod_type]
  exact Finset.sum_congr rfl fun z _ => (EuclideanSpace.dist_sq_eq (v.ofLp z) (w.ofLp z)).symm

def Runs (U : Circuit (fullSize b q)) (u : S.Live → Circuit q) :=
  ∀ z x, eval U (Code.encode (S.stamp q z) x) = Code.encode (S.stamp q z) (eval (u z) x)

theorem run (U : Circuit (fullSize b q)) (u : S.Live → Circuit q)
    (h : S.Runs U u) (v : S.Joint q) :
    eval U (S.join v) = S.join (act (q := q) (fun z => eval (u z)) v) := by
  rw [join,map_sum,join]
  exact Finset.sum_congr rfl fun z _ => h _ _

end Fourier.Staircase.Sweep.Site
