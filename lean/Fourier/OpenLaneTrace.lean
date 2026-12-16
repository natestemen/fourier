import Fourier.OpenLaneColumn
import Fourier.PrimaryPattern

/-!
# Sewing the physical position equations through the pending columns

For every old label the final row permutation gives its destination.
For every hit the two inverse permutation entries give both of its
physical endpoints. The indices of these entries count only earlier
names of the same run.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Young Young.Cut Young.Cut.Panel UnitGrid Strip DiagramWindow Edge
variable {g : Geometry} {r q i j l m k n : ℕ}

def laneCols (g : Geometry) (C : ℕ → Lane) (j q : ℕ) :=
  ∏ t ∈ Finset.Ico j q, (C t).amp (g.sign (col t))

def entered (g : Geometry) (b : Mask m k) (i t : ℕ) :=
  g.boxCount b i (t+1) - g.boxCount b i t

structure LaneTrace (x : g.Seam r q j) (b : g.Pending q j) (P Q C : ℕ → Lane) : Prop where
  fixed : ∀ t < x.level 0, wire b t = t
  rows : ∀ i < r, (Q i).n = g.capacity (row i)
  cols : ∀ t, j ≤ t → t < q → (C t).n = g.capacity (col t)
  old : ∀ i < r, ∀ a < x.level (i+1) - x.level i,
    wire b (x.level i + (P i).pos a) = rowRank g i + (Q i).pos a
  fresh : ∀ t, j ≤ t → t < q → ∀ a < g.entered b 0 t,
    wire b (g.rank t + (C t).pos a) = g.boxCount b 0 t + a
  hit : ∀ t, j ≤ t → t < q → ∀ i < r, g.stripCount b i t < g.stripCount b i (t+1) →
    wire b (g.rank t + (C t).pos (g.entered b i t)) =
      rowRank g i + (Q i).pos (g.stripCount b i t)

private theorem reduce_fixed (e : m = n) (v : Mask m k → ℂ) (b : Mask n k)
    (nz : rebase e v b ≠ 0) (t : ℕ) (h : ∀ a, v a ≠ 0 → wire a t = t) : wire b t = t := by
  subst n
  exact h _ nz

variable (s : g.Opposite r q)
theorem first_low (x : g.Seam r q j) (hj : j < q)
    (b : g.Slots j) (nz : firstMask s hj x b ≠ 0) :
    x.level 0 ≤ (following s hj x).level 0 ∧ ∀ t < x.level 0, wire b t = t := by
  let u := g.openSeam r hj x
  have old : x.level 0 = (u.old 0).card := by
    rw [show u = _ from rfl,x.row_shapes hj];rfl
  rw [old,Seam.level_next s x hj (Nat.zero_le r)]
  refine ⟨u.start hj,fun t ht => ?_⟩
  exact reduce_fixed (u.rank_eq hj) (u.assignment s hj) b nz t fun a ha =>
    ((u.assignment_pattern s hj a).mp ha).fixed t ht

theorem trace_empty (x : g.Seam r q q) (b : g.Pending q q) (P : ℕ → Lane)
    (f : ∀ i < r, (P i).n = x.level (i+1) - x.level i) :
    LaneTrace x b P P P := by
  have trivial {k : ℕ} (e : k = 0) (u : Mask (g.rank q) k) : wire u = id := by
    subst k
    have he : u = emptyMask _ 0 := Subsingleton.elim (α := Unit) _ _
    rw [he,wire_emptyMask]
  have he := trivial (g.rest_end _) b
  have endpt (i : ℕ) (hi : i ≤ r) : x.level i = rowRank g i := Slice.row_card x hi
  refine ⟨by simp [he],?_,by intros;omega,?_,by intros;omega,by intros;omega⟩
  · intro i hi
    rw [f i hi,endpt _ hi,endpt _ hi.le,rowRank,Nat.add_sub_cancel_left]
  · intro i hi a _
    rw [he,endpt _ hi.le];rfl

theorem trace_join (x : g.Seam r q j) (hj : j < q)
    (c : g.Pending q (j+1)) (a : g.Slots j)
    (nz : future s hj.le x (g.joinMask hj (c,a)) ≠ 0)
    (P R Q C : ℕ → Lane) (D : Lane) (size : D.n = g.capacity (col j))
    (step : Movement r x.level (following s hj x).level P R D (wire a))
    (tail : LaneTrace (following s hj x) c R Q C) :
    LaneTrace x (g.joinMask hj (c,a)) P Q (Function.update C j D) := by
  let y := following s hj x
  let b := g.joinMask hj (c,a)
  have eq : wire b = wire c ∘ wire a := wire_join _ _ _
  have e := nz
  rw [future_first] at e
  obtain ⟨mono,fix⟩ := first_low s x hj a (right_ne_zero_of_mul e)
  have low (i : ℕ) (hi : i ≤ r) : g.boxCount b i j = x.level i :=
    box_level s x hj.le _ nz hi
  have top (i : ℕ) (hi : i ≤ r) : g.boxCount b i (j+1) = y.level i :=
    (box_join hj (Nat.lt_succ_self _) _ c a).trans
      (box_level s y hj c (left_ne_zero_of_mul e) hi)
  have previous (t : ℕ) (lt : j < t) (u : ℕ) :
      wire b (g.rank t + u) = wire c (g.rank t + u) := by
    rw [eq,Function.comp_apply]
    have bound : g.rank j + g.capacity (col j) ≤ g.rank t := g.rank_mono lt
    exact congrArg (wire c) (image_ge _ (bound.trans (Nat.le_add_right _ _)))
  have advance (i : ℕ) (reach : i < r) :
      x.level (i+1) - x.level i ≤ y.level (i+1) - y.level i := by
    · let u := g.openSeam r hj x
      have p : u.oldLength i = x.level (i+1) - x.level i := by
        rw [ColumnStart.oldLength,show u = _ from rfl,x.row_shapes hj];rfl
      rw [← p,show y = _ from rfl,Seam.level_next s x hj reach,
        Seam.level_next s x hj reach.le,ColumnStart.count,Nat.add_sub_cancel_left]
      exact (u.active_eq reach).symm ▸ Nat.le_add_right _ _
  refine ⟨?_,tail.rows,?_,?_,?_,?_⟩
  · intro t ht
    rw [eq,Function.comp_apply,fix _ ht]
    exact tail.fixed _ (ht.trans_le mono)
  · intro t lo up
    rcases lo.eq_or_lt with rfl|lt
    · rw [Function.update_self,size]
    rw [Function.update_of_ne lt.ne']
    exact tail.cols _ lt up
  · intro i hi a ha
    rw [eq,Function.comp_apply,step.old i hi a ha]
    exact tail.old _ hi _ (ha.trans_le (advance i hi))
  · intro t lo up
    rcases lo.eq_or_lt with rfl|lt
    · intro u hu
      rw [entered,top _ (Nat.zero_le r),low _ (Nat.zero_le r)] at hu
      rw [eq,Function.comp_apply,Function.update_self,congrArg (· + D.pos u) x.level_top.symm,step.head _ hu,
        low _ (Nat.zero_le r)]
      exact tail.fixed _ (by change _ < y.level 0;omega)
    · intro u hu
      rw [entered,box_join hj (lt.trans_le (Nat.le_succ _)),box_join hj lt] at hu
      rw [Function.update_of_ne lt.ne',previous t lt,box_join hj lt]
      exact tail.fresh t lt up u hu
  · intro t lo up i hi
    rcases lo.eq_or_lt with rfl|lt
    · intro hit
      rw [stripCount,stripCount,low _ hi,low _ hi.le,top _ hi,top _ hi.le] at hit
      rw [Function.update_self,eq,Function.comp_apply,entered,top _ hi.le,low _ hi.le,
        congrArg (· + D.pos (y.level i - x.level i)) x.level_top.symm,step.born i hi hit,stripCount,low _ hi,low _ hi.le]
      exact tail.old i hi _ hit
    · intro hit
      rw [strip_join hj lt,strip_join hj (lt.trans_le (Nat.le_succ _))] at hit
      rw [Function.update_of_ne lt.ne',previous t lt,entered,
        box_join hj (lt.trans_le (Nat.le_succ _)),box_join hj lt,strip_join hj lt]
      exact tail.hit t lt up i hi hit


theorem trace_sweep {j : ℕ} (x : g.Seam r q j) (hj : j ≤ q)
    (b : g.Pending q j) (nz : future s hj x b ≠ 0) (P : ℕ → Lane)
    (f : ∀ i < r, (P i).n = x.level (i+1) - x.level i) :
    ∃ Q C : ℕ → Lane, LaneTrace x b P Q C ∧
      g.laneRows Q r * g.laneCols C j q = future s hj x b * g.laneRows P r := by
  rcases hj.eq_or_lt with e|lt
  · subst j
    refine ⟨P,P,trace_empty x b P f,?_⟩
    simp [laneCols,future_end]
  obtain ⟨⟨c,a⟩,rfl⟩ := (g.joinMask lt).surjective b
  have prod := nz
  rw [future_first] at prod
  obtain ⟨R,D,size,t,wt⟩ := first_lanes s x lt a (right_ne_zero_of_mul prod) P f
  obtain ⟨Q,C,h,wh⟩ := trace_sweep (j := j+1) (following s lt x) lt c
    (left_ne_zero_of_mul prod) R t.size
  refine ⟨Q,Function.update C j D,trace_join s x lt c a nz P R Q C D size t h,?_⟩
  have e : g.laneCols (Function.update C j D) j q =
      D.amp (g.sign (col j)) * g.laneCols C (j+1) q := by
    rw [laneCols,Finset.prod_eq_prod_Ico_succ_bot lt,Function.update_self]
    refine congrArg (_ * ·) (Finset.prod_congr rfl fun u hu => ?_)
    rw [Function.update_of_ne (Nat.ne_of_gt (Finset.mem_Ico.mp hu).1)]
  rw [e,future_first,← mul_assoc, mul_right_comm (g.laneRows Q r),wh,
    mul_assoc,wt,mul_assoc]
termination_by q-j
decreasing_by omega

end Fourier.RectangleSchedule.Geometry
