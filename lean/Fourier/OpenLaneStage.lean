import Fourier.OpenLane

/-!
# The position formula inside a chronological column

The old labels in each row follow the inverse of its enlarged
permutation. The unmatched names of this column precede its hits,
which are ranked by incident row.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Young UnitGrid Strip DiagramWindow InputStrip Edge
variable {g : Geometry} {r q i j l : ℕ}

def laneRows (g : Geometry) (P : ℕ → Lane) (i : ℕ) :=
  ∏ t ∈ Finset.range i, (P t).amp (g.sign (row t))

namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

def pending (i : ℕ) := x.count i - (x.old i).card

theorem pending_mono (le : l ≤ i) (hi : i ≤ r) : x.pending l ≤ x.pending i := by
  induction i,le using Nat.le_induction with
  | base => exact le_rfl
  | succ i _ ih =>
    refine (ih (by omega)).trans ?_
    rw [pending,pending,count,x.oldLen hi,x.active_eq hi]
    omega

include hj in
theorem pending_hit (hi : i < r) (hit : x.oldLength i < x.active i) :
    x.pending i < x.pending (i+1) := by
  have := x.fit hj hi.le
  rw [pending,pending,count,x.oldLen hi]
  omega

structure StageMap (i : ℕ) (P Q : ℕ → Lane) (f : ℕ → ℕ) : Prop where
  size : ∀ l < i, (Q l).n = x.active l
  old : ∀ l < i, ∀ t < x.oldLength l,
    f ((x.old l).card + (P l).pos t) = x.count l + (Q l).pos t
  born : ∀ l < i, x.oldLength l < x.active l →
    f ((x.old i).card + x.pending l) = x.count l + (Q l).pos (x.oldLength l)
  head : ∀ t < x.pending 0, f ((x.old i).card + t) = (x.old 0).card + t

theorem stage_map (hi : i ≤ r) (z : (x.stage s hj i hi).Index)
    (P : ℕ → Lane) (fit : ∀ l < i, (P l).n = x.oldLength l) :
    ∃ Q : ℕ → Lane, x.StageMap i P Q (image ((x.stage s hj i hi).perm z)) ∧
      g.laneRows Q i = (x.draw s hj i hi z : ℂ) * g.laneRows P i := by
  induction i with
  | zero =>
    refine ⟨P,⟨by simp,by simp,by simp,?_⟩,?_⟩
    · intro t _
      change image (1 : GroupN x.live.card) _ = _
      rw [image_id];rfl
    · simp [draw]
  | succ i ih =>
    let lo : i ≤ r := Nat.le_of_lt hi
    let u : (x.stage s hj i lo).Index × Placement (x.oldLength i) (x.active i) := z
    let p := (x.stage s hj i lo).perm u.1
    let v := u.2
    let e := fit i (Nat.lt_succ_self i)
    obtain ⟨Q,h,w⟩ := ih lo u.1 (fun l hl => fit l (by omega))
    let R := Function.update Q i ((P i).add e v)
    let f := image (Placement.run (x.fit hj lo) (x.oldLen hi) p v)
    have update : R i = (P i).add e v := Function.update_self _ _ _
    have prior (l : ℕ) (h : l < i) : R l = Q l := Function.update_of_ne h.ne _ _
    refine ⟨R,show x.StageMap (i+1) P R f from ⟨?_,?_,?_,?_⟩,?_⟩
    · intro l hl
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hl) with rfl|lt
      · rw [update];rfl
      rw [prior l lt,h.size l lt]
    · intro l hl t ht
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hl) with rfl|lt
      · rw [update]
        exact Lane.old _ _ _ _ _ _ _ ht
      rw [prior l lt]
      have inside : (x.old l).card + (P l).pos t < (x.old i).card := by
        refine lt_of_lt_of_le ?_ (x.old_mono lt lo)
        rw [x.oldLen (lt.trans_le lo)]
        exact Nat.add_lt_add_left (((P l).lt ((fit l hl).symm ▸ ht)).trans_eq (fit l hl)) _
      exact (run_prior _ _ _ _ inside).trans (h.old l lt t ht)
    · intro l hl hit
      rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hl) with rfl|lt
      · rw [update]
        exact Lane.born _ _ _ _ _ _ hit
      rw [prior l lt]
      have bound := (x.pending_hit hj (lt.trans_le lo) hit).trans_le (x.pending_mono lt lo)
      exact (Lane.earlier _ _ _ _ _ bound).trans (h.born l lt hit)
    · intro t ht
      exact (Lane.earlier _ _ _ _ _ (ht.trans_le (x.pending_mono (Nat.zero_le i) lo))).trans
        (h.head t ht)
    · have ext : g.laneRows R i = g.laneRows Q i :=
        Finset.prod_congr rfl fun l hl => by rw [prior l (Finset.mem_range.mp hl)]
      change g.laneRows R (i+1) =
        ((v.weight (g.sign (row i)) * x.draw s hj i lo u.1 : ℝ) : ℂ) * g.laneRows P (i+1)
      have snoc (X : ℕ → Lane) :
          g.laneRows X (i+1) = g.laneRows X i * (X i).amp (g.sign (row i)) :=
        Finset.prod_range_succ _ _
      rw [snoc,snoc,ext,w,update,Lane.add_amp,Complex.ofReal_mul]
      ring

end ColumnStart
end Fourier.RectangleSchedule.Geometry
