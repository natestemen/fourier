import Fourier.OpenLaneStage

/-!
# One signed column in named row and column coordinates

Every nonzero assignment has an actual column permutation and extends
the current row permutations. These coordinates determine both the
matched and unmatched entries and carry exactly the assignment weight.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Young Young.Cut Young.SignedInduction UnitGrid Strip DiagramWindow InputStrip Edge
variable {g : Geometry} {r q i j l m k n : ℕ}

structure Movement (r : ℕ) (L H : ℕ → ℕ) (P Q : ℕ → Lane) (C : Lane)
    (f : ℕ → ℕ) : Prop where
  size : ∀ i < r, (Q i).n = H (i+1) - H i
  old : ∀ i < r, ∀ t < L (i+1) - L i,
    f (L i + (P i).pos t) = H i + (Q i).pos t
  born : ∀ i < r, L (i+1) - L i < H (i+1) - H i →
    f (L r + C.pos (H i - L i)) = H i + (Q i).pos (L (i+1) - L i)
  head : ∀ t < H 0 - L 0, f (L r + C.pos t) = L 0 + t

namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

theorem record_pending (z : x.Choices s hj) (t : ℕ) (ht : t < g.capacity (col j)) :
    wire (x.record s hj z) ((x.old r).card + image z.2⁻¹ t) =
      image ((x.stage s hj r le_rfl).perm z.1) ((x.old r).card + t) := by
  let A := tailBand (x.old r).card (g.capacity (col j))
  let i : Fin (g.capacity (col j)) := ⟨t,ht⟩
  have eq : image (A.embed z.2) ((x.old r).card + image z.2⁻¹ t) = (x.old r).card + t := by
    rw [show image z.2⁻¹ t = (z.2⁻¹ i).val from image_at _ i]
    change image (A.embed z.2) (A.slot (z.2⁻¹ i)).val = (A.slot i).val
    rw [image_at,show A.embed z.2 (A.slot (z.2⁻¹ i)) = A.slot (z.2 (z.2⁻¹ i)) from
      Equiv.Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) _]
    simp
  rw [record,wire_rename _ (tail_fixed _),Function.comp_apply,eq,wire,
    base_readMask _ _ ((x.stage s hj r le_rfl).sorted z.1),image_recast]

theorem lanes (b : Mask (x.old r).card (g.capacity (col j)))
    (nz : x.assignment s hj b ≠ 0) (P : ℕ → Lane)
    (fit : ∀ i < r, (P i).n = x.oldLength i) :
    ∃ (Q : ℕ → Lane) (C : Lane), C.n = g.capacity (col j) ∧
      Movement r (fun i => (x.old i).card) x.count P Q C (wire b) ∧
      g.laneRows Q r * C.amp (g.sign (col j)) = x.assignment s hj b * g.laneRows P r := by
  obtain ⟨z,rfl,_⟩ := (x.assignment_iff s hj b).mp nz
  obtain ⟨Q,step,w⟩ := x.stage_map s hj le_rfl z.1 P fit
  let C : Lane := ⟨_,z.2⟩
  have last : x.pending r = g.capacity (col j) := by
    rw [pending,x.length_eq s hj,Nat.add_sub_cancel_left]
  refine ⟨Q,C,rfl,⟨?_,?_,?_,?_⟩,?_⟩
  · intro i hi
    rw [step.size i hi,count,Nat.add_sub_cancel_left]
  · intro i hi t ht
    have h : (x.old i).card + (P i).pos t < (x.old r).card := by
      refine lt_of_lt_of_le ?_ (x.old_mono hi le_rfl)
      rw [x.oldLen hi]
      exact Nat.add_lt_add_left (((P i).lt ((fit i hi).symm ▸ ht)).trans_eq (fit i hi)) _
    exact (x.record_old s hj z _ h).trans (step.old i hi t ht)
  · intro i hi hit
    rw [count,Nat.add_sub_cancel_left] at hit
    have h := (x.pending_hit hj hi hit).trans_le ((x.pending_mono hi le_rfl).trans_eq last)
    exact (x.record_pending s hj z _ h).trans (step.born i hi hit)
  · intro t ht
    have h := (x.pending_mono (Nat.zero_le r) le_rfl).trans_eq last
    exact (x.record_pending s hj z _ (lt_of_lt_of_le ht h)).trans (step.head t ht)
  · rw [w,assignment_record,weight,Complex.ofReal_mul,Complex.ofReal_div,mul_right_comm]
    rfl

end ColumnStart

private theorem first_resize (e : m = n) (v : Mask m k → ℂ) (b : Mask n k) (nz : rebase e v b ≠ 0)
    (F : (ℕ → ℕ) → ℂ → Prop) (h : ∀ a, v a ≠ 0 → F (wire a) (v a)) :
    F (wire b) (rebase e v b) := by
  subst n
  exact h _ nz

theorem first_lanes (s : g.Opposite r q) (x : g.Seam r q j) (hj : j < q)
    (b : g.Slots j) (nz : firstMask s hj x b ≠ 0) (P : ℕ → Lane)
    (fit : ∀ i < r, (P i).n = x.level (i+1) - x.level i) :
    ∃ (Q : ℕ → Lane) (C : Lane), C.n = g.capacity (col j) ∧
      Movement r x.level (following s hj x).level P Q C (wire b) ∧
      g.laneRows Q r * C.amp (g.sign (col j)) = firstMask s hj x b * g.laneRows P r := by
  let u := g.openSeam r hj x
  have old : (fun i => (u.old i).card) = x.level := by
    rw [show u = _ from rfl,x.row_shapes hj];rfl
  have high (i : ℕ) (hi : i ≤ r) : (following s hj x).level i = u.count i :=
    Seam.level_next s x hj hi
  apply first_resize (u.rank_eq hj) (u.assignment s hj) b nz (fun f c =>
    ∃ (Q : ℕ → Lane) (C : Lane), C.n = g.capacity (col j) ∧
      Movement r x.level (following s hj x).level P Q C f ∧
      g.laneRows Q r * C.amp (g.sign (col j)) = c * g.laneRows P r)
  intro a na
  have ok : ∀ i < r, (P i).n = u.oldLength i := by
    intro i hi
    rw [fit i hi,← old];rfl
  obtain ⟨Q,C,size,h,weight⟩ := u.lanes s hj a na P ok
  rw [old] at h
  refine ⟨Q,C,size,⟨?_,?_,?_,?_⟩,weight⟩
  · intro i hi
    rw [high _ hi,high _ hi.le];exact h.size _ hi
  · intro i hi t ht
    rw [high _ hi.le];exact h.old _ hi t ht
  · intro i hi
    rw [high _ hi,high _ hi.le];exact h.born _ hi
  · rw [high _ (Nat.zero_le r)];exact h.head

end Fourier.RectangleSchedule.Geometry
