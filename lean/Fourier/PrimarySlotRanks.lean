import Fourier.PrimarySlotsTest
import Fourier.OpenSampler
import Fourier.PrimaryBind

/-!
# Row cuts read directly on any seam

On every mask in the future support, the surviving rank at a physical
row cut is the size of the corresponding diagram of the current seam.
In particular it is independent of all future placement orders.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Young.Cut.Panel Edge
variable {g : Geometry} {i j r q n m k : ℕ} (s : g.Opposite r q)

def Seam.level (x : g.Seam r q j) (i : ℕ) := (x.shape (r-i+j)).card

theorem Seam.level_mono (x : g.Seam r q j) (hj : j ≤ q) {l : ℕ} (lo : l ≤ i) (hi : i ≤ r) :
    x.level l ≤ x.level i := by
  rcases hj.eq_or_lt with h|h
  · subst j
    rw [Seam.level,Seam.level,Slice.row_card x hi,Slice.row_card x (lo.trans hi)]
    exact rowRank_mono _ lo
  · have eq := (g.openSeam r h x).old_mono lo hi
    rw [x.row_shapes h] at eq
    exact eq

theorem Seam.level_top (x : g.Seam r q j) : x.level r = g.rank j := by
  rw [level,Nat.sub_self,zero_add,x.rank_eq]

theorem Seam.level_next (x : g.Seam r q j) (hj : j < q) (hi : i ≤ r) :
    (following s hj x).level i = (g.openSeam r hj x).count i :=
  (following_unchanged s hj x).emitted_size hi

private theorem rebase_row (f : Young.Cut.Mask m k → ℂ) (e : m = n) (b : Young.Cut.Mask n k)
    (nz : rebase e f b ≠ 0) (P : (ℕ → ℕ) → Prop)
    (h : ∀ a, f a ≠ 0 → P (wire a)) : P (wire b) := by
  subst n;exact h _ nz

theorem first_test (x : g.Seam r q j) (hj : j < q) (hi : i ≤ r) (b : g.Slots j)
    (nz : firstMask s hj x b ≠ 0) (t : ℕ) (ht : t < g.rank j) :
    wire b t < (following s hj x).level i ↔ t < x.level i := by
  let u := g.openSeam r hj x
  rw [Seam.level_next _ _ _ hi]
  apply rebase_row (u.assignment s hj) (u.rank_eq hj) b nz
    (fun f => f t < u.count i ↔ t < x.level i)
  intro a ha
  have e : x.level i = (u.old i).card := by rw [show u = _ from rfl,x.row_shapes hj];rfl
  rw [e]
  exact u.assignment_test s hj a ha hi t (ht.trans_eq (u.rank_eq hj).symm)

private theorem empty_wire (e : k = 0) (a : Young.Cut.Mask m k) : wire a = id := by
  subst k
  have h : a = emptyMask m 0 := Subsingleton.elim (α := Unit) _ _
  rw [h,wire_emptyMask]

theorem future_test {j : ℕ} (x : g.Seam r q j) (hj : j ≤ q) (hi : i ≤ r) (b : g.Pending q j)
    (nz : future s hj x b ≠ 0) (t : ℕ) (ht : t < g.rank j) :
    wire b t < rowRank g i ↔ t < x.level i := by
  rcases hj.eq_or_lt with h|lt
  · subst j
    rw [empty_wire (g.rest_end q),Seam.level,Slice.row_card x hi];rfl
  obtain ⟨⟨c,a⟩,rfl⟩ := (g.joinMask lt).surjective b
  rw [future_first] at nz
  have e : wire (g.joinMask lt (c,a)) = wire c ∘ wire a := wire_join _ _ _
  have bound : wire a t < g.rank (j+1) :=
    image_lt _ (ht.trans_le (Nat.le_add_right _ _))
  rw [e,Function.comp_apply,future_test (following s lt x) lt hi c
    (left_ne_zero_of_mul nz) _ bound]
  exact first_test s x lt hi a (right_ne_zero_of_mul nz) t ht
termination_by q-j
decreasing_by omega

theorem future_prior (x : g.Seam r q j) (hj : j ≤ q) (hi : i ≤ r) (b : g.Pending q j)
    (nz : future s hj x b ≠ 0) :
    prior (Young.Cut.slot b) (rowRank g i) = x.level i := by
  have high : x.level i ≤ g.rank j := (x.level_mono hj hi le_rfl).trans_eq x.level_top
  have eq (a : Fin (g.rank j)) :
      a.val < prior (Young.Cut.slot b) (rowRank g i) ↔ a.val < x.level i := by
    rw [prior_iff (Young.Cut.slots_increasing b),← wire_slot,future_test s x hj hi b nz _ a.isLt]
  apply le_antisymm
  · by_contra! bad
    exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le (prior_le _ _)⟩).mp bad)
  · by_contra! bad
    exact (Nat.lt_irrefl _) ((eq ⟨_,bad.trans_le high⟩).mpr bad)

namespace Inbound
theorem active_prior (x : g.OpenInput r q) (hi : i ≤ r) (b : (data s x).Support) :
    prior (Young.Cut.slot b.val) (rowRank g i) = (EndSpace.inputRows x i).card := by
  have nz : raw s x b.val ≠ 0 := by
    rw [← raw_eq];exact mul_ne_zero (scale_ne x) b.property
  erw [future_prior s _ (Nat.zero_le q) hi b.val nz,Seam.level,firstSeam,transport_shapes]
  rfl

end Inbound
end Fourier.RectangleSchedule.Geometry
