import Fourier.OpenPacking

/-!
# Exact normalization in terms of active margins

The number of sorted masks times the two products of old-slot
factorials equals the product of all active-run factorials. In
particular the signed matching is uniform on precisely the two
independent shuffle choices, with no additional matching factor.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Young.Cut.Panel Edge DiagramWindow InputStrip
variable {g : Geometry} {m n k h i j r q : ℕ} (s : g.Opposite r q)

private theorem placement_card (hit : h = k ∨ h = k+1) :
    Fintype.card (Placement k h) * k.factorial = h.factorial := by
  rcases hit with rfl|rfl
  · have e : Fintype.card (Placement h h) = 1 :=
      Fintype.card_eq_one_iff.mpr ⟨Placement.plain,fun a => by cases a;rfl⟩
    rw [e,one_mul]
  · rw [← Fintype.card_congr (Placement.starred k),Fintype.card_fin,Nat.factorial_succ]

theorem ColumnStart.stage_card (x : g.ColumnStart r q j) (hj : j < q) (hi : i ≤ r) :
    Fintype.card (x.stage s hj i hi).Index * (∏ t ∈ Finset.range i, (x.oldLength t).factorial) =
      ∏ t ∈ Finset.range i, (x.active t).factorial := by
  induction i with
  | zero =>
    change Fintype.card Unit * _ = _
    simp
  | succ i ih =>
    let h := Nat.le_of_lt hi
    change Fintype.card ((x.stage s hj i h).Index × Placement (x.oldLength i) (x.active i)) * _ = _
    rw [Fintype.card_prod,Finset.prod_range_succ,Finset.prod_range_succ,mul_mul_mul_comm,
      ih h,placement_card (x.hit hi)]

def Seam.rowFactor (x : g.Seam r q j) :=
  ∏ i ∈ Finset.range r, (x.level (i+1) - x.level i).factorial

def rowFactor (g : Geometry) (r : ℕ) := ∏ i ∈ Finset.range r, (g.capacity (row i)).factorial

def colFactor (g : Geometry) (q j : ℕ) := ∏ i ∈ Finset.Ico j q, (g.capacity (col i)).factorial

private theorem same_space (e : m = n) (u : Young.Cut.Mask m k → ℂ) :
    Fintype.card (Occupied (rebase e u)) = Fintype.card (Occupied u) := by subst n;rfl

theorem first_card (x : g.Seam r q j) (hj : j < q) :
    Fintype.card (Occupied (firstMask s hj x)) * x.rowFactor =
      (following s hj x).rowFactor * (g.capacity (col j)).factorial := by
  let y := g.openSeam r hj x
  have after : (following s hj x).rowFactor =
      ∏ i ∈ Finset.range r, (y.active i).factorial := by
    refine Finset.prod_congr rfl fun i hi => ?_
    have h := Finset.mem_range.mp hi
    rw [Seam.level_next s x hj h,Seam.level_next s x hj h.le,
      ColumnStart.count,Nat.add_sub_cancel_left]
  have before : x.rowFactor = ∏ i ∈ Finset.range r, (y.oldLength i).factorial := by
    unfold y ColumnStart.oldLength
    rw [x.row_shapes hj]
    rfl
  rw [firstMask,same_space,← Fintype.card_congr (y.sampler s hj).supportEquiv,after,before]
  change Fintype.card ((y.stage s hj r le_rfl).Index × GroupN (g.capacity (col j))) * _ = _
  rw [Fintype.card_prod,mul_right_comm,y.stage_card s hj le_rfl]
  simp [GroupN,Fintype.card_perm]

private theorem product_card {A B C : Type} [Fintype A] [Fintype B] [Fintype C]
    (e : A × B ≃ C) (u : A → ℂ) (v : B → ℂ) (w : C → ℂ)
    (eq : ∀ a b, w (e (a,b)) = u a * v b) :
    Fintype.card (Occupied w) = Fintype.card (Occupied u) * Fintype.card (Occupied v) := by
  let f : Occupied u × Occupied v → Occupied w := fun z =>
    ⟨e (z.1.val,z.2.val),by rw [eq];exact mul_ne_zero z.1.property z.2.property⟩
  have bij : Function.Bijective f := by
    constructor
    · intro a b h
      have he := Prod.mk.inj (e.injective (congrArg Subtype.val h))
      exact Prod.ext (Subtype.ext he.1) (Subtype.ext he.2)
    · rintro ⟨z,hz⟩
      obtain ⟨⟨a,b⟩,rfl⟩ := e.surjective z
      rw [eq] at hz
      exact ⟨(⟨a,left_ne_zero_of_mul hz⟩,⟨b,right_ne_zero_of_mul hz⟩),rfl⟩
  rw [← Fintype.card_congr (Equiv.ofBijective f bij),Fintype.card_prod]

private theorem last_card (e : k = 0) (v : Young.Cut.Mask m k → ℂ) (one : ∀ b, v b = 1) :
    Fintype.card (Occupied v) = 1 := by
  subst k
  exact Fintype.card_eq_one_iff.mpr ⟨⟨(),by rw [one];exact one_ne_zero⟩,
    fun a => Subtype.ext (Subsingleton.elim (α := Unit) _ _)⟩

theorem future_card {j : ℕ} (x : g.Seam r q j) (hj : j ≤ q) :
    Fintype.card (Occupied (future s hj x)) * x.rowFactor = g.rowFactor r * g.colFactor q j := by
  rcases hj.eq_or_lt with e|lt
  · subst j
    rw [last_card (g.rest_end q) _ (future_end s x),one_mul,colFactor]
    simp only [Finset.Ico_self,Finset.prod_empty,mul_one]
    refine Finset.prod_congr rfl fun i hi => ?_
    have h := Finset.mem_range.mp hi
    rw [Seam.level,Seam.level,Slice.row_card x h,Slice.row_card x h.le,rowRank,Nat.add_sub_cancel_left]
  have ce : g.colFactor q j = (g.capacity (col j)).factorial * g.colFactor q (j+1) :=
    Finset.prod_eq_prod_Ico_succ_bot lt _
  rw [product_card (g.joinMask lt) _ _ _ (future_first s lt x),mul_assoc,first_card s x lt,
    ← mul_assoc,future_card (j := j+1) _ lt,ce]
  ac_rfl
termination_by q-j
decreasing_by omega

namespace Inbound
open EndSpace Strip
variable (x : g.OpenInput r q) (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

def oldRowFactor :=
  ∏ i ∈ Finset.range r, ((inputRows x (i+1)).card - (inputRows x i).card).factorial

include uniform in
theorem sorted_card :
    Fintype.card (Sorted s x) * (oldRowFactor x * multiplicity x) =
      g.rowFactor r * g.colFactor q 0 := by
  have h := future_card s (g.firstSeam r q x) (Nat.zero_le q)
  have eq : Fintype.card (Occupied (future s (Nat.zero_le q) (g.firstSeam r q x))) =
      Fintype.card (sampler s x).Seed :=
    (Fintype.card_congr (sampler s x).supportEquiv).symm
  rw [eq,draw_card s x d uniform] at h
  have first : (g.firstSeam r q x).rowFactor = oldRowFactor x := by
    simp only [Seam.rowFactor,Seam.level,firstSeam,transport_shapes,Nat.add_zero,
      oldRowFactor,inputRows]
  rw [first] at h
  exact (by ac_rfl : _ = Fintype.card (Sorted s x) * multiplicity x * oldRowFactor x).trans h

include uniform in
theorem matching_square (a : Sorted s x) :
    ((g.rowFactor r * g.colFactor q 0 : ℕ) : ℂ) *
      (conj (normalizedMatching s x a.val.val) * normalizedMatching s x a.val.val) =
      ((oldRowFactor x * multiplicity x : ℕ) : ℂ) := by
  rw [← sorted_card s x d uniform,Nat.cast_mul,mul_comm (Fintype.card (Sorted s x) : ℂ),
    mul_assoc,sorted_flat s x d uniform,mul_one]

end Inbound
end Fourier.RectangleSchedule.Geometry
