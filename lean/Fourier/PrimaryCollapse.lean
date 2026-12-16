import Fourier.PrimaryRowsOnly

/-!
# Closed central formula with no sum over matchings

There is one skew matrix element, the old column chain is copied, and
the pending table is permuted with its physical parity. No assignment,
physical matching or endpoint Fourier inverse is needed in the result.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young Young.Cut Young.Cut.Panel UnitGrid Edge Packet
variable {g h : Geometry} {r q : ℕ} {Z : Plan r}
    (s : g.Opposite r q) (t : h.Opposite r q)
    (x : g.OpenInput r q) (y : h.OpenInput r q)
    (e : Exchanged g h Z q) (hl : g.left = h.left) (hr : g.right = h.right)
    (hd : g.rest q 0 = h.rest q 0) (hk : chain x 0 = chain y 0)
    {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)
    (f : Operation h.left)

def rowKernel (Z : Plan r) :=
  let Q := reference (chain y 0)
  let v := fun Y : Fill h.left =>
    if Young.StripSeed.Extends Q Y then g.rowWave (EndSpace.inputRows x) r Y else 0
  ∑ Y, conj (rowState y Q Y) * f (active x hl Z) v Y

def stripped (Z : Plan r) :=
  if identical x y then charge x y Z * rowKernel x y hl f Z else 0

theorem rowKernel_eq (Z : Plan r) :
    rowAct t y (source s x y hl hr hd hk) f (active x hl Z) = rowKernel x y hl f Z := by
  unfold rowAct rowKernel Packet.rows
  simp only [source_row,rowState_eq]
  rfl

theorem moved_sum (P : Plan (h.left.card+h.rest q 0))
    (u : Packet h.left h.right (chain y 0) (h.rest q 0)) :
    movedEntry t y P u f =
      ∑ b, scalar t y u * (u.assign b * (conj (assignment t y (move P.perm b)) *
        rowAct t y u f (P.onList (slot b)))) := by
  rw [movedEntry,← Finset.mul_sum,u.restrict_sum]
  simp only [mul_assoc]
  rfl

variable (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
  (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)

include plan hs ht vs vt in
theorem collapse_term (b : g.Pending q 0) :
    let u := source s x y hl hr hd hk
    let a := imageMask e b
    scalar t y u * (u.assign a * (conj (assignment t y (move P.perm a)) *
      rowAct t y u f (P.onList (slot a)))) =
      stripped x y hl f Z * (conj (raw s x b) * raw s x b) := by
  dsimp only
  rw [source_assign s x y hl hr hd hk e]
  by_cases off : assignment s x b = 0
  · simp [← raw_eq,off]
  rw [active_exact s x e hl plan b off,rowKernel_eq,scalar]
  rw [mul_assoc,← mul_assoc (assignment s x b),← mul_assoc (multiplicity y : ℂ),
    charge_term s t x y e plan hs ht vs vt]
  by_cases live : charge x y Z = 0
  · simp [stripped,live]
  have sign : ∀ i < q, g.sign (col i) = h.sign (col i) :=
    fun i hi => (vs i hi).trans (vt i hi).symm
  rw [column_copy s t x y hl hr hd hk _ sign (charge_sizes s t x y e live),stripped]
  split <;> simp
  ring

include e plan hs ht vs vt in
theorem collapse :
    centralEntry t y P ((data s x).transport hl hr hd) f = stripped x y hl f Z := by
  rw [centralEntry]
  split
  · rename_i same
    change movedEntry t y P (source s x y hl hr hd same) f = _
    rw [moved_sum,← Equiv.sum_comp (imageMask e)]
    simp_rw [collapse_term s t x y e hl hr hd same plan f hs ht vs vt]
    erw [← Finset.mul_sum,raw_norm s x,mul_one]
  · rename_i ne
    exact (if_neg (fun h : identical x y => ne (h 0 (Nat.zero_le q)))).symm

end Fourier.RectangleSchedule.Geometry.Inbound
