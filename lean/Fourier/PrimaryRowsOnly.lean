import Fourier.PrimarySpectators

/-!
# A single active plan and norm coefficient

Every nonzero mask gives the same row operation. Multiplying its two
assignment amplitudes by the old multiplicity cancels both old-name
normalizations. What remains is the pending parity times one term of
the normalized input mass.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young Young.Cut Young.Cut.Panel UnitGrid Edge Packet
variable {g h : Geometry} {r q : ℕ} {Z : Plan r}
    (s : g.Opposite r q) (t : h.Opposite r q)
    (x : g.OpenInput r q) (y : h.OpenInput r q)
    (e : Exchanged g h Z q) (hl : g.left = h.left)
    {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)

def active (x : g.OpenInput r q) (hl : g.left = h.left) (Z : Plan r) : Plan h.left.card :=
  let A := (g.firstSeam r q x).bands.physical Z
  ⟨A.a,A.b,A.c,A.ab,A.bc,A.fit.trans_eq (congrArg YoungDiagram.card hl)⟩

include plan in
theorem active_exact (b : g.Pending q 0) (nz : assignment s x b ≠ 0) :
    P.onList (slot (imageMask e b)) = active x hl Z := by
  have one {i : ℕ} (hi : i ≤ r) :
      prior (slot (imageMask e b)) (rowRank g i) = (g.firstSeam r q x).bands.cut i := by
    rw [imageMask,change_prior]
    exact future_prior s _ _ hi b (show raw s x b ≠ 0 by
      rw [← raw_eq];exact mul_ne_zero (scale_ne x) nz)
  simp only [Plan.onList,plan.a,plan.b,plan.c,one Z.fit,one (Z.bc.trans Z.fit),
    one (Z.ab.trans (Z.bc.trans Z.fit))]
  rfl

theorem scale_equal (sizes : ∀ i ≤ q, (chain x i).card = (chain y i).card) :
    scale x 0 = scale y 0 := by
  refine Finset.prod_congr rfl fun i hi => ?_
  have h := (Finset.mem_Ico.mp hi).2
  rw [old,old,sizes _ h,sizes _ h.le]

variable (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
  (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)

include plan hs ht vs vt in
theorem charge_term (b : g.Pending q 0) :
    (multiplicity y : ℂ) * (assignment s x b *
        conj (assignment t y (move P.perm (imageMask e b)))) =
      charge x y Z * (conj (raw s x b) * raw s x b) := by
  by_cases off : assignment s x b = 0
  · simp [← raw_eq,off]
  have nz : raw s x b ≠ 0 := by rw [← raw_eq]; exact mul_ne_zero (scale_ne x) off
  have law := raw_move s t x y e plan hs ht vs vt b nz
  by_cases vanish : charge x y Z = 0
  · rw [vanish,zero_mul,← raw_eq] at law
    have zero := (mul_eq_zero.mp law).resolve_left (scale_ne y)
    erw [zero,map_zero,mul_zero,mul_zero,vanish,zero_mul]
  have same := scale_equal x y (charge_sizes s t x y e vanish)
  calc
    _ = raw s x b * conj (raw t y (move P.perm (imageMask e b))) := by
      rw [← scale_sq,← raw_eq,← raw_eq,same,map_mul,scale_conj]
      ring
    _ = _ := by rw [law,map_mul,charge_conj];ring

end Fourier.RectangleSchedule.Geometry.Inbound
