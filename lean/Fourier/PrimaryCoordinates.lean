import Fourier.PrimaryContraction

/-!
# Running the two rectangles on seam coordinates alone

Decode the incoming signed words, run the inverse rectangle, contract
the center, run the second rectangle and re-encode. There is no suffix
transform or hidden earlier Fourier transform in these coordinates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.EndSpace Edge Layout

variable {g h : Geometry} {r s q N n k m j b : ℕ}

namespace Port
variable (p : Port g r q N n k)

def read (z : Label N → ℂ) :=
  (onEnds p.signs).symm (Wave.read endProfile (moveLabel p.total.symm z))

def emit (v : g.Ends × g.OpenInput r q → ℂ) :=
  moveLabel p.total (boundaryOutput (onEnds p.signs v))

theorem extract_read (z : Label N → ℂ) :
    p.extract z = moveMask p.first p.count (boundaryInput p.signs (p.read z)) := by
  obtain ⟨_,rfl,rfl,rfl,_⟩ := p
  rfl

theorem restore_emit (f : Young.Cut.Space n k) :
    p.restore f = p.emit (encoder p.signs (moveMask p.first.symm p.count.symm f)) := by
  obtain ⟨_,rfl,rfl,rfl,_⟩ := p
  rfl

end Port

def portPlan (P : Plan (n+k)) (e : m = n) (f : j = k) : Plan (m+j) :=
  ⟨P.a,P.b,P.c,P.ab,P.bc,P.fit.trans_eq (congrArg₂ (· + ·) e f).symm⟩

private theorem act_resize {u v : ℕ} (P : Plan (n+k))
    (a : m = n) (c : j = k) (d : u = n) (e : v = k)
    (z : Young.Cut.Space m j) :
    moveMask d.symm e.symm (Young.Cut.action P.perm (moveMask a c z)) =
      Young.Cut.action (portPlan P d e).perm (moveMask (a.trans d.symm) (c.trans e.symm) z) := by
  subst m j u v
  rfl

variable (src : Port g r q (n+k) n k) (dst : Port h s q (n+k) n k)
  (hl : g.left = h.left) (hr : g.right = h.right) (cols : ∀ i ≤ q, g.rank i = h.rank i)
  (P : Plan (n+k)) (lo : h.right.card ≤ P.a) (neg : ∀ i < q, h.sign (col i) = .vertical)
  (sch : Schedule b) (capX : P.x ≤ w b) (capY : P.y ≤ w b)

def coordinates (b : ℕ) (z : Label (n+k) → ℂ) :=
  dst.emit (center src.signs dst.signs hl hr cols (portPlan P dst.first dst.count) b (src.read z))

include lo neg sch capX capY in
theorem coordinates_action (z : Label (n+k) → ℂ) :
    coordinates src dst hl hr cols P b z =
      dst.restore (Young.Cut.action P.perm (src.extract z)) := by
  rw [coordinates,center_exact _ _ _ _ _ _ lo .vertical neg sch capX capY,
    dst.restore_emit,src.extract_read,act_resize]
  rfl

end Fourier.Primary
