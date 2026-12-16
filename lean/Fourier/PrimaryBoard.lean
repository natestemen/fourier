import Fourier.PrimaryCoordinates
import Fourier.PrimaryCollapse

/-!
# The actual same-sign center on two open rectangles

Both endpoint fillings are spectators and are passed straight through.
The only arithmetic on the pending table is transport and its sign.
The grouped active action runs once at the surviving interval.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.EndSpace Geometry.Inbound Edge Layout
variable {g h : Geometry} {r q n k b : ℕ} {Z : Plan r}
  (s : g.Opposite r q) (t : h.Opposite r q)
  (hl : g.left = h.left) (hr : g.right = h.right)

def board (Z : Plan r) (b : ℕ) (v : g.Ends × g.OpenInput r q → ℂ)
    (a : h.Ends × h.OpenInput r q) :=
  ∑ x, v (Packet.ends hl.symm hr.symm a.1,x) * stripped x a.2 hl (routed _ b) Z

private theorem ends_eq {L L' R R' : YoungDiagram} (hl : L = L') (hr : R = R')
    (a : Fill R × Fill L) (c : Fill R' × Fill L') :
    Packet.ends hl hr a = c ↔ a = Packet.ends hl.symm hr.symm c := by
  subst L' R';rfl

variable (e : Exchanged g h Z q) {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)
  (hs : ∀ i < r, g.sign (row i) = .horizontal) (ht : ∀ i < r, h.sign (row i) = .horizontal)
  (vs : ∀ i < q, g.sign (col i) = .vertical) (vt : ∀ i < q, h.sign (col i) = .vertical)

include e plan hs ht vs vt in
theorem center_board (cols : ∀ i ≤ q, g.rank i = h.rank i)
    (v : g.Ends × g.OpenInput r q → ℂ) :
    center s t hl hr cols P b v = board hl hr Z b v := by
  funext a
  rw [center,board]
  simp only [ends_eq]
  rw [Fintype.sum_eq_single (Packet.ends hl.symm hr.symm a.1)]
  · simp only [if_true,central,collapse s t _ _ e hl hr _ plan _ hs ht vs vt]
  · intro w ne
    simp [ne]

variable (src : Port g r q (n+k) n k) (dst : Port h r q (n+k) n k)
    (A : Plan (n+k)) (same : RowPlan g Z A) (lo : h.right.card ≤ A.a)
    (sch : Schedule b) (capX : A.x ≤ w b) (capY : A.y ≤ w b)

def bypass (Z : Plan r) (b : ℕ) (z : Label (n+k) → ℂ) :=
  dst.emit (board hl hr Z b (src.read z))

include e hs ht vs vt same lo sch capX capY in
theorem bypass_action (z : Label (n+k) → ℂ) :
    bypass hl hr src dst Z b z = dst.restore (Young.Cut.action A.perm (src.extract z)) := by
  let cols := fun i hi => (e.ranks i hi).symm
  have hp : RowPlan g Z (portPlan A dst.first dst.count) := ⟨same.a,same.b,same.c⟩
  rw [← coordinates_action src dst hl hr cols A lo vt sch capX capY,
    coordinates]
  erw [center_board src.signs dst.signs hl hr e hp hs ht vs vt cols]
  rfl

include e hs ht vs vt same lo sch capX capY in
theorem bypass_exact {T : Fill g.right} {U : Fill g.left}
    {V : Fill h.right} {W : Fill h.left} {z : Label (n+k) → ℂ}
    (input : Admits g r q T U z) (output : Admits h r q V W (Young.Cut.left A.perm z)) :
    bypass hl hr src dst Z b z = Young.Cut.left A.perm z := by
  rw [bypass_action hl hr e hs ht vs vt src dst A same lo sch capX capY,src.extract_exact rfl input]
  apply dst.restore_exact rfl _ output
  exact Young.Cut.cancel _ _

end Fourier.Primary
