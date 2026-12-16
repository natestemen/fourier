import Fourier.PrimaryChunks

/-!
# Central matrix between two open rectangles

The matrix on the initial seams is the identity on both external
fillings. It is computed by a skew row exchange with clean grouped
routing, a column inner product and the moved assignment weights.
The equality holds on the entire input space without projection.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Primary
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Geometry.Inbound Geometry.EndSpace Strip Edge Layout

def act {n k : ℕ} (p : GroupN (n+k)) :
    Young.Cut.Space n k →ₗ[ℂ] Young.Cut.Space n k where
  toFun := Young.Cut.action p
  map_add' v w := by
    funext c
    exact (Secondary.Chunks.onLabel n _).map_add (v _) (w _)
  map_smul' a v := by
    funext c
    exact (Secondary.Chunks.onLabel n _).map_smul a (v _)

variable {g h : Geometry} {q r r' b : ℕ} (s : g.Opposite r q) (t : h.Opposite r' q)
  (hl : g.left = h.left) (hr : g.right = h.right) (cols : ∀ i ≤ q, g.rank i = h.rank i)
  (P : Plan (h.left.card+h.rest q 0)) (lo : h.right.card ≤ P.a)
  (d : Orientation) (signs : ∀ i < q, h.sign (col i) = d)
  (sch : Schedule b) (capX : P.x ≤ w b) (capY : P.y ≤ w b)

def between := (encoder t).comp ((act P.perm).comp
  ((position (baseEq hl) (cols q le_rfl).symm).toLinearMap.comp (prepare s)))

def central (b : ℕ) (x : g.OpenInput r q) (y : h.OpenInput r' q) :=
  centralEntry t y P ((data s x).transport hl hr (rest_eq (baseEq hl) (cols q le_rfl).symm))
    (routed _ b)

include lo signs sch capX capY in
theorem between_entry (x : g.OpenInput r q) (y : h.OpenInput r' q) (a : g.Ends) (c : h.Ends) :
    between s t hl cols P (Pi.single (a,x) 1) (c,y) =
      if Packet.ends hl hr a = c then central s t hl hr cols P b x y else 0 := by
  change (∑ z : Index h q, conj (entry t (c,y) z) *
    Young.Cut.action P.perm (position (baseEq hl) (cols q le_rfl).symm
      (boundaryInput s (Pi.single (a,x) 1))) z.1 z.2) = _
  rw [Fintype.sum_prod_type]
  have ht := entry_ket t y c.1 c.2
  have hs := entry_ket s x a.1 a.2
  rw [show (c.1,c.2) = c from rfl] at ht
  rw [show (a.1,a.2) = a from rfl] at hs
  simp only [entry,ht,hs,position]
  let e := rest_eq (baseEq hl) (cols q le_rfl).symm
  let v := (data s x).transport hl hr e
  let A := Packet.ends hl hr a
  have hmove := (data s x).ket_move hl hr e a
  erw [hmove]
  have shared : v.Shared h.rank q := ((data_shared s x).transport hl hr e).congr cols
  exact (v.matrix_eq P lo A.1 (data t y) A.2 c.1 c.2).trans (by
    rw [matrix_routed t y P lo d signs sch capX capY v shared];rfl)

def center (b : ℕ) (v : g.Ends × g.OpenInput r q → ℂ) (z : h.Ends × h.OpenInput r' q) :=
  ∑ a : g.Ends, ∑ x, v (a,x) *
    if Packet.ends hl hr a = z.1 then central s t hl hr cols P b x z.2 else 0

include lo signs sch capX capY in
theorem center_exact (v : g.Ends × g.OpenInput r q → ℂ) :
    center s t hl hr cols P b v = between s t hl cols P v := by
  have eq : v = ∑ z, v z • (Pi.single z 1 : g.Ends × g.OpenInput r q → ℂ) := by
    funext z
    simp [Finset.sum_apply,Pi.single_apply]
  funext z
  obtain ⟨c,y⟩ := z
  conv_rhs => rw [eq,map_sum,Finset.sum_apply,Fintype.sum_prod_type]
  simp only [center,map_smul,Pi.smul_apply,smul_eq_mul,
    between_entry s t hl hr cols P lo d signs sch capX capY]

end Fourier.Primary
