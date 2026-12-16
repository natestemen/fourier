import Fourier.PrimaryActive
import Fourier.PrimaryRectangle

/-!
# Active widths on the compressed board

Normalization supplies a nonzero assignment for every source record.
Its active slots witness both length bounds, even when an entire
physical word has been consumed by pending hits. The rounded diagram
controls all intermediate cuts of the reducedPlan tableau.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young Young.Cut Young.Cut.Panel UnitGrid Edge Packet
variable {g h : Geometry} {r q b : ℕ} {Z : Plan r}
    (s : g.Opposite r q) (x : g.OpenInput r q)
    (e : Exchanged g h Z q) (hl : g.left = h.left)
    {P : Plan (h.left.card+h.rest q 0)} (plan : RowPlan g Z P)

theorem witness : ∃ a, assignment s x a ≠ 0 := by
  obtain ⟨a,_,ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero
    (show (∑ a, conj (raw s x a) * raw s x a) ≠ 0 by rw [raw_norm];exact one_ne_zero)
  refine ⟨a,?_⟩
  have nz := right_ne_zero_of_mul ha
  rw [← raw_eq] at nz
  exact right_ne_zero_of_mul nz

include s e plan in
theorem board_caps :
    (active x hl Z).x ≤ P.x ∧ (active x hl Z).y ≤ P.y := by
  obtain ⟨a,ha⟩ := witness s x
  rw [← active_exact s x e hl plan a ha]
  exact P.active_bound _

include s e plan in
theorem board_tip (last : P.c = h.left.card+h.rest q 0) :
    (active x hl Z).c = h.left.card := by
  obtain ⟨a,ha⟩ := witness s x
  rw [← active_exact s x e hl plan a ha]
  change prior _ P.c = _
  rw [last,prior,Finset.filter_true_of_mem (fun i _ => Fin.isLt _),Finset.card_univ,
    Fintype.card_fin]

include s e plan in
theorem board_span (last : P.c = h.left.card+h.rest q 0) (cap : P.x + P.y ≤ b) :
    h.left.card - (active x hl Z).a ≤ b := by
  obtain ⟨l,r⟩ := board_caps s x e hl plan
  have tip := board_tip s x e hl plan last
  have := (active x hl Z).ab
  have := (active x hl Z).bc
  unfold Plan.x Plan.y at *
  omega

end Fourier.RectangleSchedule.Geometry.Inbound

namespace Fourier.Primary
open Young Young.Cut.Panel Contents Layout RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound PanelScale

variable {N b n k q : ℕ} {xs ys : List ℕ} {D : YoungDiagram}
    (V : Series (n+k) q) (start : V.cut 0 = n)
    (P : Plan (n+k)) (last : P.c = n+k) (base : D.card = P.a)
    (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    (x : (joint V D (xs ++ ys)).OpenInput (xs ++ ys).length q)

def reducedPlan (V : Series (n+k) q) (D : YoungDiagram) (xs ys : List ℕ)
    (x : (joint V D (xs ++ ys)).OpenInput (xs ++ ys).length q) :=
  active (h := joint V D (ys ++ xs)) x rfl (bandsPlan xs ys)

include start last base hx hy in
theorem reducedPlan_caps :
    (reducedPlan V D xs ys x).x ≤ P.x ∧ (reducedPlan V D xs ys x).y ≤ P.y ∧
    (reducedPlan V D xs ys x).c = (V.D 0).card := by
  let p := port V start D (xs ++ ys) (total_size P last base hx hy)
  let t := swap_port D xs ys V start (total_swapped P last base hx hy)
  have plan := joint_plan V D xs ys P base hx hy
  have hp : RowPlan (joint V D (xs ++ ys)) (bandsPlan xs ys)
      (portPlan P t.first t.count) := ⟨plan.a,plan.b,plan.c⟩
  have bound := board_caps p.signs x (joint_exchanged V D xs ys) rfl hp
  have tip := board_tip p.signs x (joint_exchanged V D xs ys) rfl hp
    (last.trans (congrArg₂ (· + ·) t.first t.count).symm)
  exact ⟨bound.1,bound.2,tip⟩

include start last base hx hy in
theorem reducedPlan_sparse (deep : Deep b N) (cap : P.x + P.y ≤ b) {B : Shape (n+k)}
    (area : n+k ≤ N) (rounded_tip : V.D 0 = rounded B.val (steps b N) 0) :
    Sparse N b (reducedPlan V D xs ys x).a (V.D 0) := by
  apply sparse_rounded deep (B.property.le.trans area) rounded_tip
  obtain ⟨l,r,tip⟩ := reducedPlan_caps V start P last base hx hy x
  have := (reducedPlan V D xs ys x).ab
  have := (reducedPlan V D xs ys x).bc
  unfold Plan.x Plan.y at *
  omega

end Fourier.Primary
