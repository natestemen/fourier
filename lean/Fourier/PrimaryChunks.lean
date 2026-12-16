import Fourier.PrimaryFactors
import Fourier.SecondaryPhysical

/-!
# Grouped secondary circuit on each active skew word

The two independent bands of the active interval inherit the physical
caps. The same public list of secondary stages therefore applies to
all nonzero terms and returns its entire memory to blank.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young UnitGrid Young.Cut.Panel Edge Strip Packet Carrier.Circuit Layout
open Secondary.Chunks Contents.Reading.Bank
variable {b r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)
  (P : Plan (g.left.card+g.rest q 0)) (lo : g.right.card ≤ P.a)
  (d : Orientation) (signs : ∀ i < q, g.sign (col i) = d)
  (sch : Schedule b) (capX : P.x ≤ w b) (capY : P.y ≤ w b)

def routed (L : YoungDiagram) (b : ℕ) : Operation L :=
  fun A z => Secondary.Exterior.program (⟨L,rfl⟩ : Shape L.card) A
    (Layout.u b) (t b) (J (t b)) z (blank _)

theorem routed_eq {L : YoungDiagram} (sch : Schedule b) (A : Plan L.card)
    (x : A.x ≤ w b) (y : A.y ≤ w b) : routed L b A = ideal L A := by
  funext v
  rw [routed,Secondary.Exterior.clean _ (Secondary.stop sch)
    (x.trans sch.cover) (y.trans sch.cover),put,if_pos rfl]
  rfl

include sch capX capY in
theorem movedEntry_routed (u : Packet g.left g.right (chain x 0) (g.rest q 0)) :
    movedEntry s x P u (ideal _) = movedEntry s x P u (routed _ b) := by
  unfold movedEntry
  apply congrArg (scalar s x u * ·)
  refine Finset.sum_congr rfl fun a _ => ?_
  obtain ⟨hx,hy⟩ := P.active_bound a.val
  rw [rowAct,rowAct,routed_eq sch (u.localPlan P a) (hx.trans capX) (hy.trans capY)]

include signs sch capX capY in
theorem matrix_routed {K : YoungDiagram} (v : Packet g.left g.right K (g.rest q 0))
    (shared : v.Shared g.rank q) :
    v.matrix P lo (data s x) = centralEntry s x P v (routed _ b) := by
  rw [centralEntry_eq s x P lo d signs v shared,centralEntry,centralEntry]
  split
  · exact movedEntry_routed s x P sch capX capY _
  · rfl

end Fourier.RectangleSchedule.Geometry.Inbound
