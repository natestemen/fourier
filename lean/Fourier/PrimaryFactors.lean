import Fourier.PrimaryOrbit

/-!
# Direct skew formula for the central action

Within a fixed valley, the old column contributes its scalar inner
product. The remaining two operations are the exchange on the skew
row and the scalar overlap of the moved assignments. Different
valleys never mix.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young UnitGrid Young.Cut.Panel Edge Strip Packet Carrier.Circuit
variable {r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)
  (P : Plan (g.left.card+g.rest q 0)) (lo : g.right.card ≤ P.a)
  (d : Orientation) (signs : ∀ i < q, g.sign (col i) = d)

abbrev Operation (L : YoungDiagram) := Plan L.card → (Fill L → ℂ) → Fill L → ℂ

def ideal (L : YoungDiagram) : Operation L :=
  fun p => young (⟨L,rfl⟩ : Shape L.card) p.perm

variable (u : Packet g.left g.right (chain x 0) (g.rest q 0))

def rowAct (f : Operation g.left) (p : Plan g.left.card) :=
  let Q := reference (chain x 0)
  ∑ Y, conj ((data s x).rows Q Y) * f p (u.rows Q) Y

def scalar :=
  conj (u.columnProduct (data s x) (reference _)) * (multiplicity x : ℂ)

def movedEntry (f : Operation g.left) :=
  scalar s x u * ∑ b : u.Support, u.assign b.val *
    conj ((data s x).assign (Young.Cut.move P.perm b.val)) *
      rowAct s x u f (u.localPlan P b)

include signs in
theorem shifted_direct (shared : u.Shared g.rank q) (b : u.Support) (Q : Fill (chain x 0)) :
    (u.shifted P lo b).direct Q (data s x) =
      (u.shifted P lo b).rowProduct Q (data s x) * (u.columnProduct (data s x) Q *
        ((multiplicity x : ℂ) * (data s x).assign (Young.Cut.move P.perm b.val))) := by
  have h := (shared b).exchange P lo (fun i _ => g.rank_mono (Nat.zero_le i))
  let w := u.shifted P lo b
  have e : w.assign = Pi.single (Young.Cut.move P.perm b.val) 1 := rfl
  change w.direct Q _ = w.rowProduct Q _ * _
  rw [direct,e]
  simp only [Pi.single_apply,apply_ite (conj : ℂ → ℂ),map_one,map_zero,ite_mul,one_mul,
    zero_mul,Finset.sum_ite_eq',Finset.mem_univ,if_true]
  erw [shared_sum s x d signs w Q h]
  rfl

include signs in
theorem movedEntry_eq (shared : u.Shared g.rank q) :
    u.matrix P lo (data s x) = movedEntry s x P u (ideal _) := by
  rw [Packet.matrix,movedEntry,Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Packet.compare,dif_pos rfl]
  change u.assign b.val * conj ((u.shifted P lo b).direct (reference _) (data s x)) = _
  rw [shifted_direct s x P lo d signs u shared,scalar,rowProduct,rowAct,shifted_rows]
  simp only [map_mul,map_sum,starRingEnd_self_apply,map_natCast,ideal]
  have e (Y : Fill g.left) : young (⟨g.left,rfl⟩ : Shape g.left.card)
      (u.localPlan P b).perm (u.rows (reference _)) Y * conj ((data s x).rows (reference _) Y) =
      conj ((data s x).rows (reference _) Y) * young (⟨g.left,rfl⟩ : Shape g.left.card)
        (u.localPlan P b).perm (u.rows (reference _)) Y := mul_comm _ _
  simp_rw [e]
  ring

variable {K : YoungDiagram} (v : Packet g.left g.right K (g.rest q 0))

def centralEntry (f : Operation g.left) :=
  if h : K = chain x 0 then movedEntry s x P (h ▸ v) f else 0

include signs in
theorem centralEntry_eq (shared : v.Shared g.rank q) :
    v.matrix P lo (data s x) = centralEntry s x P v (ideal _) := by
  by_cases h : K = chain x 0
  · subst K
    rw [centralEntry,dif_pos rfl]
    exact movedEntry_eq s x P lo d signs _ shared
  · simp [centralEntry,h,Packet.matrix,Packet.compare,Ne.symm h]

end Fourier.RectangleSchedule.Geometry.Inbound
