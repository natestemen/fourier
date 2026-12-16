import Fourier.SingletonAnyCut

/-!
# Axis carriers transported through arbitrary legal rectangles

A transfer first presents its pending table in the desired order, then
executes the actual adjacent crossings. It depends only on the two
geometric cuts. For both axes the ambient intertwiner equation holds
on all vectors and hence on every carrier copy.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Young Strip Arbitrary Carrier.Circuit Contents

variable {n k : ℕ} {a b d : Frontier} {c : RectangleSchedule.Cell}
    {cs ds es ts us : List RectangleSchedule.Cell}

def Reachable.after (av : Reachable n a cs) (p : Route n a ds b) (e : cs.Perm (ds ++ es)) :
    Reachable n b es := (av.relist e).traverse p

variable (s : Orientation)

def transfer (av : Reachable n a cs) (p : Route n a ds b) (e : cs.Perm (ds ++ es)) :
    Space s a cs ≃ₗ[ℂ] Space s b es :=
  (wire s a e).trans (circuit s p av.nodup (e.nodup_iff.mp av.distinct))

theorem transfer_apply (av : Reachable n a cs) (p : Route n a ds b)
    (e : cs.Perm (ds ++ es)) (v : GroupN n → ℂ) :
    transfer s av p e (anyCut s av v) = anyCut s (av.after p e) v := by
  rw [anyCut_route s (av.relist e) p,anyCut_relist s av e]
  rfl

theorem transfer_eq (av : Reachable n a cs) (p : Route n a ds b) (e : cs.Perm (ds ++ es)) :
    transfer s av p e = (anyCut s av).symm.trans (anyCut s (av.after p e)) := by
  apply LinearEquiv.ext
  intro v
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  rw [transfer_apply,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply]

theorem transfer_independent (av : Reachable n a cs) (p : Route n a ds b)
    (q : Route n a ts b) (e : cs.Perm (ds ++ es)) (f : cs.Perm (ts ++ es)) :
    transfer s av p e = transfer s av q f := by
  rw [transfer_eq,transfer_eq]

theorem transfer_unitary (av : Reachable n a cs) (p : Route n a ds b)
    (e : cs.Perm (ds ++ es)) (v w : Space s a cs) :
    (∑ y, conj (transfer s av p e v y) * transfer s av p e w y) = ∑ x, conj (v x) * w x := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  obtain ⟨z,rfl⟩ := (anyCut s av).surjective w
  rw [transfer_apply,transfer_apply,anyCut_unitary,anyCut_unitary]

theorem transfer_comp (av : Reachable n a cs) (p : Route n a ds b) (q : Route n b ts d)
    (e : cs.Perm (ds ++ es)) (f : es.Perm (ts ++ us)) :
    (transfer s av p e).trans (transfer s (av.after p e) q f) =
      transfer s av (p.append q) (e.trans ((f.append_left ds).trans (reassoc ds ts us))) := by
  apply LinearEquiv.ext
  intro v
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  rw [LinearEquiv.trans_apply,transfer_apply,transfer_apply,transfer_apply]

namespace Slots
variable (A : Slots n k) (axis : Axis) (s : Orientation)

def anyCarrier (A : Slots n k) (axis : Axis) (s : Orientation) (av : Reachable n a cs) :
    Action k ((grid s).Cut a cs) := fun g =>
  ((anyCut s av).symm.trans (axis.translate (A.perm g))).trans (anyCut s av)

theorem anyCarrier_at (av : Reachable n a cs) (g : GroupN k) (v : GroupN n → ℂ) :
    A.anyCarrier axis s av g (anyCut s av v) = anyCut s av (axis.translate (A.perm g) v) := by
  simp only [anyCarrier,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply]

theorem anyCarrier_law (av : Reachable n a cs) : Law (A.anyCarrier axis s av) := by
  constructor
  · intro v
    obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
    rw [anyCarrier_at,map_one]
    cases axis
    · simp only [Axis.translate_row,inv_one,one_mul]
    · simp only [Axis.translate_col,mul_one]
  · intro g f v
    obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
    rw [anyCarrier_at,anyCarrier_at,anyCarrier_at,map_mul,Axis.translate_mul]

theorem anyCarrier_unitary (av : Reachable n a cs) (g : GroupN k) (v w : Space s a cs) :
    (∑ y, conj (A.anyCarrier axis s av g v y) * A.anyCarrier axis s av g w y) =
      ∑ x, conj (v x) * w x := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  obtain ⟨z,rfl⟩ := (anyCut s av).surjective w
  rw [anyCarrier_at,anyCarrier_at,anyCut_unitary,anyCut_unitary,Axis.translate_unitary]

theorem anyCarrier_public (av : Ready n n a cs) :
    A.anyCarrier axis s (.of_ready av) = A.carrier axis s av := by
  funext g
  rw [anyCarrier,anyCut_public s av]
  rfl

theorem any_natural (av : Reachable n a (c::cs)) (adj : Adjacent n c a b)
    (g : GroupN k) (v : Space s a (c::cs)) :
    A.anyCarrier axis s (av.advance adj) g
      (stage s adj av.nodup (List.nodup_cons.mp av.distinct).1 v) =
    stage s adj av.nodup (List.nodup_cons.mp av.distinct).1 (A.anyCarrier axis s av g v) := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  rw [← anyCut_step,anyCarrier_at,anyCarrier_at,← anyCut_step]

theorem any_natural_route (av : Reachable n a (ds ++ es)) (p : Route n a ds b)
    (g : GroupN k) (v : Space s a (ds ++ es)) :
    A.anyCarrier axis s (av.traverse p) g (circuit s p av.nodup av.distinct v) =
      circuit s p av.nodup av.distinct (A.anyCarrier axis s av g v) := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  rw [← anyCut_route,anyCarrier_at,anyCarrier_at,← anyCut_route]

theorem any_natural_transfer (av : Reachable n a cs) (p : Route n a ds b)
    (e : cs.Perm (ds ++ es)) (g : GroupN k) (v : Space s a cs) :
    A.anyCarrier axis s (av.after p e) g (transfer s av p e v) =
      transfer s av p e (A.anyCarrier axis s av g v) := by
  obtain ⟨u,rfl⟩ := (anyCut s av).surjective v
  rw [transfer_apply,anyCarrier_at,anyCarrier_at,transfer_apply]

theorem any_commutes {μ : Shape k} (av : Reachable n a cs) (p : Route n a ds b)
    (e : cs.Perm (ds ++ es)) (J : Tableau μ → Space s a cs) :
    Commutes (transfer s av p e).toLinearMap (A.anyCarrier axis s av)
      (A.anyCarrier axis s (av.after p e)) J :=
  fun g i => A.any_natural_transfer axis s av p e g (J i)

end Slots
end Fourier.RectangleSchedule.UnitGrid
