import Fourier.SingletonJunction
import Fourier.CarrierTransport
import Fourier.CarrierOrbit

/-!
# The carrier action on the physical singleton circuit

Every public cut gives a unitary linear equivalence on the entire
permutation register. Conjugating either left or right translation
through that equivalence is a carrier action. It commutes with each
actual split, and hence with the product of any chronological segment.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Contents Young Strip Young.StripSeed Carrier.Circuit

variable {n j k i : ℕ} {s : Orientation} {a b : Frontier} {c : RectangleSchedule.Cell}
    {cs ds : List RectangleSchedule.Cell}

def undoEquiv (s : Orientation) (av : Ready n n a cs) :
    ((grid s).Cut (finalPath n n) [] → ℂ) ≃ₗ[ℂ] ((grid s).Cut a cs → ℂ) where
  toLinearMap := (tailPath av).undo (splits (signs s n))
  invFun := (tailPath av).product (compressed (splits (signs s n)))
  left_inv := (tailPath av).product_undo _
  right_inv := (tailPath av).undo_product _

def atCutEquiv (s : Orientation) (hj : j ≤ n) (av : Ready n n a cs) :
    (GroupN (Total s n j) → ℂ) ≃ₗ[ℂ] ((grid s).Cut a cs → ℂ) :=
  ((renameSpace (sourceAt s hj).symm).trans (Geometry.rectangle (signs s n))).trans
    (undoEquiv s av)

theorem atCutEquiv_apply (s : Orientation) (hj : j ≤ n) (av : Ready n n a cs)
    (v : GroupN (Total s n j) → ℂ) : atCutEquiv s hj av v = atCut s hj av v := rfl

/-- Use the same physical input type on both sides, even when the
processed width of a band has changed. -/
def native (s : Orientation) (n : ℕ) : Start s n ≃ GroupN n :=
  (source s n).trans (Equiv.cast (congrArg GroupN (rank_eq s n)))

def cutMap (s : Orientation) (av : Ready n n a cs) :
    (GroupN n → ℂ) ≃ₗ[ℂ] ((grid s).Cut a cs → ℂ) :=
  ((renameSpace (native s n).symm).trans (Geometry.rectangle (signs s n))).trans
    (undoEquiv s av)

def retype (s : Orientation) (hj : j ≤ n) : GroupN (Total s n j) ≃ GroupN n :=
  Equiv.cast (congrArg GroupN (total_rank s hj))

private theorem casts {m l : ℕ} (e : m = l) (f : l = n) (p : GroupN m) :
    Equiv.cast (congrArg GroupN f) (Equiv.cast (congrArg GroupN e) p) =
      Equiv.cast (congrArg GroupN (e.trans f)) p := by
  subst m l
  rfl

theorem cutMap_eq (s : Orientation) (hj : j ≤ n) (av : Ready n n a cs) (v : GroupN n → ℂ) :
    cutMap s av v = atCut s hj av (v ∘ retype s hj) := by
  have h : (v ∘ retype s hj) ∘ sourceAt s hj = v ∘ native s n := by
    funext x
    exact congrArg v (casts ((grid s).rank_rest hj) (total_rank s hj) (source s n x))
  rw [atCut,h]
  rfl

theorem cutMap_unitary (s : Orientation) (av : Ready n n a cs) (v w : GroupN n → ℂ) :
    (∑ X, conj (cutMap s av v X) * cutMap s av w X) = ∑ u, conj (v u) * w u := by
  let p := tailPath av
  let z : Splits n n (grid s).basis := splits (signs s n)
  have h := route_adjoint (signs s n) p (cutMap s av v)
    (Geometry.rectangle (signs s n) (w ∘ native s n))
  change (∑ X, conj (p.product (compressed z) (p.undo z
    (Geometry.rectangle (signs s n) (v ∘ native s n))) X) *
      Geometry.rectangle (signs s n) (w ∘ native s n) X) =
      ∑ X, conj (cutMap s av v X) * cutMap s av w X at h
  rw [← h,Path.product_undo,rectangle_unitary,← Equiv.sum_comp (native s n)]
  rfl

theorem cutMap_step (s : Orientation) (av : Ready n n a (c::cs))
    (adj : Adjacent n c a b) (v : GroupN n → ℂ) :
    (splits (signs s n) av adj).layer (cutMap s av v) = cutMap s (av.advance adj) v := by
  rw [cutMap_eq s le_rfl,cutMap_eq s le_rfl,atCut_step]

theorem cutMap_segment (s : Orientation) (p : Segment n n ds a cs b)
    (u : Ready n n a (cs ++ ds)) (w : Ready n n b ds) (v : GroupN n → ℂ) :
    p.product (compressed (splits (signs s n))) (cutMap s u v) = cutMap s w v := by
  induction p with
  | nil => rfl
  | @cons a b d c cs av adj p ih =>
    rw [Segment.product,LinearMap.comp_apply]
    change p.product _ ((splits (signs s n) av adj).layer (cutMap s av v)) = _
    rw [cutMap_step,ih]

inductive Axis
  | rows
  | columns

namespace Axis

def translate (axis : Axis) (p : GroupN n) : (GroupN n → ℂ) ≃ₗ[ℂ] (GroupN n → ℂ) :=
  match axis with
  | .rows => renameSpace (Equiv.mulLeft p)
  | .columns => renameSpace (Equiv.mulRight p⁻¹)

theorem translate_row (p : GroupN n) (v : GroupN n → ℂ) :
    translate .rows p v = (fun u => v (p⁻¹ * u)) := rfl

theorem translate_col (p : GroupN n) (v : GroupN n → ℂ) :
    translate .columns p v = (fun u => v (u * p)) := by
  funext u
  change v (u * (p⁻¹)⁻¹) = _
  rw [inv_inv]

theorem translate_mul (axis : Axis) (p q : GroupN n) (v : GroupN n → ℂ) :
    translate axis (p*q) v = translate axis p (translate axis q v) := by
  cases axis
  · simp only [translate_row,mul_inv_rev,mul_assoc]
  · simp only [translate_col,mul_assoc]

theorem translate_unitary (axis : Axis) (p : GroupN n) (v w : GroupN n → ℂ) :
    (∑ u, conj (translate axis p v u) * translate axis p w u) = ∑ u, conj (v u) * w u := by
  cases axis
  · exact Equiv.sum_comp (Equiv.mulLeft p).symm (fun u => conj (v u) * w u)
  · exact Equiv.sum_comp (Equiv.mulRight p⁻¹).symm (fun u => conj (v u) * w u)

end Axis

/-- A contiguous carrier group, embedded in the physical alphabet. -/
structure Slots (n k : ℕ) where
  offset : ℕ
  fit : offset+k ≤ n

namespace Slots
variable (A : Slots n k) (axis : Axis) (s : Orientation)

def perm : GroupN k →* GroupN n := (band A.offset n k A.fit).embed

theorem supported (g : GroupN k) : Supported (A.perm g) A.offset (A.offset+k) := by
  intro i hi
  let I := band A.offset n k A.fit
  have e : i ∉ Set.range I.slot := by
    rintro ⟨j,rfl⟩
    simp only [I,band] at hi
    omega
  exact Equiv.Perm.extendDomain_apply_not_subtype g (Equiv.ofInjective I.slot I.inj) e

def carrier (av : Ready n n a cs) : Action k ((grid s).Cut a cs) := fun g =>
  ((cutMap s av).symm.trans (axis.translate (A.perm g))).trans (cutMap s av)

theorem carrier_at (av : Ready n n a cs) (g : GroupN k) (v : GroupN n → ℂ) :
    A.carrier axis s av g (cutMap s av v) = cutMap s av (axis.translate (A.perm g) v) := by
  simp only [carrier,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply]

theorem carrier_mul (av : Ready n n a cs) (g f : GroupN k) (v : (grid s).Cut a cs → ℂ) :
    A.carrier axis s av (g*f) v = A.carrier axis s av g (A.carrier axis s av f v) := by
  obtain ⟨x,rfl⟩ := (cutMap s av).surjective v
  rw [carrier_at,carrier_at,carrier_at,map_mul,Axis.translate_mul]

theorem carrier_unitary (av : Ready n n a cs) (g : GroupN k)
    (v w : (grid s).Cut a cs → ℂ) :
    (∑ X, conj (A.carrier axis s av g v X) * A.carrier axis s av g w X) =
      ∑ X, conj (v X) * w X := by
  obtain ⟨x,rfl⟩ := (cutMap s av).surjective v
  obtain ⟨y,rfl⟩ := (cutMap s av).surjective w
  rw [carrier_at,carrier_at,cutMap_unitary,cutMap_unitary,Axis.translate_unitary]

theorem commutes {μ : Shape k} (av : Ready n n a (c::cs)) (adj : Adjacent n c a b)
    (J : Tableau μ → (grid s).Cut a (c::cs) → ℂ) :
    Commutes (splits (signs s n) av adj).layer (A.carrier axis s av)
      (A.carrier axis s (av.advance adj)) J := by
  intro g i
  obtain ⟨v,h⟩ := (cutMap s av).surjective (J i)
  rw [← h,cutMap_step,carrier_at,carrier_at,cutMap_step]

theorem commutes_segment {μ : Shape k} (p : Segment n n ds a cs b)
    (u : Ready n n a (cs ++ ds)) (w : Ready n n b ds)
    (J : Tableau μ → (grid s).Cut a (cs ++ ds) → ℂ) :
    Commutes (p.product (compressed (splits (signs s n)))) (A.carrier axis s u)
      (A.carrier axis s w) J := by
  intro g i
  obtain ⟨v,h⟩ := (cutMap s u).surjective (J i)
  rw [← h,cutMap_segment s p u w,carrier_at,carrier_at,cutMap_segment s p u w]

theorem carrier_law (av : Ready n n a cs) : Law (A.carrier axis s av) := by
  refine ⟨?_,fun g f v => (A.carrier_mul axis s av g f v).symm⟩
  intro v
  obtain ⟨x,rfl⟩ := (cutMap s av).surjective v
  rw [carrier_at,map_one]
  cases axis
  · simp only [Axis.translate_row,inv_one,one_mul]
  · simp only [Axis.translate_col,mul_one]

theorem natural (av : Ready n n a (c::cs)) (adj : Adjacent n c a b)
    (g : GroupN k) (v : (grid s).Cut a (c::cs) → ℂ) :
    A.carrier axis s (av.advance adj) g ((splits (signs s n) av adj).layer v) =
      (splits (signs s n) av adj).layer (A.carrier axis s av g v) := by
  obtain ⟨x,rfl⟩ := (cutMap s av).surjective v
  rw [cutMap_step,carrier_at,carrier_at,cutMap_step]

theorem natural_segment (p : Segment n n ds a cs b)
    (u : Ready n n a (cs ++ ds)) (w : Ready n n b ds)
    (g : GroupN k) (v : (grid s).Cut a (cs ++ ds) → ℂ) :
    A.carrier axis s w g (p.product (compressed (splits (signs s n))) v) =
      p.product (compressed (splits (signs s n))) (A.carrier axis s u g v) := by
  obtain ⟨x,rfl⟩ := (cutMap s u).surjective v
  rw [cutMap_segment s p u w,carrier_at,carrier_at,cutMap_segment s p u w]

end Slots
end Fourier.RectangleSchedule.UnitGrid
