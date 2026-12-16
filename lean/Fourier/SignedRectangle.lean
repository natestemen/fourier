import Fourier.SignedTile

/-!
# Composition of mixed crossings over a rectangle

At each public vertex choose the two label equivalences to the signed
sectors. The exterior records and unspent matches are part of the sector
index. The product of the resulting minor matrices is reversible on the
entire logical rectangle. Its ordered-word realization follows from the
layouts and the raw word operations at each cut.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule

variable {r q : ℕ} {a b : Frontier} {cs : List Cell} {L : Bases}

abbrev Splits (r q : ℕ) (L : Bases) :=
  ∀ {a b : Frontier} {c : Cell} {cs : List Cell},
    Ready r q a (c :: cs) → Adjacent r c a b → Split (L a (c :: cs)) (L b cs)

def compressed (z : Splits r q L) : Layer r q L :=
  fun av step => (z av step).layer

/-- Unpack the sectors of the last crossing first. -/
def Path.undo (z : Splits r q L) :
    {a : Frontier} → {cs : List Cell} → {b : Frontier} → Path r q a cs b →
      (L b [] → ℂ) →ₗ[ℂ] (L a cs → ℂ)
  | _, _, _, .nil _ => LinearMap.id
  | _, _, _, .cons av step tail => (z av step).back.comp (tail.undo z)

theorem Path.undo_product (z : Splits r q L) (t : Path r q a cs b) (x : L a cs → ℂ) :
    t.undo z (t.product (compressed z) x) = x := by
  induction t with
  | nil => rfl
  | cons av step tail ih =>
    rw [undo, product, LinearMap.comp_apply, LinearMap.comp_apply, ih]
    exact (z av step).left_inverse x

theorem Path.product_undo (z : Splits r q L) (t : Path r q a cs b) (x : L b [] → ℂ) :
    t.product (compressed z) (t.undo z x) = x := by
  induction t with
  | nil => rfl
  | cons av step tail ih =>
    rw [undo, product, LinearMap.comp_apply, LinearMap.comp_apply]
    change tail.product _ ((z av step).layer ((z av step).back _)) = _
    rw [Split.right_inverse, ih]

/-- No unitarity or correctness assumption on a whole rectangle is needed. -/
def rectangleEquiv (z : Splits r q L) :
    (L (initial r q) (cells r q) → ℂ) ≃ₗ[ℂ] (L (finalPath r q) [] → ℂ) where
  toLinearMap := (schedule r q).product (compressed z)
  invFun := (schedule r q).undo z
  left_inv := (schedule r q).undo_product z
  right_inv := (schedule r q).product_undo z

variable {E : Type*} [AddCommGroup E] [Module ℂ E] [∀ a cs, Fintype (L a cs)]
    {enc : Encoding L E} {op : Cell → E →ₗ[ℂ] E}

/-- These local data locate the ordered words and implement their
one-particle sweep. No exterior-power action is assumed. -/
abbrev Placements (z : Splits r q L) (enc : Encoding L E) (op : Cell → E →ₗ[ℂ] E) :=
  ∀ {a b : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c :: cs)) (step : Adjacent r c a b),
    (z av step).Placement (enc a (c :: cs)) (enc b cs) (op c)

omit [∀ a cs, Fintype (L a cs)] in
theorem of_placements (z : Splits r q L) (p : Placements z enc op) :
    LocalAgreement (compressed z) enc op :=
  fun av step _ => (z av step).placed (p av step) _

theorem signed_rectangle (z : Splits r q L) (p : Placements z enc op)
    (x : L (initial r q) (cells r q) → ℂ) :
    run op (cells r q) (enc (initial r q) (cells r q) x) =
      enc (finalPath r q) [] (rectangleEquiv z x) :=
  LinearMap.congr_fun (rectangle (of_placements z p)) x

theorem signed_rectangle_inverse (z : Splits r q L) (p : Placements z enc op)
    {back : Cell → E →ₗ[ℂ] E} (inv : ∀ c ∈ cells r q, (back c).comp (op c) = LinearMap.id)
    (y : L (finalPath r q) [] → ℂ) :
    run back (cells r q).reverse (enc (finalPath r q) [] y) =
      enc (initial r q) (cells r q) ((rectangleEquiv z).symm y) := by
  obtain ⟨x,rfl⟩ := (rectangleEquiv z).surjective y
  rw [LinearEquiv.symm_apply_apply, ← signed_rectangle z p]
  exact LinearMap.congr_fun (reverse_run (cells r q) inv) _

end Fourier.RectangleSchedule
