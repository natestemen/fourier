import Fourier.FrontierFinite

/-!
# Unitarity of the geometric rectangle

Reindex both finite amplitude sums by the same spectators, then use
the adjoint of the selected signed minor on that one sector. The
reverse schedule is therefore the complex adjoint of the actual
forward schedule on all valid shape and pending-table labels.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.RectangleSchedule

theorem Split.adjoint_sum {I O : Type} [Fintype I] [Fintype O]
    (z : Split I O) [Fintype z.Sector] (x : I → ℂ) (y : O → ℂ) :
    (∑ j, conj (z.layer x j) * y j) = ∑ i, conj (x i) * z.back y i := by
  rw [← Equiv.sum_comp z.outgoing (fun j => conj (z.layer x j) * y j),
    ← Equiv.sum_comp z.incoming (fun i => conj (x i) * z.back y i),
    Fintype.sum_sigma, Fintype.sum_sigma]
  apply Finset.sum_congr rfl
  intro s _
  simp only [Split.layer_at, Split.back_at]
  let u := fun i => x (z.incoming ⟨s,i⟩)
  let v := fun j => y (z.outgoing ⟨s,j⟩)
  let D := (z.tile s).compressed
  change star (D *ᵥ u) ⬝ᵥ v = star u ⬝ᵥ (Dᴴ *ᵥ v)
  rw [Matrix.star_mulVec, Matrix.dotProduct_mulVec]

namespace Geometry
variable {a b : Frontier} {cs : List Cell} {r q : ℕ} {g : Geometry}
  (signs : g.Opposite r q)

theorem route_adjoint (p : Path r q a cs b) (x : g.Cut a cs → ℂ) (y : g.Cut b [] → ℂ) :
    (∑ j, conj (p.product (compressed (splits signs)) x j) * y j) =
      ∑ i, conj (x i) * p.undo (splits signs) y i := by
  induction p with
  | nil => rfl
  | cons av step tail ih =>
    letI := sectorFintype signs av step
    simp only [Path.product, Path.undo, LinearMap.comp_apply]
    rw [ih]
    exact (splits signs av step).adjoint_sum x _

theorem rectangle_adjoint (x : g.Cut (initial r q) (cells r q) → ℂ)
    (y : g.Cut (finalPath r q) [] → ℂ) :
    (∑ j, conj (rectangle signs x j) * y j) =
    ∑ i, conj (x i) * (rectangle signs).symm y i :=
  route_adjoint signs (schedule r q) x y

theorem rectangle_unitary (x y : g.Cut (initial r q) (cells r q) → ℂ) :
    (∑ j, conj (rectangle signs x j) * rectangle signs y j) = ∑ i, conj (x i) * y i := by
  rw [rectangle_adjoint,rectangle_inverse]

theorem reverse_unitary (x y : g.Cut (finalPath r q) [] → ℂ) :
    (∑ i, conj ((rectangle signs).symm x i) * (rectangle signs).symm y i) =
      ∑ j, conj (x j) * y j := by
  rw [← rectangle_adjoint,rectangle_surjective]

end Geometry
end Fourier.RectangleSchedule
