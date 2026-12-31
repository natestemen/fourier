import Fourier.StaircaseSweepBundle
import Fourier.OpenCoisometry

/-!
# The direct input of a staircase rectangle

The contracted input expansion is the product of two old skew words
and a normalized matching. Neither external tableau participates in
the coefficient. Its adjoint is the compression used by the sweep.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound Young Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation)

abbrev Input := (W.place.active Y).OpenInput W.rows.size W.cols.size
abbrev Output := (W.place.active Y).OpenOutput W.rows.size W.cols.size
abbrev Packed := (W.bundle Y A d).OpenInput (W.runs A d false) (W.runs A d true)
abbrev Crossed := (W.bundle Y A d).OpenOutput (W.runs A d false) (W.runs A d true)

def matching (x : W.Input Y) :=
  Packet.liftMask (L := (W.place.active Y).left) (L' := (W.bundle Y A d).left) rfl
    (Slice.rest_eq (g := W.place.active Y) (h := W.bundle Y A d) rfl (W.bundle_top Y A d))
    (ticket (W.place.signs Y) x)

def incomingCoeff (x : W.Input Y) (y : W.Packed Y A d) :=
  lookup (W.mixed Y A d) y (chain x 0) (rowIndex (g := W.place.active Y) x (W.thin Y))
    (colIndex (g := W.place.active Y) x (W.thin Y)) (W.matching Y A d x)

def launch : (W.Input Y → ℂ) →ₗ[ℂ] (W.Packed Y A d → ℂ) where
  toFun f y := ∑ x, f x * conj (W.incomingCoeff Y A d x y)
  map_add' u v := by funext y;simp [add_mul,Finset.sum_add_distrib]
  map_smul' c u := by funext y;simp [Finset.mul_sum,mul_assoc]

theorem launch_basis (x : W.Input Y) (y : W.Packed Y A d) :
    W.launch Y A d (Pi.single x 1) y = conj (W.incomingCoeff Y A d x y) := by
  simp [launch,Pi.single_apply]

theorem launch_at (z : (W.place.active Y).Ends) (f : W.Input Y → ℂ) :
    Slice.compressInput (W.place.signs Y) (W.mixed Y A d) rfl (W.bundle_top Y A d)
      (Slice.pin z f) = Slice.pin z (W.launch Y A d f) := by
  funext p
  obtain ⟨u,y⟩ := p
  change (W.place.active Y).Ends at u
  have eq := Slice.compressInput_shuffles (W.place.signs Y) (W.mixed Y A d)
    rfl rfl (W.bundle_top Y A d) (sign d true)
    (fun _ _ => W.thin Y _) (fun _ _ => rfl) (Slice.pin z f) u y
  refine eq.trans ?_
  rw [Fintype.sum_eq_single u]
  · by_cases e : u = z
    · subst u
      simp only [Slice.pin,LinearMap.coe_mk,AddHom.coe_mk,if_true]
      refine Finset.sum_congr rfl fun x _ => ?_
      erw [if_pos rfl]
      exact congrArg (_ * ·) (Slice.byShuffles_lookup (W.place.signs Y) (W.mixed Y A d)
        rfl rfl (W.bundle_top Y A d) (sign d true) (W.thin Y) (fun _ _ => rfl) x y)
    · simp [Slice.pin,e]
  · intro a ne
    exact Finset.sum_eq_zero fun _ _ => by erw [if_neg ne,mul_zero]

theorem incoming_prepared (x : W.Input Y) (y : W.Packed Y A d) :
    W.incomingCoeff Y A d x y =
      extract (W.mixed Y A d) y (chain x 0)
        (rowIndex (g := W.place.active Y) x (W.thin Y))
        (colIndex (g := W.place.active Y) x (W.thin Y))
        (W.matching Y A d x) (Inbound.prepared (W.mixed Y A d) y) :=
  lookup_prepared (W.mixed Y A d) y
    ((dense (W.place.signs Y) x (fun _ _ => W.thin Y _)).transport rfl rfl
      (Slice.rest_eq (g := W.place.active Y) (h := W.bundle Y A d) rfl (W.bundle_top Y A d)))
    ((Inbound.literal (W.place.signs Y) x (W.thin Y) (Packet.reference _)).transport rfl rfl
      (Slice.rest_eq (g := W.place.active Y) (h := W.bundle Y A d) rfl (W.bundle_top Y A d)))

theorem incoming_unit (y : W.Packed Y A d) :
    (∑ z, conj (Inbound.prepared (W.mixed Y A d) y z) * Inbound.prepared (W.mixed Y A d) y z) = 1 :=
  Inbound.prepared_norm (W.mixed Y A d) y (sign d true) (fun _ _ => rfl)

end Fourier.Staircase.Sweep.Tile
