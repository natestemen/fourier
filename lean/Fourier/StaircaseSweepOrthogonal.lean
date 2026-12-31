import Fourier.StaircaseSweepLaunch

/-!
# Isometry of the packed input expansion at the current cut
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound Young Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation)

def incomingProfile (y : W.Packed Y A d) (x : W.Input Y) := W.incomingCoeff Y A d x y

theorem reverse_entry (z u : (W.place.active Y).Ends) (x : W.Input Y) (y : W.Packed Y A d) :
    Slice.compressInput (W.mixed Y A d) (W.place.signs Y)
      rfl (W.bundle_top Y A d).symm (Pi.single (z,y) 1) (u,x) =
        if u = z then W.incomingProfile Y A d y x else 0 := by
  rw [Slice.reverse_adj (W.place.signs Y) (W.mixed Y A d) (W.bundle_top Y A d) rfl]
  have eq : (Pi.single (u,x) 1 : (W.place.active Y).Ends × W.Input Y → ℂ) =
      Slice.pin u (Pi.single x 1) := by
    funext a
    obtain ⟨v,t⟩ := a
    by_cases e : v = u
    · subst v;simp [Slice.pin,Pi.single_apply]
    · simp [Slice.pin,e]
  rw [eq,W.launch_at]
  by_cases h : u = z
  · subst u
    simp [Slice.pin,launch_basis,incomingProfile]
  · simp [Slice.pin,h,Ne.symm h]

theorem incoming_orthonormal : Wave.Orthonormal (W.incomingProfile Y A d) := by
  intro y z
  let u := W.roots Y
  have h := Slice.compress_orthogonal (W.place.signs Y) (W.mixed Y A d) rfl rfl
    (W.bundle_top Y A d) (W.balance Y) (W.thin Y) (u,y) (u,z)
  rw [Fintype.sum_prod_type,Fintype.sum_eq_single u] at h
  · simpa only [W.reverse_entry,if_pos rfl,Prod.mk.injEq,true_and] using h
  · intro c ne
    simp [W.reverse_entry,ne]

theorem launch_adjoint : W.launch Y A d = Wave.read (W.incomingProfile Y A d) := by
  apply LinearMap.ext
  intro u
  funext y
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem launch_exact (u : W.Packed Y A d → ℂ) :
    W.launch Y A d (Wave.synth (W.incomingProfile Y A d) u) = u := by
  rw [launch_adjoint]
  exact (W.incoming_orthonormal Y A d).extract _

end Fourier.Staircase.Sweep.Tile
