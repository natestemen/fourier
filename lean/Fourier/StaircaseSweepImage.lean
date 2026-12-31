import Fourier.StaircaseSweepOrthogonal

/-!
# The signed input has no component discarded by compression

The inverse coefficient matrix reconstructs all thin inputs that occur
on the signed promise. Thus launching its adjoint can erase the ordinary
word registers coherently.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Contents Young Strip

private theorem move_twice {m k M K : ℕ} (a : m = M) (b : k = K) (v : Young.Cut.Space m k) :
    Slice.moveMask a.symm b.symm (Slice.moveMask a b v) = v := by subst M K;rfl

private theorem pack_restore {g h : Geometry} {r q R Q : ℕ} (s : g.Opposite r q)
    (t : h.Opposite R Q) (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q)
    (x : g.Ends × g.OpenInput r q → ℂ) (ok : Slice.Fits t e s x) :
    Slice.compressInput t s a.symm e.symm (Slice.compressInput s t a e x) = x := by
  change EndSpace.encode s (Slice.position a.symm e.symm
    (boundaryInput t (Slice.compressInput s t a e x))) = x
  rw [Slice.covered s t a e x ok,Slice.position,Slice.position]
  erw [move_twice a (Slice.rest_eq a e),EndSpace.encode_input]

namespace Tile
variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)

theorem restore_at (f : W.Packed Y A d → ℂ) (x : W.Input Y) :
    Slice.compressInput (W.mixed Y A d) (W.place.signs Y)
      rfl (W.bundle_top Y A d).symm (Slice.pin z f) (z,x) =
        Wave.synth (W.incomingProfile Y A d) f x := by
  have eq : Slice.pin z f = ∑ y, f y •
      (Pi.single (z,y) 1 : (W.place.active Y).Ends × W.Packed Y A d → ℂ) := by
    funext p
    obtain ⟨u,y⟩ := p
    by_cases h : u = z
    · subst u;simp [Slice.pin,Finset.sum_apply,Pi.single_apply]
    · simp [Slice.pin,Finset.sum_apply,h]
  erw [eq,map_sum,Finset.sum_apply]
  refine Finset.sum_congr rfl fun y _ => ?_
  erw [map_smul,Pi.smul_apply,smul_eq_mul,W.reverse_entry,if_pos rfl]

variable {A d} {v : W.Source s} (ok : W.AllLines A s d v)

include ok in
theorem fits : Slice.Fits (W.mixed Y A d) (W.bundle_top Y A d)
    (W.place.signs Y) (Slice.pin z (W.incoming Y v)) := by
  rw [Slice.Fits,Slice.onEnds_pin,Slice.pinned (W.balance Y) (W.thin Y),
    ← W.restricted Y v,Slice.moveLabel_eq]
  exact ⟨(onEnds (W.mixed Y A d)).symm (Wave.read endProfile _),by
    rw [LinearEquiv.apply_symm_apply]
    exact EndSpace.complete (W.bundle_balance Y A d) (W.bundle_supported Y z.1 z.2 ok)⟩

include ok in
theorem image :
    Wave.synth (W.incomingProfile Y A d) (W.launch Y A d (W.incoming Y v)) = W.incoming Y v := by
  let a := W.roots Y
  have h := pack_restore (W.place.signs Y) (W.mixed Y A d) rfl (W.bundle_top Y A d)
    (Slice.pin a (W.incoming Y v)) (W.fits Y a ok)
  rw [W.launch_at] at h
  funext x
  rw [← W.restore_at Y A d a, h]
  simp [Slice.pin]

include ok in
theorem launch_norm :
    (∑ y, conj (W.launch Y A d (W.incoming Y v) y) * W.launch Y A d (W.incoming Y v) y) =
      ∑ x, conj (W.incoming Y v x) * W.incoming Y v x := by
  have h := wave_parseval _ (W.incoming_orthonormal Y A d)
    (W.launch Y A d (W.incoming Y v)) (W.launch Y A d (W.incoming Y v))
  refine h.symm.trans ?_
  apply Finset.sum_congr rfl
  intro x _
  exact congrArg (fun v : W.Input Y → ℂ => conj (v x) * v x) (W.image Y ok)

end Tile
end Fourier.Staircase.Sweep
