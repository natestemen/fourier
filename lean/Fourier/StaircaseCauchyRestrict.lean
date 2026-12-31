import Fourier.StaircaseCauchyCompress

/-!
# Full padded and occupied-column equations

After restriction the same isometry of signal labels is used by each
launch. It includes the inverse descriptor transform on both sides.
The derivation of the precision bound uses no entrywise summation over
the live ranks.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded Both Lane number payload)
open CliffordT.Antisym Exterior.Padding
namespace Address
open Fmm.Square.Pulse (atLabel isometry)
variable {a : Plan} {t : ℕ} (cap : t ≤ a.K) {h : ℕ}
    {I : Type} [Fintype I] [LinearOrder I] (same : Fintype.card I = t)

theorem padded (right : Bool) (R C : Dictionary (h+1) (guarded a).d)
    (src : I ↪ Bits ((guarded a).d+1)) :
    rawLaunch a cap right R C same src * atLabel (raw a cap) =
      atLabel (raw a cap) * extend (2^a.height) (restrict a cap right R C same src) := by
  ext y x
  rw [Fmm.Square.Pulse.write]
  obtain ⟨i|x,rfl⟩ := toLex.surjective x
  · change rawLaunch _ _ _ _ _ _ _ y (dummy a cap i) = _
    rw [idle_unchanged a cap right R C same src i,Matrix.mul_apply,← Equiv.sum_comp toLex,
      Fintype.sum_sum_type]
    simp [extend,Matrix.one_apply,dummy,atLabel]
  · have h := congrFun (congrFun (lift a cap right R C same src) y) x
    rw [Fmm.Square.Pulse.write] at h
    change rawLaunch _ _ _ _ _ _ _ y (live a cap x) = _
    rw [← h,Matrix.mul_apply,Matrix.mul_apply]
    conv_rhs => rw [← Equiv.sum_comp toLex,Fintype.sum_sum_type]
    simp [extend,live,real,atLabel]

variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict (guarded a) X Y)

def light := (atLabel (live a cap))ᴴ * (wires a).signalMap S

theorem light_eq : atLabel (live a cap) * light cap S = (wires a).signalMap S := by
  apply compress
  intro i y nz
  rw [Wires.signalMap,Fmm.Square.Pulse.write] at nz
  obtain ⟨j,e⟩ := occupied_onto a cap
    (H_adjoint_live (packed a (Wires.signal S i.1 i.2)) nz)
  exact ⟨_,e⟩

theorem light_iso : (light cap S)ᴴ * light cap S = 1 :=
  restrict_iso (light_eq cap S) (Wires.signal_iso _ _)

theorem dist_lift (right : Bool) (R C : Dictionary (h+1) (guarded a).d)
    (src : I ↪ Bits ((guarded a).d+1))
    (M : Matrix (Fin (guarded a).J × Signal X (Option Y)) I ℂ) (z : Exterior.Space I) :
    dist ((restrict a cap right R C same src * atLabel (Particle.Tagged.source a same)).toEuclideanLin z)
      ((light cap S * M).toEuclideanLin z) =
    dist ((rawLaunch a cap right R C same src * atLabel (rank a cap same)).toEuclideanLin z)
      (((wires a).signalMap S * M).toEuclideanLin z) := by
  have e := isometry _ (live a cap).injective
  rw [dist_eq_norm_sub,← norm_of_columns e,map_sub,← dist_eq_norm_sub,← apply_mul,← apply_mul,
    ← Matrix.mul_assoc,lift,Matrix.mul_assoc,labels_mul,← Matrix.mul_assoc (atLabel _) (light _ _),
    light_eq]
  rfl

variable {m c k : ℕ} {S} {R C : Dictionary (h+1) (guarded a).d}
    (A : Layer m c k (h+1) (guarded a).d (guarded a).R (g (guarded a))) (tab : Loaded S R C)

include tab in
theorem right [LinearOrder (Option Y)] (same : Fintype.card (Option Y) = t) (side : A.side = true)
    (z : Exterior.Space (Option Y)) :
    dist ((restrict a cap true R C same S.colLabel * atLabel (Particle.Tagged.source a same)).toEuclideanLin z)
      ((light cap S * Fmm.uniform (guarded a) S.geom.right).toEuclideanLin z) ≤
    Particle.Tagged.arithmetic a * ‖z‖ := by
  refine (dist_lift cap same S true R C S.colLabel (Fmm.uniform (guarded a) S.geom.right) z).trans_le ?_
  exact (wires a).right_error A tab side _ (rank_tag a cap same) z

include tab in
theorem left (same : Fintype.card X = t) (side : A.side = false)
    (z : Exterior.Space X) :
    dist ((restrict a cap false R C same S.rowLabel * atLabel (Particle.Tagged.source a same)).toEuclideanLin z)
      ((light cap S * Fmm.uniform (guarded a) S.geom.left).toEuclideanLin z) ≤
    Particle.Tagged.arithmetic a * ‖z‖ := by
  rw [dist_lift]
  exact (wires a).left_error A tab side _ (rank_tag a cap same) z

end Address
end Fourier.Staircase.Cauchy
