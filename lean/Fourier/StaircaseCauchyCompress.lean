import Fourier.StaircaseCauchyActive

/-!
# Restricting the unitary to the tagged alphabet

A source rank is exchanged with its clean coordinate word. The
opposite endpoint can appear as a dirty input. It goes back to the
rank and is left there by the disabled drive. Every other live word
stays in the occupied band. No output projection is performed by the
circuit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel isometry)
open Particle (product_iso)

theorem compress {n : ℕ} {I J : Type} [Fintype I] (f : I ↪ Bits n) (A : Matrix (Bits n) J ℂ)
    (support : ∀ x y, A y x ≠ 0 → y ∈ Set.range f) :
    atLabel f * ((atLabel f)ᴴ * A) = A := by
  ext y x
  rw [Matrix.mul_apply]
  by_cases e : y ∈ Set.range f
  · obtain ⟨i,rfl⟩ := e
    rw [Finset.sum_eq_single i]
    · rw [Fmm.Square.Pulse.read]
      simp [atLabel]
    · intro j _ ne
      simp [atLabel,f.injective.eq_iff,Ne.symm ne]
    · simp
  · obtain hy : A y x = 0 := by_contra fun h => e (support _ _ h)
    rw [hy]
    apply Finset.sum_eq_zero
    intro i _
    exact mul_eq_zero_of_left (if_neg (show y ≠ f i from fun e' => e ⟨_,e'.symm⟩)) _

theorem restrict_iso {n : ℕ} {I J : Type} [Fintype I] [DecidableEq I] [DecidableEq J]
    {f : I ↪ Bits n} {A : Matrix (Bits n) J ℂ} {B : Matrix I J ℂ}
    (h : atLabel f * B = A) (iso : Aᴴ * A = 1) : Bᴴ * B = 1 := by
  rw [← h,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc (atLabel _)ᴴ,
    isometry _ f.injective,Matrix.one_mul] at iso
  exact iso

open Particle.Tagged (guarded Both Lane number payload)
open CliffordT.Antisym Exterior.Padding
namespace Address
variable (a : Plan) {t : ℕ} (cap : t ≤ a.K) {h : ℕ}
    (right : Bool) (R C : Dictionary (h+1) (guarded a).d)
    {I : Type} [Fintype I] [LinearOrder I] (same : Fintype.card I = t)
    (src : I ↪ Bits ((guarded a).d+1))

def rawLaunch := (wires a).launch right R C src (rank a cap same) (rank_tag a cap same)

def restrict := (atLabel (live a cap))ᴴ * (rawLaunch a cap right R C same src * atLabel (live a cap))

theorem raw_iso :
    (rawLaunch a cap right R C same src)ᴴ * rawLaunch a cap right R C same src = 1 :=
  Wires.launch_iso _ _ _ _ _ _ _

theorem idle_unchanged (i : Fin (2^a.height)) :
    Fixes (dummy a cap i) (rawLaunch a cap right R C same src) := by
  apply (Wires.idle_drive _ _ _ _ (dummy_idle a cap i)).mul
  apply Fixes.permute
  apply Exchange.swap_off
  rintro (j|j) e
  · have h : (toLex (.inl i) : Both a t) = real _ (Particle.Tagged.source a same j) :=
      (raw a cap).injective e
    simp [real] at h
  · have eq : dummy a cap i = (wires a).start right src j := e
    have h := (dummy_idle a cap i).run
    rw [eq,Wires.start,Wires.rd_run] at h
    contradiction

theorem live_closed (x : Lane a t) (y : Word a)
    (nz : (rawLaunch a cap right R C same src * atLabel (live a cap)) y x ≠ 0) :
    y ∈ Set.range (live a cap) := by
  let w := wires a
  let p := w.pair right src (rank a cap same) (rank_tag a cap same)
  rw [Fmm.Square.Pulse.write,rawLaunch,Wires.launch,Wires.shift,Fmm.Square.Pulse.write] at nz
  change w.drive right R C y (Exchange.swap p (live a cap x)) ≠ 0 at nz
  have done (z : Word a) (hz : Occupied a z) (hn : w.drive right R C y z ≠ 0) :
      y ∈ Set.range (live a cap) := by
    obtain ⟨i,e⟩ := occupied_onto a cap (drive_live right R C hz hn)
    exact ⟨_,e⟩
  by_cases e : ∃ i, p i = live a cap x
  · obtain ⟨i,eq⟩ := e
    rw [← eq,Exchange.swap_at] at nz
    cases i with
    | inl j => exact done _ (packed a (Wires.seed _ right (src j) (fun _ => false) false)) nz
    | inr j =>
      change w.drive right R C y (rank a cap same j) ≠ 0 at nz
      have e : y = rank a cap same j := by
        by_contra ne
        exact nz ((w.idle_drive right R C (rank_idle a cap same j) y).trans (if_neg ne))
      exact ⟨Particle.Tagged.source a same j,e.symm⟩
  · rw [Exchange.swap_off p _ (fun i hi => e ⟨i,hi.symm⟩)] at nz
    obtain ⟨i|j,rfl⟩ := toLex.surjective x
    · obtain ⟨u,rfl⟩ := (Particle.Tagged.indices same).surjective i
      exact (e ⟨.inl u,rfl⟩).elim
    · exact done _ (occupied_live a cap j) nz

theorem lift :
    atLabel (live a cap) * restrict a cap right R C same src =
      rawLaunch a cap right R C same src * atLabel (live a cap) :=
  compress _ _ (live_closed a cap right R C same src)

theorem unitary :
    (restrict a cap right R C same src)ᴴ * restrict a cap right R C same src = 1 :=
  restrict_iso (lift a cap right R C same src)
    (product_iso (raw_iso a cap right R C same src) (isometry _ (live a cap).injective))

end Address
end Fourier.Staircase.Cauchy
