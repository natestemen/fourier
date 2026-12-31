import Fourier.StaircaseFourierWave

/-!
# The physical tagged register

Every branch uses the same number of payload wires. A physical word
can act differently on different tags. Its action must hold coherently,
including when the public block contains ghost and empty bands.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT

variable {b q Q : ℕ} {R : Type} [Fintype R] {s : Orientation}

abbrev Bundle (b : ℕ) (R : Type) [Fintype R] (q : ℕ) :=
  PiLp 2 (fun _ : Tag b R => State q)

abbrev Address (b : ℕ) (R : Type) (q Q : ℕ) := (Tag b R × Bits q) ↪ Bits Q

def store (A : Address b R q Q) : Bundle b R q →ₗᵢ[ℂ] State Q :=
  Chunks.fromInner
    (fun u => Code.encode A (WithLp.toLp 2 (fun i => u.ofLp i.1 i.2))) (by
      intro x y
      rw [LinearIsometry.inner_map_map,PiLp.inner_apply,Fintype.sum_prod_type,
        PiLp.inner_apply]
      refine Finset.sum_congr rfl fun z _ => ?_
      rw [PiLp.inner_apply])

def bundle (E : Maps b R s q) (late out : Bool) : Source b R →ₗᵢ[ℂ] Bundle b R q :=
  Chunks.fromInner (fun x => WithLp.toLp 2 (field E late out x))
    (fun x y => (PiLp.inner_apply _ _).trans (field_ip E late out x y))

def view (A : Address b R q Q) (E : Maps b R s q) (late out : Bool) :=
  (store A).comp (bundle E late out)

theorem placed_norm {n : ℕ} (T : Sweep.TapeMap n s q) (P : Chunks.Position n)
    (v : GroupN n → ℂ) : ‖T.placed P.reach v‖ = Sweep.amplitudeNorm v := by
  rw [Sweep.TapeMap.placed,Sweep.TapeMap.atCut,LinearIsometry.norm_map,
    EuclideanSpace.norm_eq]
  exact Sweep.TapeMap.physical_norm P.reach s v

def direction : Bool → Orientation
  | false => .horizontal
  | true => .vertical

def layoutAt (big : M ≤ b) (z : Tag b R) (h : Sweep.Complete z.2.2) :=
  Sweep.Layout.mk big (Nat.le_of_lt_succ z.1.isLt) z.2.2 h

theorem active (big : M ≤ b) (late : Bool) (x : Source b R) (z : Tag b R)
    (h : Sweep.Complete z.2.2) :
    Sweep.WordSigned (layoutAt big z h).label (direction late) (sortedAt late x z) := by
  have eq : Sweep.directions (direction late) = reading (b := b) late := by
    cases late
    · exact Sweep.horizontal_first _
    exact Sweep.vertical_last _
  apply (layoutAt big z h).prepared _ (v := savedAt late x z)
  rw [eq]
  exact loaded_signed _ _ _

theorem absent (late out : Bool) (E : Maps b R s q) (x : Source b R) (z : Tag b R)
    (h : ¬Sweep.Complete z.2.2) : field E late out x z = 0 := by
  have hz : savedAt late x z = 0 := Sweep.zero_of_incomplete h (loaded_signed _ _ _)
  simp only [field,sortedAt,hz,map_zero,Sweep.TapeMap.placed,Sweep.TapeMap.atCut]
  exact map_zero _

def applyAt (words : Tag b R → Circuit q) (x : Bundle b R q) : Bundle b R q :=
  WithLp.toLp 2 fun z => eval (words z) (x.ofLp z)

theorem applyAt_close {a u : Bundle b R q} {δ : ℝ} (hd : 0 ≤ δ)
    (words : Tag b R → Circuit q)
    (h : ∀ z, dist (eval (words z) (a.ofLp z)) (u.ofLp z) ≤ δ * ‖a.ofLp z‖) :
    dist (applyAt words a) u ≤ δ * ‖a‖ := by
  apply (sq_le_sq₀ dist_nonneg (mul_nonneg hd (norm_nonneg _))).mp
  rw [PiLp.dist_sq_eq_of_L2,mul_pow,PiLp.norm_sq_eq_of_L2,Finset.mul_sum]
  refine Finset.sum_le_sum fun z _ => ?_
  rw [← mul_pow]
  exact pow_le_pow_left₀ dist_nonneg (h z) 2

end Fourier.Staircase.Transform
