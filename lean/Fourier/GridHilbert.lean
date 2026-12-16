import Fourier.GridNorm

/-!
# Clean Hilbert spaces at every stage of a round

Put the dependent cuts into Euclidean coordinates. Each prefix, including
the two stages inside a meeting, is a linear isometry on the entire
coherent input space. Those images can be used as local error promises.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Layout Strip Geometry Arbitrary Carrier.Circuit

variable {n b : ℕ} {k : Site b} {s : Orientation}
    {C : Cuts n b} {R : Type} [Fintype R]

abbrev LabelsAt (s : Orientation) (P : Position n) := (grid s).Cut P.path P.pending

abbrev Register (C : Cuts n b) (s : Orientation) (R : Type) :=
  Σ d : Fin (n+1), R × (Σ m : Record d.val b, LabelsAt s (C d m))

abbrev RegisterSpace (C : Cuts n b) (s : Orientation) (R : Type) :=
  EuclideanSpace ℂ (Register C s R)

def pack (z : Joint C s R) : RegisterSpace C s R :=
  WithLp.toLp 2 fun i => z i.1 i.2.1 i.2.2.1 i.2.2.2

def unpack (z : RegisterSpace C s R) : Joint C s R :=
  fun d r m y => z ⟨d,r,m,y⟩

theorem pack_inner (v w : Joint C s R) :
    inner ℂ (pack v) (pack w) = jointIP v w := by
  rw [PiLp.inner_apply,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun y _ => ?_
  rw [RCLike.inner_apply,mul_comm]
  rfl

/-- Recover complex linearity directly from the two-vector identity,
without any surjectivity requirement on the clean image. -/
def fromInner {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    [NormedAddCommGroup F] [InnerProductSpace ℂ F] (f : E → F)
    (h : ∀ x y, inner ℂ (f x) (f y) = inner ℂ x y) : E →ₗᵢ[ℂ] F :=
  LinearMap.isometryOfInner (f := {
    toFun := f
    map_add' := by
      intro x y
      apply sub_eq_zero.mp
      apply (inner_self_eq_zero (𝕜 := ℂ)).mp
      simp only [inner_sub_left,inner_sub_right,inner_add_left,inner_add_right,h]
      ring
    map_smul' := by
      intro c x
      apply sub_eq_zero.mp
      apply (inner_self_eq_zero (𝕜 := ℂ)).mp
      simp only [RingHom.id_apply,inner_sub_left,inner_sub_right,inner_smul_left,
        inner_smul_right,h]
      ring
  }) h

theorem wave_inner (C : Cuts n b) (s : Orientation) (x y : EuclideanSpace ℂ (Input n R)) :
    jointIP (waveAt C s x) (waveAt C s y) = inner ℂ x y := by
  rw [waveAt_ip,PiLp.inner_apply]
  exact Finset.sum_congr rfl fun i _ => by rw [RCLike.inner_apply,mul_comm]

def atCut (C : Cuts n b) (s : Orientation) (R : Type) [Fintype R] :
    EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] RegisterSpace C s R :=
  fromInner (fun x => pack (waveAt C s x)) fun x y =>
    (pack_inner _ _).trans (wave_inner C s x y)

namespace Round
variable (a : Round n b k) (sch : Schedule b) (s : Orientation) (R : Type) [Fintype R]

def entered : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] RegisterSpace a.src s R :=
  fromInner (fun x => pack (a.enter (waveAt a.src s x))) fun x y => by
    rw [pack_inner,enter_ip,wave_inner]

def processed : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] RegisterSpace a.dst s R :=
  fromInner (fun x => pack (a.process sch (a.enter (waveAt a.src s x)))) fun x y => by
    rw [pack_inner,process_ip _ _ (a.ready sch x) (a.ready sch y),enter_ip,wave_inner]

theorem left (x : EuclideanSpace ℂ (Input n R)) :
    pack (a.leave (unpack (a.processed sch s R x))) = atCut a.dst s R x :=
  congrArg pack (a.advance sch x)

end Round

def atOutput (n b : ℕ) (s : Orientation) (R : Type) [Fintype R] :
    EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] RegisterSpace (endCuts n b) s R :=
  fromInner (fun y => pack (blankOut b s y)) fun v w => by
    obtain ⟨x,rfl⟩ := (unitary (canonical n)).surjective v
    obtain ⟨y,rfl⟩ := (unitary (canonical n)).surjective w
    dsimp only
    rw [← release_eq,← release_eq,pack_inner,clearAll_ip,wave_inner,
      LinearIsometryEquiv.inner_map_map]

end Fourier.RectangleSchedule.UnitGrid.Chunks
