import Fourier.StaircaseProfilePad
import Fourier.StaircaseSweepBandCircuit

/-!
# From basis columns to a coherent approximation

The entry code is injective on every legal endpoint of the packed
grid. We use the operator estimate once on the whole superposition,
avoiding a loss proportional to its number of nonzero coefficients.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT Sweep RectangleSchedule RectangleSchedule.Geometry

variable {b m : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

def supplied (b m : ℕ) (x : g.Cut a cs) : State (Site.fullSize b m) :=
  ket (Sweep.pad b m (Store.code b (bitReserve b) x))

theorem norm_recorded (inj : Function.Injective (Store.code b (bitReserve b)
    (g := g) (a := a) (cs := cs))) (v : g.Cut a cs → ℂ) :
    ‖recorded b m v‖ = amplitudeNorm v := by
  rw [recorded_eq (e := ⟨_,inj⟩) (h := fun _ => rfl),LinearIsometry.norm_map]
  unfold amplitudeNorm
  exact (Real.sqrt_sq (norm_nonneg _)).symm.trans
    (congrArg Real.sqrt (EuclideanSpace.norm_sq_eq _))

variable {J : Type} [Fintype J] (P : Pulse (Site.fullSize b m))
    (code : J ↪ Bits (Site.fullSize b m)) (U : g.Cut a cs → J → ℂ)
    (v : g.Cut a cs → ℂ)

theorem matrix (columns : ∀ i, P.exactOp (supplied b m i) =
    ∑ j, U i j • ket (code j)) :
    P.exactOp (recorded b m v) = Code.encode code (WithLp.toLp 2 (Wave.synth U v)) := by
  let y : EuclideanSpace ℂ J := WithLp.toLp 2 (Wave.synth U v)
  change P.exactOp _ = Code.encode code y
  conv_rhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr y]
  rw [map_sum]
  change P.exactOp (∑ i, v i • supplied b m i) = _
  simp only [map_sum,map_smul,columns,Finset.smul_sum,smul_smul,Code.basis]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  change (∑ i, (v i * U i j) • ket (code j)) = (∑ i, v i * U i j) • ket (code j)
  rw [Finset.sum_smul]

theorem approximate
    (inj : Function.Injective (Store.code b (bitReserve b) (g := g) (a := a) (cs := cs)))
    (columns : ∀ i, P.exactOp (supplied b m i) = ∑ j, U i j • ket (code j)) :
    dist (eval P.gates (recorded b m v)) (Code.encode code (WithLp.toLp 2 (Wave.synth U v))) ≤
      P.err * amplitudeNorm v := by
  rw [← matrix P code U v columns,← norm_recorded (m := m) inj v]
  exact P.close _

end Fourier.Staircase.Profile
