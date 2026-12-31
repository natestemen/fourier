import Fourier.StaircaseSweepPorts

/-!
# A mixed crossing controlled by the entire exterior assignment

A sector keeps all nonincident shapes and all other unspent bits.
The error of the direct sum is the per-sector error, with no factor
for the number of possible spectators.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Site
open Particle.Tagged CliffordT

variable {b N p t q : ℕ} (S : Site b) (small : b ≤ 2*N)
    (fit : data (allocation N p t b) ≤ q)

abbrev Joint (q : ℕ) := PiLp 2 (fun _ : S.Live => State q)

def pack (x : S.Input → ℂ) : S.Joint q :=
  WithLp.toLp 2 (fun z => S.load z small fit x)
def readout (y : S.Output → ℂ) : S.Joint q :=
  WithLp.toLp 2 (fun z => S.unload z small fit y)

theorem pack_mass (x : S.Input → ℂ) :
    ‖S.pack small fit x‖^2 = ∑ i, ‖x i‖^2 := by
  rw [PiLp.norm_sq_eq_of_L2,← S.start_mass]
  exact Finset.sum_congr rfl (fun z _ => congrArg (· ^ 2) (S.load_norm z small fit x))

theorem readout_mass (y : S.Output → ℂ) :
    ‖S.readout small fit y‖^2 = ∑ i, ‖y i‖^2 := by
  rw [PiLp.norm_sq_eq_of_L2,← S.finish_mass]
  exact Finset.sum_congr rfl (fun z _ => congrArg (· ^ 2) (S.unload_norm z small fit y))

theorem step_norm (x : S.Input → ℂ) :
    ‖S.readout small fit (S.crossing.layer x)‖ = ‖S.pack small fit x‖ :=
  (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (by
    rw [S.readout_mass,S.layer_mass,S.pack_mass])

def act {ι : Type} (ops : ι → State q ≃ₗᵢ[ℂ] State q)
    (v : PiLp 2 (fun _ : ι => State q)) : PiLp 2 (fun _ : ι => State q) :=
  WithLp.toLp 2 fun z => ops z (v.ofLp z)

theorem equal_dist {ι : Type} [Fintype ι] (ops : ι → State q ≃ₗᵢ[ℂ] State q)
    (v w : PiLp 2 (fun _ : ι => State q)) :
    dist (act ops v) (act ops w) = dist v w := by
  apply (sq_eq_sq₀ dist_nonneg dist_nonneg).mp
  rw [PiLp.dist_sq_eq_of_L2,PiLp.dist_sq_eq_of_L2]
  apply Finset.sum_congr rfl
  intro z _
  exact congrArg (· ^ 2) ((ops z).isometry.dist_eq (v.ofLp z) (w.ofLp z))

private theorem combine {ι : Type} [Fintype ι] (ops : ι → State q ≃ₗᵢ[ℂ] State q)
    (v w : PiLp 2 (fun _ : ι => State q)) (e : ℝ) (nn : 0 ≤ e)
    (err : ∀ z, dist (ops z (v.ofLp z)) (w.ofLp z) ≤ e * ‖v.ofLp z‖) :
    dist (act ops v) w ≤ e * ‖v‖ := by
  apply le_of_sq_le_sq _ (by positivity)
  rw [PiLp.dist_sq_eq_of_L2,mul_pow,PiLp.norm_sq_eq_of_L2,Finset.mul_sum]
  refine Finset.sum_le_sum fun z _ => ?_
  rw [← mul_pow]
  exact pow_le_pow_left₀ dist_nonneg (err z) _

variable (r l : S.Live → Circuit q)
def ops (z : S.Live) : State q ≃ₗᵢ[ℂ] State q := eval (circuit fit (r z) (l z))

set_option maxHeartbeats 600000 in
theorem controlled (ok : ∀ z, S.ReadyPair z small fit (r z) (l z)) (x : S.Input → ℂ) :
    dist (act (q := q) (S.ops fit r l) (S.pack small fit x))
      (S.readout small fit (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * ‖S.pack small fit x‖ := by
  refine combine (q := q) (S.ops fit r l) (S.pack small fit x)
    (S.readout small fit (S.crossing.layer x)) _ (tol_nonneg _) ?_
  intro z
  have h := S.one z small fit (ok z) x
  rw [← S.load_norm z small fit x] at h
  simp only [ops,pack,readout,WithLp.ofLp_toLp]
  exact h

end Fourier.Staircase.Sweep.Site
