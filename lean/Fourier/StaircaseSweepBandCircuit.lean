import Fourier.StaircaseSweepOrdinary
import Fourier.StaircaseSweepMachine

/-!
# A circuit-level band pair conditional on its primitive implementations

Both word circuits are specified in their forward directions. The entrance
is run in reverse. In particular, its action on unused ordinary inputs is
irrelevant, and no inverse or cleanup estimate is assumed.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep
open CliffordT RectangleSchedule RectangleSchedule.Geometry Particle.Tagged Strip

private theorem norm_from_inner {ι κ : Type} [Fintype ι] [Fintype κ] {x : ι → ℂ} {y : κ → ℂ}
    (e : (∑ i, conj (x i) * x i) = ∑ j, conj (y j) * y j) :
    amplitudeNorm x = amplitudeNorm y := by
  apply congrArg Real.sqrt
  apply Complex.ofReal_injective
  rw [Complex.ofReal_sum,Complex.ofReal_sum]
  have eq (a : ℂ) : ((‖a‖^2:ℝ):ℂ) = conj a * a := by
    rw [mul_comm,Complex.mul_conj,Complex.normSq_eq_norm_sq]
  simp only [eq,e]

private theorem three {q : ℕ} (U V H : Circuit q) (x a c y : State q) {ε δ γ : ℝ}
    (load : dist (eval U a) x ≤ ε) (middle : dist (eval V a) c ≤ δ)
    (unload : dist (eval H c) y ≤ γ) :
    dist (eval (reverse U ++ V ++ H) x) y ≤ ε+δ+γ := by
  rw [eval_append,eval_append,eval_reverse]
  refine (dist_triangle _ (eval H c) _).trans (add_le_add ?_ unload)
  rw [(eval H).isometry.dist_eq]
  refine (dist_triangle _ (eval V a) _).trans (add_le_add ?_ middle)
  rw [(eval V).isometry.dist_eq,← (eval U).isometry.dist_eq ((eval U).symm x) a,
    LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact load

namespace Tile
variable {n b N p t m : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)
    (fit : n ≤ b) (large : b ≤ 2*N) (ports : Particle.Tagged.data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)

theorem launch_mass {A : W.Shapes} {d : Orientation} {v : W.Source s}
    (ok : W.AllLines A s d v) :
    amplitudeNorm (W.launch Y A d (W.incoming Y v)) = amplitudeNorm (W.incoming Y v) :=
  norm_from_inner (W.launch_norm Y ok)

def oldState (x : W.Input Y → ℂ) :=
  Code.encode (W.fromBits Y d fit large p t room) (WithLp.toLp 2 x)
def newState (y : W.Output Y → ℂ) :=
  Code.encode (W.toBits Y d fit large p t z room) (WithLp.toLp 2 y)

structure Assembly (leftError rightError : ℝ) where
  machine : Machine (W.mixed Y A d) large ports
  old : Circuit (Site.fullSize b m)
  new : Circuit (Site.fullSize b m)
  oldForward : ∀ a : W.Packed Y A d → ℂ,
    dist (eval old (recorded b m a))
      (W.oldState Y d fit large room (Wave.synth (W.incomingProfile Y A d) a)) ≤
      leftError * amplitudeNorm a
  newForward : ∀ c : W.Crossed Y A d → ℂ,
    dist (eval new (recorded b m c))
      (W.newState Y d z fit large room (Wave.synth (W.outgoingProfile Y A d z) c)) ≤
      rightError * amplitudeNorm c

namespace Assembly
variable {W Y A d z fit large ports room} {ε δ : ℝ}
    (P : W.Assembly Y A d z fit large ports room ε δ)

def gates := reverse P.old ++ P.machine.executed ++ P.new

theorem cost {L : ℕ} (bound : P.machine.Bounded L) :
    P.gates.length ≤ P.old.length + (W.meeting A d).cells*L + P.new.length := by
  rw [gates,List.length_append,List.length_append,reverse_length]
  exact Nat.add_le_add_right (Nat.add_le_add_left (P.machine.gate_bound bound) _) _

/-- The middle circuit can use an internal cache. Only its two
endpoint records, and its complete register error, are prescribed. -/
theorem through (old mid new : Circuit (Site.fullSize b m))
    (input : ∀ a : W.Packed Y A d → ℂ,
      dist (eval old (recorded b m a))
        (W.oldState Y d fit large room (Wave.synth (W.incomingProfile Y A d) a)) ≤
        ε * amplitudeNorm a)
    (action : ∀ a : W.Packed Y A d → ℂ,
      dist (eval mid (recorded b m a))
        (recorded b m (Geometry.rectangle (W.mixed Y A d) a)) ≤
        ((W.meeting A d).cells:ℝ)*(tol (allocation N p t b).r * amplitudeNorm a))
    (output : ∀ c : W.Crossed Y A d → ℂ,
      dist (eval new (recorded b m c))
        (W.newState Y d z fit large room (Wave.synth (W.outgoingProfile Y A d z) c)) ≤
        δ * amplitudeNorm c)
    {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval (reverse old ++ mid ++ new) (W.oldState Y d fit large room (W.incoming Y v)))
      (W.newState Y d z fit large room (W.process Y A d z v)) ≤
        (ε + ((W.meeting A d).cells:ℝ)*tol (allocation N p t b).r + δ) *
          amplitudeNorm (W.incoming Y v) := by
  let a := W.launch Y A d (W.incoming Y v)
  let c := Geometry.rectangle (W.mixed Y A d) a
  have mass : amplitudeNorm a = amplitudeNorm (W.incoming Y v) := W.launch_mass Y ok
  have exit : amplitudeNorm c = amplitudeNorm a :=
    norm_from_inner (rectangle_unitary (W.mixed Y A d) a a)
  have first := input a
  rw [show Wave.synth (W.incomingProfile Y A d) a = W.incoming Y v from W.image Y ok] at first
  have last := output c
  rw [exit] at last
  rw [W.stages,← mass,add_mul,add_mul,mul_assoc]
  exact three old mid new _ _ _ _ first (action a) last

theorem close {v : W.Source s} (ok : W.AllLines A s d v) :
    dist (eval P.gates (W.oldState Y d fit large room (W.incoming Y v)))
      (W.newState Y d z fit large room (W.process Y A d z v)) ≤
        (ε + ((W.meeting A d).cells:ℝ)*tol (allocation N p t b).r + δ) *
          amplitudeNorm (W.incoming Y v) :=
  through P.old P.machine.executed P.new P.oldForward P.machine.rectangle P.newForward ok

end Assembly
end Tile
end Fourier.Staircase.Sweep
