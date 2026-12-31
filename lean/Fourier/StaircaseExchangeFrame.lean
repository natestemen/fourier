import Fourier.StaircaseExchangeRate
import Fourier.StaircaseSweepDeck

/-!
# One open crossing or a masked step on a compressed frontier

The logical spaces may change at every slot. A real step consumes one
pending cell and sends its compressed input through the signed window.
A masked step preserves the entire input, including the pending table.
The physical implementations below need accuracy only on these cuts.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.Geometry CliffordT

structure Frame where
  geom : Geometry
  boundary : Frontier
  pending : List Cell

namespace Frame
variable (u : Frame)

abbrev Key := u.geom.Cut u.boundary u.pending
abbrev Data := u.Key → ℂ

def mass (v : u.Data) := ∑ i, ‖v i‖^2

end Frame

variable {m N p r : ℕ} {u v : Frame}

def source (S : Sweep.Site m) : Frame := ⟨S.geom,S.src,S.cell :: S.todo⟩
def target (S : Sweep.Site m) : Frame := ⟨S.geom,S.dst,S.todo⟩

inductive Tick (m : ℕ) : Frame → Frame → Type
  | cell (S : Sweep.Site m) : Tick m (source S) (target S)
  | idle (a : Frame) : Tick m a a

namespace Tick

def label : Tick m u v → Option Cell
  | .cell S => some S.cell
  | .idle _ => none

def step : Tick m u v → u.Data → v.Data
  | .cell S => S.crossing.layer
  | .idle _ => id

theorem preserve (w : Tick m u v) (x : u.Data) : v.mass (w.step x) = u.mass x := by
  cases w with
  | cell S => exact S.layer_mass x
  | idle => rfl

def Sector : Tick m u v → Type
  | .cell S => S.Live
  | .idle a => a.Key

instance sectors (w : Tick m u v) : Fintype w.Sector := by
  cases w with
  | cell S => exact inferInstanceAs (Fintype S.Live)
  | idle => exact inferInstanceAs (Fintype u.Key)

end Tick

open Staircase.Cauchy

abbrev count (a : FiniteExterior.Plan) := Deck.working a + Deck.size a
abbrev capacity (N p r m : ℕ) := count (Sweep.allocation N p r m)

def ready (a : FiniteExterior.Plan) :
    Deck.width a + Cauchy.scratch (Particle.Tagged.guarded a) ≤ Deck.working a := le_rfl

def bare (a : FiniteExterior.Plan) : State (count a) := Hardware.Idle.standby (ready a)

theorem bare_norm (a : FiniteExterior.Plan) : ‖bare a‖ = 1 := Hardware.Idle.norm (ready a)

def empty (a : FiniteExterior.Plan) (z : ℂ) : State (count a) := z • bare a

theorem empty_norm (a : FiniteExterior.Plan) (z : ℂ) : ‖empty a z‖ = ‖z‖ := by
  rw [empty,norm_smul,bare_norm,mul_one]

private theorem scale {n : ℕ} {d : ℝ} {x : State n} {G : Circuit n}
    (bound : dist (eval G x) x ≤ d) (unit : ‖x‖ = 1) (z : ℂ) :
    dist (eval G (z • x)) (z • x) ≤ d*‖z • x‖ := by
  rw [map_smul,dist_eq_norm_sub,← smul_sub,norm_smul,← dist_eq_norm_sub,norm_smul,unit,mul_one,
    mul_comm d]
  exact mul_le_mul_of_nonneg_left bound (norm_nonneg _)

set_option maxHeartbeats 1600000 in
theorem empty_error (a : FiniteExterior.Plan) (L : Synthesis.Routine) (z : ℂ) :
    dist (eval (Deck.word a L) (empty a z)) (empty a z) ≤ tol a.r * ‖empty a z‖ := by
  unfold empty bare
  exact @scale (Deck.working a + Deck.size a) (tol a.r) (Hardware.Idle.standby (ready a))
    (Deck.physical L (ready a)) (Hardware.Idle.pass (ready a) L) (Hardware.Idle.norm (ready a)) z

end Fourier.Staircase.Exchange.OpenRun
