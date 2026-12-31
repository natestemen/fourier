import Fourier.StaircaseParticlePorts
import Fourier.PaddedWindow

/-!
# Signed exterior windows from simultaneous one-pass launches

A device consists of two physical launch words and two Boolean
calculations on a common tape. The tests are specified on bits, the
launches on arbitrary joint signals, and their exact reference columns
on occupied sources. No estimate for an amplified walk, a determinant
or an antisymmetric state is an input to the result.
-/

open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior CliffordT CliffordT.Antisym
open Exterior Exterior.Batch Exterior.Padding
open Fmm.Square.Pulse (atLabel isometry)

variable {m q : ℕ} {a : Plan} {X Y Ω : Type}

structure Device (a : Plan) (m q : ℕ) where
  right : Circuit q
  left : Circuit q
  cr : ℕ
  cl : ℕ
  testRight : Tests m cr (2^a.height)
  testLeft : Tests m cl (2^a.height)
  roomRight : m+cr ≤ q
  roomLeft : m+cl ≤ q

namespace Device
variable (d : Device a m q)
    (fit : Boolean.Arithmetic.Transfer.wires a.height (Antisym.bits a) ≤ q)

include d in
theorem space : m ≤ q := (Nat.le_add_right _ _).trans d.roomRight

def packet : Packet q :=
  ⟨d.right,d.left,d.testRight.word d.roomRight,d.testLeft.word d.roomLeft⟩

def particles := d.packet.program a.rounds
def exterior := sandwich fit d.particles

theorem price : (d.exterior fit).length ≤
    3200000*a.K*a.D^3 + ((2*a.rounds+1)*(d.right.length+d.left.length) +
      a.rounds*(30*d.cr+2^a.height+(30*d.cl+2^a.height))) := by
  apply (sector_gates a fit d.particles).trans
  rw [particles,Packet.length]
  exact Nat.add_le_add_left (Nat.add_le_add_left (Nat.mul_le_mul_left _
    (Nat.add_le_add (d.testRight.price d.roomRight) (d.testLeft.price d.roomLeft))) _) _

theorem gates (A : ℕ)
    (hr : d.right.length ≤ A*a.K*a.D^6) (hl : d.left.length ≤ A*a.K*a.D^6)
    (hcr : d.cr ≤ A*a.K*a.D^6) (hcl : d.cl ≤ A*a.K*a.D^6) :
    (d.exterior fit).length ≤ (3200128+2050*A)*a.K*a.D^7 := by
  have t : 2*a.rounds+1 ≤ 65*a.D := by have := a.rounds_bound; have := a.size_pos; omega
  have u := Nat.mul_le_mul t (Nat.add_le_add hr hl)
  have v : 2^a.height ≤ 2*a.K := a.overhead
  have w := Nat.mul_le_mul a.rounds_bound (Nat.add_le_add
    (Nat.add_le_add (Nat.mul_le_mul_left 30 hcr) v)
    (Nat.add_le_add (Nat.mul_le_mul_left 30 hcl) v))
  have small := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 3 ≤ 7))
  have depth := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 1 ≤ 7))
  apply (d.price fit).trans
  linarith only [u,w,small,depth]

noncomputable section
variable [Fintype X] [Fintype Y] [Fintype Ω] [LinearOrder X] [LinearOrder Y] [LinearOrder Ω]
    {G : Fmm.Geometry a.d X Y} (b : Signals a Ω ↪ Bits m)
    (capY : Fintype.card Y ≤ a.K) (capX : Fintype.card X ≤ a.K)
    (u : Model (Ω := Ω) a G)

def allowance (a : Plan) : ℝ :=
  ((a.round.d:ℝ)+2)*((a.round.K:ℝ)*Fmm.Gate.allowance a.round.guarded)

def port : Port (Seeds a) (2^a.height) q (Alphabet (2^a.height) Ω) :=
  Code.encode (tapeCode d.space b)

structure Correct : Prop where
  src : Aligned a fit d.space b capY u.input
  dst : Aligned a fit d.space b capX u.output
  launchRight : Runs (d.port b) (d.port b) d.right (extend (2^a.height) u.right) (allowance a)
  launchLeft : Runs (d.port b) (d.port b) d.left (extend (2^a.height) u.left) (allowance a)
  flagsRight : ∀ t x i, d.testRight.tape.values (b (t,x)) (d.testRight.out i) =
    paddedFires u.input false (x i)
  flagsLeft : ∀ t x i, d.testLeft.tape.values (b (t,x)) (d.testLeft.out i) =
    paddedFires u.output true (x i)

variable {d fit b capY capX u}

theorem Correct.implements (h : d.Correct fit b capY capX u) :
    d.packet.Implements (d.port b) u.right u.left (atLabel u.input) (atLabel u.output)
      (allowance a) := by
  refine ⟨u.right_iso,u.left_iso,isometry _ u.input.injective,isometry _ u.output.injective,
    h.launchRight,h.launchLeft,?_,?_⟩
  · exact d.testRight.padded u.input d.roomRight d.space b false h.flagsRight
  · exact d.testLeft.padded u.output d.roomLeft d.space b true h.flagsLeft

theorem Correct.acts (h : d.Correct fit b capY capX u) (orth : G.matrixᴴ * G.matrix = 1) :
    Acts a fit capY capX d.particles G.matrix := by
  have e := h.implements.live a orth (u.cross a G)
    (I := tuples fit (labels a capY)) (O := tuples fit (labels a capX))
    (aligned_port a fit d.space b capY u.input h.src)
    (aligned_port a fit d.space b capX u.output h.dst)
  have bound : (a.launches:ℝ)*allowance a ≤ particleBudget a := by
    rw [allowance,← mul_assoc]
    exact a.round.guarded_walk
  exact e.weaken bound

open DiagramWindow

variable {R S : YoungDiagram} (c : Compatible R S)
    (w : (window c).Placement a)

set_option maxHeartbeats 800000 in
theorem placed {u : Model (Ω := Ω) (Y := WithTop (window c).Y) a
    (w.strict (windowNodes c) (windowWeights c)).geom}
    (ok : d.Correct fit b (input_cap c w) w.size u)
    {h : ℕ} (le : Fintype.card (window c).Forced ≤ h)
    (hk : residual c h ≤ a.K) (x : Exterior.Space ((window c).In h)) :
    dist (eval (d.exterior fit) (entry c le w fit hk x))
      (exit c le w fit hk (((window c).block h).toEuclideanLin x)) ≤ tol a.r * ‖x‖ :=
  placed_error c le w fit (ok.acts (w.strict (windowNodes c) (windowWeights c)).orthogonal.1) hk x

end
end Device
end Fourier.Staircase.Particle
