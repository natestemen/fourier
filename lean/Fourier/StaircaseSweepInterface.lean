import Fourier.StaircaseSweepWalk

/-!
# The remaining register operations at a compressed crossing

The adapters are two exact forward encoders on legal cuts. Each
produces the geometry record for the common physical circuit. Reversing
the output encoder removes that record and restores the spectator tape.
The signed matrix, both particle launches and the error of the walk
are proved, independently of how these two encoders are implemented.
-/

noncomputable section
namespace Fourier.Staircase.Sweep
open CliffordT Cauchy Particle.Tagged RectangleSchedule RectangleSchedule.Geometry

namespace Site
variable {b N p t : ℕ}

def fits (N p t b : ℕ) : data (allocation N p t b) ≤ Deck.qubits (allocation N p t b) :=
  (Deck.capacity _).trans (Nat.le_add_right _ _)

structure Adapters {S : Site b} {q : ℕ} (E : S.Engine N p t q) where
  enter : Circuit (fullSize b q)
  leave : Circuit (fullSize b q)
  input : ∀ x : S.Input → ℂ, eval enter (recorded b q x) = E.packed x
  output : ∀ y : S.Output → ℂ, eval leave (recorded b q y) = E.finished y

namespace Adapters
variable {S : Site b} {q : ℕ} {E : S.Engine N p t q} (D : Adapters E)
    (small : b ≤ 2*N) (fit : data (allocation N p t b) ≤ q)

def instruction (D : Adapters E) : S.Instruction small fit where
  word := D.enter ++ E.walk ++ reverse D.leave
  error bal enough x := by
    rw [eval_append,eval_reverse,← (eval D.leave).isometry.dist_eq
      ((eval D.leave).symm _) _,LinearIsometryEquiv.apply_symm_apply,eval_append,D.input,D.output]
    exact E.walk_error bal enough x

theorem cost : (D.instruction small fit).word.length =
    D.enter.length + E.program.length + D.leave.length := by
  change (D.enter ++ E.walk ++ reverse D.leave).length = _
  rw [List.length_append,List.length_append,reverse_length,E.length]

end Adapters
end Site

variable {b N p t r q : ℕ} {g : Geometry}

structure Wiring (signs : g.Opposite r q) (small : b ≤ 2*N) (p t : ℕ) (K : Synthesis.Routine) where
  cap : g.rank q ≤ b
  balance : g.rank q = Young.Cut.Panel.rowRank g r
  room : r*q ≤ bitReserve b
  atSite : ∀ {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    Site.Adapters ((Site.mk g r q signs a f c cs av adj cap).physical small p t K)

namespace Wiring
variable {signs : g.Opposite r q} {small : b ≤ 2*N} {K : Synthesis.Routine}
    (D : Wiring signs small p t K)

def machine (D : Wiring signs small p t K) : Machine signs small (Site.fits N p t b) where
  cap := D.cap
  balance := D.balance
  room := D.room
  slot av adj := (D.atSite av adj).instruction small (Site.fits N p t b)

theorem rectangle (x : g.OpenInput r q → ℂ) :
    dist (eval D.machine.executed (recorded b (Deck.qubits (allocation N p t b)) x))
      (recorded b (Deck.qubits (allocation N p t b)) (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) :=
  D.machine.rectangle x

theorem cost {L : ℕ} (price : ∀ {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (D.atSite av adj).enter.length + (D.atSite av adj).leave.length ≤ L) :
    D.machine.executed.length ≤ r*q*(L +
      10^36*(K.factor+1)*(allocation N p t b).K*(allocation N p t b).D^7) := by
  apply Machine.gate_bound
  intro a f c cs av adj
  refine ((D.atSite av adj).cost small (Site.fits N p t b)).trans_le ?_
  rw [add_right_comm]
  exact Nat.add_le_add (price av adj)
    ((Site.mk g r q signs a f c cs av adj D.cap).physical_cost small p t K)

end Wiring
end Fourier.Staircase.Sweep
