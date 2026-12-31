import Fourier.StaircaseSweepMobileCell
import Fourier.StaircasePortProcessor

/-!
# A moving sweep specified entirely on Boolean registers

The two tasks at a site are ordinary changes of basis labels. The
corner geometry and every phase have already been compiled into the
public crossing. The first and final labels have no cached diagram.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT RectangleSchedule RectangleSchedule.Geometry Exchange.OpenRun

variable {m b N p t r q : ℕ} {P : Processor b N p t m} {g : Geometry}

structure Journey (B : Alphabet P) (signs : g.Opposite r q) where
  cap : g.rank q ≤ b
  balance : g.rank q = Young.Cut.Panel.rowRank g r
  room : r*q ≤ bitReserve b
  cache : Cache m
  route : Motion cache b r q g
  localMap : ∀ {a f c cs} (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    Conversion cache B (Site.mk g r q signs a f c cs av adj cap)

namespace Journey
variable {B : Alphabet P} {signs : g.Opposite r q} (J : Journey B signs)

def grid : Grid J.cache b N p t signs where
  cap := J.cap
  balance := J.balance
  room := J.room
  edge := J.route.edges
  cell av adj := (J.localMap av adj).slot

def Priced (H L : ℕ) : Prop :=
  (∀ {a cs} (av : Ready r q a cs) (i : ℕ), i < r+q → (J.route.update av i).cost ≤ H) ∧
  ∀ {a f c cs} (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (J.localMap av adj).enter.cost + (J.localMap av adj).leave.cost ≤ L

theorem bounded {H L U : ℕ} (paid : J.Priced H L) (limit : P.word.length ≤ U) :
    J.grid.Bounded H (L+U) := by
  refine ⟨J.route.price paid.1,?_⟩
  intro a f c cs av adj
  exact (J.localMap av adj).cost.trans (Nat.add_le_add (paid.2 av adj) limit)

theorem gates {H L U : ℕ} (paid : J.Priced H L) (limit : P.word.length ≤ U) :
    J.grid.executed.length ≤ r*q*(L+U+2*H) :=
  J.grid.gate_bound (J.bounded paid limit)

theorem rectangle (x : g.OpenInput r q → ℂ) :
    dist (eval J.grid.executed (recorded b m x)) (recorded b m (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) :=
  J.grid.rectangle x

variable {small : b ≤ 2*N} {D : Port.Array.Data N p t b} {K : Synthesis.Routine}

theorem intervals (F : Journey (Port.Array.labels small K D) signs) {H L : ℕ}
    (paid : F.Priced H L) :
    F.grid.executed.length ≤ r*q*(L +
      10^39*(K.factor+1)*(allocation N p t b).K*(allocation N p t b).D^7 + 2*H) :=
  F.gates paid (Port.Cross.length _ (2*b) (depth N p t b) K)

end Journey
end Fourier.Staircase.Sweep.Mobile
