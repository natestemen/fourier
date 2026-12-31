import Fourier.StaircaseExchangeCutRun
import Fourier.StaircaseCauchyMixed
import Fourier.RibbonPadded

/-!
# Signed ribbon ports on the physical square circuit

The two midpoint isometries include the forced signs and ordered
component subsets. The enlarged interlacing problem uses one extra,
unoccupied pole. Its truncation error is inside the common tolerance,
including the amplitude that escapes the occupied labels.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Contents Exterior DiagramWindow.Ribbon FiniteExterior
open Staircase.Cauchy

abbrev bank (a : Plan) := Deck.working (Far.plan a) + Deck.size (Far.plan a)

def enough (a : Plan) :
    Deck.width (Far.plan a) + Cauchy.scratch (Particle.Tagged.guarded (Far.plan a)) ≤
      Deck.working (Far.plan a) := le_rfl

abbrev Event (a : Plan) := Far.Event (enough a)

variable {m k h v N : ℕ} {K : Shape m} {B : Shape (m+k+h)} {a : Plan}

theorem direct_event (L : Synthesis.Routine) {x y : State (bank a)} (e : Event a x y) :
    dist (eval (Deck.physical L (enough a)) x) y ≤ tol a.r * ‖x‖ :=
  @Far.event a (Deck.working (Far.plan a)) (enough a) L x y e

theorem inverse_event (L : Synthesis.Routine) {x y : State (bank a)} (e : Event a x y) :
    dist (eval (reverse (Deck.physical L (enough a))) y) x ≤ tol a.r * ‖y‖ :=
  @Far.reverse_event a (Deck.working (Far.plan a)) (enough a) L x y e

structure Ribbon (a : Plan) (K : Shape m) (B : Shape (m+k+h)) (v N : ℕ) where
  thin : Thin K.val B.val
  deg : h = (links K.val B.val).card + v
  area : B.val.card ≤ N
  range : 2*N < 2^a.d
  size : Fintype.card (Component K.val B.val) ≤ a.K
  degree : v ≤ a.K

namespace Ribbon

variable (H : Ribbon a K B v N)

abbrev geometry := square H.area H.range H.size

def enter (x : Space (Source .horizontal K B)) : State (bank a) :=
  Far.code H.geometry H.degree (enough a) ((sourceCode H.thin H.deg).toEuclideanLin x)

def leave (y : Space (Target .horizontal K B)) : State (bank a) :=
  Far.code H.geometry H.degree (enough a) ((targetCode H.thin H.deg).toEuclideanLin y)

theorem enter_norm (x : Space (Source .horizontal K B)) : ‖H.enter x‖ = ‖x‖ := by
  exact (Far.code_norm H.geometry H.degree (enough a) ((sourceCode H.thin H.deg).toEuclideanLin x)).trans
    (norm_of_columns (source_columns H.thin H.deg) x)

theorem leave_norm (y : Space (Target .horizontal K B)) : ‖H.leave y‖ = ‖y‖ := by
  exact (Far.code_norm H.geometry H.degree (enough a) ((targetCode H.thin H.deg).toEuclideanLin y)).trans
    (norm_of_columns (target_columns H.thin H.deg) y)

set_option maxHeartbeats 500000 in
theorem forward (x : Space (Source .horizontal K B)) :
    Event a (H.enter x) (H.leave ((matrix .horizontal K B).toEuclideanLin x)) := by
  rw [enter,leave,← apply_mul,← reduction H.thin H.deg H.area H.range H.size,apply_mul]
  exact Far.Event.square H.geometry H.degree _

theorem backward (y : Space (Target .horizontal K B)) :
    Event a (H.enter ((matrix .horizontal K B)ᴴ.toEuclideanLin y)) (H.leave y) := by
  have e := H.forward ((matrix .horizontal K B)ᴴ.toEuclideanLin y)
  rw [← apply_mul,rows] at e
  simpa using e

theorem direct (L : Synthesis.Routine) (x : Space (Source .horizontal K B)) :
    dist (eval (Deck.physical L (enough a)) (H.enter x)) (H.leave ((matrix .horizontal K B).toEuclideanLin x)) ≤
      tol a.r * ‖x‖ := by
  rw [← H.enter_norm x]
  exact direct_event L (H.forward x)

theorem inverse (L : Synthesis.Routine) (y : Space (Target .horizontal K B)) :
    dist (eval (reverse (Deck.physical L (enough a))) (H.leave y))
      (H.enter ((matrix .horizontal K B)ᴴ.toEuclideanLin y)) ≤ tol a.r * ‖y‖ := by
  rw [← H.leave_norm y]
  exact inverse_event L (H.backward y)

end Ribbon

end Fourier.Staircase.Exchange.Hardware
