import Fourier.StaircaseSweepHybrid
import Fourier.StaircaseCauchyWindow

/-!
# The concrete walk for a signed compressed cell

The record of coordinates and exchanges is retained through the walk.
Different spectators may use the same geometry and record. Their cut
tags remain distinct, so no injectivity assumption on records is needed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep
open CliffordT Cauchy Exterior DiagramWindow FiniteExterior

namespace Marks
variable {R S : YoungDiagram} (c : Compatible R S) {a : FiniteExterior.Plan} {h : ℕ}
    (v : Option (window c).Physical) (le : Fintype.card (window c).Forced ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

def physicalIn (x : Space ((window c).In h)) : State (Deck.qubits a) :=
  Control.embed (Deck.record c w) (Deck.working a) (load c v le w (Deck.capacity a) hk x)

def physicalOut (x : Space ((window c).Out h)) : State (Deck.qubits a) :=
  Control.embed (Deck.record c w) (Deck.working a) (unload c v le w (Deck.capacity a) hk x)

set_option maxHeartbeats 1100000 in
theorem concrete (K : Synthesis.Routine) (x : Space ((window c).In h)) :
    dist (eval (Deck.word a K) (physicalIn c v le w hk x))
      (physicalOut c v le w hk ((core c h v).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have e := Deck.placed c w K le hk (q := Deck.working a) le_rfl
    ((signs (before c h v)).toEuclideanLin x)
  rw [norm_of_columns (columns _),← apply_mul,pass,apply_mul] at e
  exact e

theorem physicalIn_norm (x : Space ((window c).In h)) :
    ‖physicalIn c v le w hk x‖ = ‖x‖ := by
  exact ((Control.embed (Deck.record c w) (Deck.working a)).norm_map _).trans
    (load_norm c v le w (Deck.capacity a) hk x)

end Marks

namespace Site
variable {b N : ℕ} (S : Site b) (z : S.Live) (small : b ≤ 2*N)
    (p t : ℕ)

def sourceState (x : S.Input → ℂ) : State (Deck.qubits (allocation N p t b)) :=
  Marks.physicalIn (S.corners z) (decoration (S.corners z)) (S.cap_forced z)
    (S.board z small p t) (S.cap_degree z N p t) (S.start x z.val)

def targetState (y : S.Output → ℂ) : State (Deck.qubits (allocation N p t b)) :=
  Marks.physicalOut (S.corners z) (decoration (S.corners z)) (S.cap_forced z)
    (S.board z small p t) (S.cap_degree z N p t) (S.finish y z.val)

theorem source_norm (x : S.Input → ℂ) :
    ‖S.sourceState z small p t x‖ = ‖S.start x z.val‖ :=
  Marks.physicalIn_norm _ _ _ _ _ _

theorem deck_step (K : Synthesis.Routine) (x : S.Input → ℂ) :
    dist (eval (Deck.word (allocation N p t b) K) (S.sourceState z small p t x))
      (S.targetState z small p t (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * ‖S.sourceState z small p t x‖ := by
  rw [S.source_norm,sourceState,targetState,S.signed_step]
  exact Marks.concrete _ _ _ _ _ K _

end Site
end Fourier.Staircase.Sweep
