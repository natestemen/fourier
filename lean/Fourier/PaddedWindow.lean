import Fourier.ForcedError
import Fourier.PaddedSector

/-!
# The padded physical word on a signed window

A single estimate for the particle operation suffices at every occupied
degree. The endpoint codes include the signs of the two shuffles around
the forced modes. The comparison includes all preparation scratch.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow
open Exterior CliffordT CliffordT.Antisym CliffordT.Boolean.Arithmetic.Transfer
    FiniteExterior Hybrid

variable {R S : YoungDiagram} (c : Compatible R S) {h q : ℕ} {a : Plan}
  (le : Fintype.card (window c).Forced ≤ h)
  (w : (window c).Placement a)
  (fit : wires a.height (Antisym.bits a) ≤ q)

include w in
theorem input_cap : Fintype.card (WithTop (window c).Y) ≤ a.K := by
  change Fintype.card (Option (window c).Y) ≤ a.K
  rw [Fintype.card_option,← (window c).free_card (windowNodes c) (windowWeights c)]
  exact w.size

include w in
theorem degree_cap (P : (window c).In h) : residual c h ≤ a.K :=
  ((window c).residual_cap (windowNodes c) (windowWeights c) P).trans w.size

def entry (hk : residual c h ≤ a.K) (x : Space ((window c).In h)) : State q :=
  Antisym.sector a fit (input_cap c w) hk ((sourceRank c le).toEuclideanLin x)

def exit (hk : residual c h ≤ a.K) (y : Space ((window c).Out h)) : State q :=
  Antisym.sector a fit w.size hk ((targetRank c le).toEuclideanLin y)

set_option maxHeartbeats 800000 in
theorem placed_error {G : Circuit q}
    (m : Acts a fit (input_cap c w) w.size G
      (placedParticle c w))
    (hk : residual c h ≤ a.K) (x : Space ((window c).In h)) :
    dist (eval (sandwich fit G) (entry c le w fit hk x))
      (exit c le w fit hk (((window c).block h).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have t := sector_error (U := placedParticle c w) a fit (input_cap c w) w.size
    (w.strict (windowNodes c) (windowWeights c)).orthogonal.1 m hk
    ((sourceRank c le).toEuclideanLin x)
  rw [norm_of_columns (source_columns c le),← apply_mul,placed_reduction c le w,apply_mul] at t
  exact t

end Fourier.DiagramWindow
