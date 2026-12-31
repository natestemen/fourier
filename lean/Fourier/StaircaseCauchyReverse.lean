import Fourier.StaircaseCauchySquare

/-!
# Reverse sweeps on the same retained record

Reversing each literal word realizes the adjoint with the same
clean-source accuracy. This includes the signed shuffles and all
leakage into the artificial pole of a square event.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis
open Particle.Tagged (guarded)

private theorem turn {q : ℕ} {G : Circuit q} {x y : State q} {b : ℝ}
    (h : dist (eval G x) y ≤ b) : dist (eval (reverse G) y) x ≤ b := by
  rw [eval_reverse,← (eval G).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact h

section
variable {I J : Type} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
  {U : Matrix J I ℂ}

private theorem undo (unit : U * Uᴴ = 1) (y : Exterior.Space J) :
    U.toEuclideanLin (Uᴴ.toEuclideanLin y) = y := by
  rw [← apply_mul,unit]
  simp [Matrix.toEuclideanLin]

private theorem keep (unit : U * Uᴴ = 1) (y : Exterior.Space J) :
    ‖Uᴴ.toEuclideanLin y‖ = ‖y‖ :=
  norm_of_columns (by rw [Matrix.conjTranspose_conjTranspose,unit]) y
end

namespace Deck
variable {a : Plan} {q : ℕ} (K : Routine) (enough : width a + scratch (guarded a) ≤ q)
    {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    [LinearOrder (Option Y)] (S : Strict a X Y)

theorem exterior_reverse {l : ℕ} (small : l ≤ a.K)
    (y : Exterior.Space (Exterior.Basis X l)) :
    dist (eval (reverse (physical K enough))
      (Control.embed (initial S) q (Antisym.sector a (fit enough) S.cap small y)))
      (Control.embed (initial S) q (Antisym.sector a (fit enough) (Star.cap S) small
        ((Exterior.compound l S.geom.matrix)ᴴ.toEuclideanLin y))) ≤ tol a.r * ‖y‖ := by
  have h := exterior K enough S small ((Exterior.compound l S.geom.matrix)ᴴ.toEuclideanLin y)
  have u := compound_rows l S.orthogonal.2
  rw [undo u,keep u] at h
  exact turn h

open DiagramWindow
variable {R T : YoungDiagram} (c : Compatible R T)
    (w : (window c).Placement a) {d : ℕ}
    (le : Fintype.card (window c).Forced ≤ d) (hk : residual c d ≤ a.K)

attribute [local instance] topOrder

theorem placed_reverse (y : Exterior.Space ((window c).Out d)) :
    dist (eval (reverse (physical K enough))
        (Control.embed (initial (geometry c w)) q
          (DiagramWindow.exit c le w (fit enough) hk y)))
      (Control.embed (initial (geometry c w)) q
        (entry c le w (fit enough) hk (((window c).block d)ᴴ.toEuclideanLin y))) ≤
      tol a.r * ‖y‖ := by
  have h := placed c w K le hk enough (((window c).block d)ᴴ.toEuclideanLin y)
  have u : (window c).block d * ((window c).block d)ᴴ = 1 := (DiagramWindow.unitary c d).2
  rw [undo u,keep u] at h
  exact turn h

end Deck

namespace Far
variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Fmm.Square a I)
  {l : ℕ} (small : l ≤ a.K) {q : ℕ}
  (enough : Deck.width (plan a) + scratch (guarded (plan a)) ≤ q)

theorem square_reverse (K : Routine) (y : Exterior.Space (Exterior.Basis I l)) :
    dist (eval (reverse (Deck.physical K enough))
      (Control.embed (Deck.initial (lifted S)) q
        (Antisym.sector (plan a) (Deck.fit enough) (lifted S).cap (degree small) (raise y))))
      (Control.embed (Deck.initial (lifted S)) q
        (Antisym.sector (plan a) (Deck.fit enough) (Star.cap (lifted S)) (degree small)
          (raise ((compound l S.geom.matrix)ᴴ.toEuclideanLin y)))) ≤ tol a.r * ‖y‖ := by
  have h := square S small enough K ((compound l S.geom.matrix)ᴴ.toEuclideanLin y)
  have u := compound_rows l S.orthogonal.2
  rw [undo u,keep u] at h
  exact turn h

end Far
end Fourier.Staircase.Cauchy
