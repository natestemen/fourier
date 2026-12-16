import Fourier.ForcedGrid

/-!
# Precision for the free-degree exterior implementation

The tensor error grows with the residual number of particles.
Comparing on the full output keeps leakage and all work registers
in the norm. No projection onto the signed sector is used.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow
open Exterior

variable {R S : YoungDiagram} (c : Compatible R S) {h b n : ℕ}
  (le : Fintype.card (window c).Forced ≤ h)
  (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n) (p r : ℕ)
  {γ δ : Type} [Fintype γ] [Fintype δ] [LinearOrder γ] [LinearOrder δ]

theorem small_columns :
    (smallParticle c hr hs hn p r)ᴴ * smallParticle c hr hs hn p r = 1 :=
  (gridStrict c hr hs hn p r).orthogonal.1

theorem reduced_error {E : Type} [MetricSpace E]
    {A : Matrix γ (WithTop (window c).Y) ℂ} {B : Matrix δ (window c).X ℂ} {G : Matrix δ γ ℂ}
    (hA : Aᴴ * A = 1) (hB : Bᴴ * B = 1) (hG : Gᴴ * G = 1)
    (prepareIn : Space (Basis (WithTop (window c).Y) (residual c h)) →
      Space (Fin (residual c h) → γ))
    (prepareOut : E ≃ᵢ Space (Fin (residual c h) → δ))
    (target : Space (Basis (window c).X (residual c h)) → E)
    {η εin εout : ℝ} (hη : 0 ≤ η)
    (he : ∀ y : Space (WithTop (window c).Y),
      ‖G.toEuclideanLin (A.toEuclideanLin y) -
        B.toEuclideanLin ((smallParticle c hr hs hn p r).toEuclideanLin y)‖ ≤ η * ‖y‖)
    (hi : ∀ x, dist (prepareIn x) ((tensor _ A * wedge _ _).toEuclideanLin x) ≤
      εin * ‖x‖)
    (ho : ∀ y, dist (prepareOut (target y)) ((tensor _ B * wedge _ _).toEuclideanLin y) ≤
      εout * ‖y‖)
    (x : Space ((window c).In h)) :
    dist (prepareOut.symm ((tensor _ G).toEuclideanLin
        (prepareIn ((sourceRank c le).toEuclideanLin x))))
      (target ((targetRank c le).toEuclideanLin (((window c).block h).toEuclideanLin x))) ≤
        (εin + (residual c h : ℝ) * η + εout) * ‖x‖ := by
  have t := implementation_error (residual c h) (small_columns c hr hs hn p r) hA hB hG
    prepareIn prepareOut target hη he hi ho ((sourceRank c le).toEuclideanLin x)
  rw [norm_of_columns (source_columns c le), ← apply_mul, grid_reduced, apply_mul] at t
  exact t

end Fourier.DiagramWindow
