import Fourier.PieriDetour
import Fourier.StripOverlap

/-!
# Normalized signed Pieri coefficients

Compute both active columns with the binomial and tableau-dimension
normalization of the whole signed transform. The two signed numerators
are explicit products over the shared contents, with the inversion
counts appropriate to the chosen orientation. The missing-cell branch
is handled separately by `PieriDetour.normalized_detour`.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.PieriMove
open Contents Equiv Strip Triangular PieriDetour

variable {n h : ℕ} {κ L ν : YoungDiagram} {a b : Cell}

/-- A star extends the signed interval by one position. The length
factor from the binomial ratio cancels the last-box normalization.
This also gives the ordinary star amplitude when the middle is empty. -/
theorem normalized_star (μ : Shape (n+1)) (incl : κ ≤ ν)
    (edge : Adds ν μ.val b) (len : ν.card = κ.card + h)
    (B : Interval (n+1) (h+1)) (M : Interval (n+1) h)
    (slots : ∀ j : Fin h, B.slot j.castSucc = M.slot j)
    (s : Orientation) (u : Word.W (n+1)) (D : Fin h → ℝ) (q : ℝ)
    (Y : Fin (h+1) → ℝ) (ρ : Perm (Fin (h+1)))
    (uq : u (B.slot (Fin.last h)) = content b) (cq : s.physical q = content b)
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
    (sd : StrictMono D) (sy : StrictMono Y) (sep : Separated D) (dy : Separated Y)
    (seed : Perm (Fin h)) (sorted : StrictAnti (D ∘ seed))
    (T : Tableau μ) (start : eigen μ T = M.word s u D seed) :
    normalization κ μ.val / normalization κ ν *
      (restrict μ (M.amplitude s u D) ⬝ᵥ restrict μ (B.amplitude s u Y)) =
      alpha ν μ.val * s.lastNumerator D q := by
  rw [star_ratio incl edge, show ν.card + 1 - κ.card = h + 1 by omega,
    Nat.cast_add, Nat.cast_one, Interval.star_overlap B M s u D q Y ρ slots
      (uq.trans cq.symm) yρ sd sy sep dy seed sorted T start, ← s.last_scaled]
  ring

/-- An old letter gives the product of the two signed updates divided
by the physical content gap. No character or overlap formula is assumed. -/
theorem normalized_active (μ : Shape (n+1)) (m : Fin n) (hk : m.val + (h+1) = n)
    (old : Adds κ L a) (incl : L ≤ ν) (edge : Adds ν μ.val b)
    (s : Orientation) (u : Word.W (n+1))
    (D : Fin h → ℝ) (p q : ℝ) (X Y : Fin (h+1) → ℝ)
    (π ρ : Perm (Fin (h+1)))
    (up : u m.castSucc = content a) (uq : u (Fin.last n) = content b)
    (cp : s.physical p = content a) (cq : s.physical q = content b)
    (ne : content b ≠ content a)
    (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ))
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
    (sx : StrictMono X) (sy : StrictMono Y)
    (dx : Separated X) (dy : Separated Y) (sep : Separated D)
    (seed : Perm (Fin h)) (sorted : StrictAnti (D ∘ seed))
    (T : Tableau μ) (start : eigen μ T = (middle m h hk).word s u D seed) :
    normalization L μ.val / normalization κ ν *
      K μ m (restrict μ ((left m (h+1) hk).amplitude s u X))
        (restrict μ ((right m (h+1) hk).amplitude s u Y)) =
      (alpha ν μ.val * s.lastNumerator D q) *
      (s.phase ^ h * (alpha κ L)⁻¹ * s.firstNumerator D p) / (content b - content a) := by
  have diff : q ≠ p := fun e => ne (cq.symm.trans ((congrArg s.physical e).trans cp))
  rw [old_ratio (old.le.trans incl) old edge,
    active_entry μ m hk s u D p q X Y π ρ (up.trans cp.symm) (uq.trans cq.symm)
      xπ yρ sx sy dx dy sep seed sorted T start diff, cp, cq]
  ring

end Fourier.Young.PieriMove
