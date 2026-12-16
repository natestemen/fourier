import Fourier.PieriWindow
import Fourier.VerticalCoordinates

/-!
# The vertical minor from the physical diagrams

At every active step read the two content counts directly from the
current diagrams. At a detour emit the old box unchanged. Summing this
rule with nonnegative input amplitudes gives the determinant with just
one endpoint sign, independent of the two presented orders.
-/

noncomputable section
namespace Fourier.Boundary.Nodes.Window
open DiagramWindow SignedWindow SignedWindow.Data Equiv Exterior Triangular VerticalPhase
open scoped Classical Matrix

variable {R S : YoungDiagram} {h : ℕ} (c : Compatible R.transpose S.transpose)
  (Q : (nodes c).table.normalized.Out h) (τ : Perm (Fin h))
  (P : (nodes c).table.normalized.In h) (σ : Perm (Fin h))

def verticalPieri (ok : (selected Q τ P σ).Chronology) (j : Fin h) : ℂ :=
  let w := selected Q τ P σ
  let A := w.oldShape ok (j.val+1)
  let B := w.emittedShape ok j.val
  if A ≤ B then
    let D := counts A.transpose B.transpose
    (((vertical c).cutPhase D (reorder Q.val τ j) (reorder P.val σ j) : ℤ) : ℂ) *
      freeEntry Q τ P σ ok j
  else 1

theorem verticalPieri_eq (ok : (selected Q τ P σ).Chronology) (j : Fin h) :
    verticalPieri c Q τ P σ ok j =
      ((sign (step (vertical c).B ((vertical c).qWord Q ∘ τ)
        ((vertical c).pWord P ∘ σ) j) : ℤ) : ℂ) * pieri Q τ P σ ok j := by
  have phase := (vertical c).cutPhase_eq (reorder Q.val τ) (reorder P.val σ) j
  change _ = sign (step (vertical c).B ((vertical c).qWord Q ∘ τ)
    ((vertical c).pWord P ∘ σ) j) at phase
  rw [← phase]
  simp only [verticalPieri, pieri]
  split
  · rw [selected_cutCounts c Q τ P σ ok j]
  · rename_i bad
    rw [selected_detour_phase c Q τ P σ ok j bad]
    simp

def verticalProduct : ℂ :=
  if g : ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t then
    ∏ j, verticalPieri c Q τ P σ ((selected Q τ P σ).chronology_iff.mpr g) j
  else 0

theorem vertical_factor :
    verticalProduct c Q τ P σ =
      (((vertical c).pathSign Q τ P σ : ℤ) : ℂ) * pieriProduct Q τ P σ := by
  unfold verticalProduct pieriProduct
  split
  · simp only [verticalPieri_eq, Finset.prod_mul_distrib, Physical.pathSign,
      Units.coe_prod, Int.cast_prod]
  · rw [mul_zero]

theorem vertical_entry (l : Legal ((nodes c).table.normalized.rows Q ∘ τ))
    (m : OldLegal ((nodes c).table.normalized.cols P) σ) :
    Physical.verticalSweep (vertical c) h (reorder Q.val τ) (reorder P.val σ) =
      verticalProduct c Q τ P σ := by
  rw [vertical_factor, vertical_product Q τ P (vertical c) σ (diagram_padded c) l m]

/-- The unsigned input includes the uniform star placement. The only
remaining sign is computed from the original endpoints and subsets. -/
theorem vertical_minor (l : Legal ((nodes c).table.normalized.rows Q ∘ τ)) :
    (∑ σ : Perm (Fin h), if OldLegal ((nodes c).table.normalized.cols P) σ then
      verticalProduct c Q τ P σ *
        ((oldRoot ((nodes c).table.normalized.cols P) σ / Real.sqrt (h.factorial : ℝ) : ℝ) : ℂ)
      else 0) =
      ((root ((nodes c).table.normalized.rows Q ∘ τ) / Real.sqrt (h.factorial : ℝ) : ℝ) : ℂ) *
      ((sign (exponent (counts R S) ((vertical c).qWord Q) ((vertical c).pWord P)) : ℤ) : ℂ) *
      ((nodes c).table.normalized.particle.submatrix (word Q.val) (word P.val)).det := by
  let v := vertical c
  have ph : v.rowSign Q * v.colSign P =
      sign (exponent (counts R S) (v.qWord Q) (v.pWord P)) := v.endpoint Q P
  rw [← ph]
  let z : ℂ := (((τ.sign * v.rowSign Q * v.colSign P : ℤˣ) : ℤ) : ℂ)
  have hh := congrArg (fun a : ℂ => z * a) (pieri_minor Q τ P (diagram_padded c) l)
  dsimp only at hh
  rw [Finset.mul_sum] at hh
  refine Eq.trans ?_ (hh.trans ?_)
  · refine Finset.sum_congr rfl fun σ _ => ?_
    split
    · rw [vertical_factor, Physical.pathSign_eq]
      simp only [z, v, source, Units.val_mul, Int.cast_mul, Complex.ofReal_mul,
        Complex.ofReal_intCast]
      ring
    · rw [mul_zero]
  · have sq : ((τ.sign : ℤ) : ℂ) * ((τ.sign : ℤ) : ℂ) = 1 := by
      rw [← Int.cast_mul, ← Units.val_mul, Int.units_mul_self]
      simp
    simp only [z, V, Units.val_mul, Int.cast_mul, Complex.ofReal_mul, Complex.ofReal_intCast]
    conv_rhs => rw [← one_mul (((root _ / _) : ℝ) : ℂ), ← sq]
    ring

end Fourier.Boundary.Nodes.Window
