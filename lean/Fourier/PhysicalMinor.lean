import Fourier.InputSum

/-!
# The exterior minor on physical signed strips

The signed tile gives the scalar multiplying every ordered output
tableau. On input, the caller may use any matrix whose entries on
extending tableaux agree with the Young overlap product. Both sums
then run over actual tableaux and star placements.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.InputStrip
open Contents Strip Young Young.StripSeed Equiv Triangular
open OutputStrip (base)
open Boundary Boundary.Nodes.Window SignedWindow.Data

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (DiagramWindow.orient s R) (DiagramWindow.orient s S))
  (P : (nodes c).table.normalized.In h) (len : R.card = (lower c P).card + k)
  (T : Tableau (base (lower c P))) (Q : (nodes c).table.normalized.Out h)
  (U : Tableau (base S)) (τ : Perm (Fin h))
  (l : Legal ((nodes c).table.normalized.rows Q ∘ τ))
  (A : Prefixes h)

abbrev targetVector : Tableau (OutputStrip.target c Q) → ℝ :=
  vector (κ := base S) (ν := OutputStrip.target c Q) (OutputStrip.valid c Q) rfl U

theorem signed_minor :
    (∑ π : Perm (Fin h), if OldLegal ((nodes c).table.normalized.cols P) π then
      matrixProduct s A Q τ P π (diagram_padded c) *
        (weight s ((nodes c).table.normalized.cols P) π : ℂ) else 0) =
    (targetVector c Q U (OutputStrip.extension c Q U τ l) : ℂ) *
      (signedTile c h).compressed Q P := by
  rw [targetVector,OutputStrip.coefficient]
  cases s with
  | horizontal => exact young_minor A Q τ P (diagram_padded c) l
  | vertical =>
    refine (young_vertical_minor (R := R) (S := S) A c Q τ P l).trans ?_
    rw [mul_assoc]
    change _ = _ * (Nodes.vertical (R := R) (S := S) c).verticalBlock h Q P
    rw [Physical.verticalBlock_apply]
    rfl

theorem physical_minor (G : Placement k h → Tableau (base R) → ℂ)
    (agree : ∀ (p : Placement k h) (σ : Perm (Fin k)) (r : Legal ((valid c P).labels len ∘ σ)),
      matrixProduct s A Q τ P (p.perm σ) (diagram_padded c) = G p (extension c P len T σ r)) :
    (∑ p : Placement k h, ∑ W : Tableau (base R),
      G p W * ((p.weight (dualSign s) * sourceVector c P len T W : ℝ) : ℂ)) =
    (targetVector c Q U (OutputStrip.extension c Q U τ l) : ℂ) *
      (signedTile c h).compressed Q P := by
  rw [← reindex c P len T (fun π => matrixProduct s A Q τ P π (diagram_padded c)) G agree]
  exact signed_minor c P Q U τ l A

/-- A right factor may depend on the initial tableaux and permutation.
No division by that factor is required, even when it vanishes. -/
theorem scaled_minor (z : ℂ) (G : Placement k h → Tableau (base R) → ℂ)
    (agree : ∀ (p : Placement k h) (σ : Perm (Fin k)) (r : Legal ((valid c P).labels len ∘ σ)),
      matrixProduct s A Q τ P (p.perm σ) (diagram_padded c) * z = G p (extension c P len T σ r)) :
    (∑ p : Placement k h, ∑ W : Tableau (base R),
      G p W * ((p.weight (dualSign s) * sourceVector c P len T W : ℝ) : ℂ)) =
    (targetVector c Q U (OutputStrip.extension c Q U τ l) : ℂ) *
      (signedTile c h).compressed Q P * z := by
  rw [← reindex c P len T (fun π => matrixProduct s A Q τ P π (diagram_padded c) * z) G agree]
  rw [← signed_minor c P Q U τ l A, Finset.sum_mul]
  refine Finset.sum_congr rfl fun π _ => ?_
  split
  · exact mul_right_comm _ _ _
  · rw [zero_mul]

/-- The relation holds on the entire extending output basis, with
no choice of order in the statement of the result. -/
theorem scaled_minor_all (z : ℂ)
    (G : Tableau (OutputStrip.target c Q) → Placement k h → Tableau (base R) → ℂ)
    (agree : ∀ (τ : Perm (Fin h)) (l : Legal ((nodes c).table.normalized.rows Q ∘ τ))
      (p : Placement k h) (σ : Perm (Fin k)) (r : Legal ((valid c P).labels len ∘ σ)),
      matrixProduct s A Q τ P (p.perm σ) (diagram_padded c) * z =
        G (OutputStrip.extension c Q U τ l) p (extension c P len T σ r))
    (Y : Tableau (OutputStrip.target c Q)) (pre : Extends U Y) :
    (∑ p : Placement k h, ∑ W : Tableau (base R),
      G Y p W * ((p.weight (dualSign s) * sourceVector c P len T W : ℝ) : ℂ)) =
    (targetVector c Q U Y : ℂ) * (signedTile c h).compressed Q P * z := by
  obtain ⟨⟨ρ,lρ⟩,e⟩ := (OutputStrip.orders c Q U).surjective ⟨Y,pre⟩
  have he : OutputStrip.extension c Q U ρ lρ = Y := congrArg Subtype.val e
  subst Y
  exact scaled_minor c P len T Q U ρ lρ A z _ (agree ρ lρ)

end Fourier.DiagramWindow.InputStrip
