import Fourier.CutEvent
import Fourier.PieriElement

/-!
# Signed minors as sums of Young matrix elements

Read each interval from its two endpoints and use actual irreducible
matrices for the cycle transversals. All intermediate binomial and
dimension factors cancel. The exterior determinant uses the original
one-particle table. A prefix tableau can be chosen independently at
every cut, in either orientation.
-/

noncomputable section
namespace Fourier.Boundary.Nodes.Window
open Contents Young Young.PieriDetour Strip
open SignedWindow SignedWindow.Data Equiv Exterior Triangular DiagramWindow VerticalPhase
open scoped Classical Matrix

variable {n h : ℕ} {b : Nodes n}

abbrev Prefixes (h : ℕ) := Fin h → (A : YoungDiagram) → Tableau (⟨A,rfl⟩ : Shape A.card)

def prefixes (h : ℕ) : Prefixes h := fun _ A => Classical.choice (tableau_nonempty ⟨A,rfl⟩)

def orient : (s : Orientation) → PieriEvent .horizontal → PieriEvent s
  | .horizontal, x => x
  | .vertical, x => x.transpose

private theorem telescope (f : ℕ → ℝ) (nz : ∀ i, f i ≠ 0) (k : ℕ) :
    (∏ i : Fin k, f (i.val+1) / f i.val) = f k / f 0 := by
  induction k with
  | zero => simp [div_self (nz 0)]
  | succ k ih =>
    rw [Fin.prod_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, ih]
    field_simp [nz k]

private theorem norm_transpose (A B : YoungDiagram) :
    normalization A.transpose B.transpose = normalization A B := by
  simp [PieriDetour.normalization]

variable (s : Orientation) (T : Prefixes h) (Q : b.table.normalized.Out h)
  (τ : Perm (Fin h)) (P : b.table.normalized.In h) (σ : Perm (Fin h)) (pad : Padded b)

def factor (w : b.Window h) (ok : w.Chronology) (i : ℕ) : ℝ :=
  normalization (w.oldShape ok i) (w.emittedShape ok i)

def matrixProduct : ℂ :=
  if g : ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t then
    let w := selected Q τ P σ
    let ok := w.chronology_iff.mpr g
    ((factor w ok h / factor w ok 0 *
      ∏ j, let x := orient s (event Q τ P σ ok pad j)
           x.overlap (T j x.κ) : ℝ) : ℂ)
  else 0

private theorem single_factor (ok : (selected Q τ P σ).Chronology) (j : Fin h) :
    let w := selected Q τ P σ
    let x := orient s (event Q τ P σ ok pad j)
    factor w ok (j.val+1) / factor w ok j.val * x.overlap (T j x.κ) = x.coeff := by
  dsimp only
  rw [← PieriEvent.element_eq _ (T j _), PieriEvent.element]
  cases s with
  | horizontal => rfl
  | vertical =>
    simp only [orient, PieriEvent.transpose, norm_transpose]
    rfl

theorem matrixProduct_eq (ok : ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t) :
    matrixProduct s T Q τ P σ pad =
      ∏ j, ((orient s (event Q τ P σ ((selected Q τ P σ).chronology_iff.mpr ok) pad j)).coeff : ℂ) := by
  let w := selected Q τ P σ
  let hw := w.chronology_iff.mpr ok
  have nz (i : ℕ) : factor w hw i ≠ 0 := (normalization_pos (w.geometric_horizontal hw i).1).ne'
  rw [matrixProduct, dif_pos ok]
  dsimp only
  rw [← telescope (factor w hw) nz h, ← Finset.prod_mul_distrib, Complex.ofReal_prod]
  exact Finset.prod_congr rfl fun j _ => congrArg Complex.ofReal (single_factor s T Q τ P σ pad hw j)

theorem horizontal_matrixProduct :
    matrixProduct .horizontal T Q τ P σ pad = pieriProduct Q τ P σ := by
  unfold pieriProduct
  split
  · rename_i g
    rw [matrixProduct_eq .horizontal T Q τ P σ pad g]
    exact Finset.prod_congr rfl fun j _ => event_coeff Q τ P σ _ pad j
  · rename_i g
    rw [matrixProduct, dif_neg g]

/-- One determinant for the normalized product of actual tableau
matrix elements, summed over signed old orders. -/
theorem young_minor (l : Legal (b.table.normalized.rows Q ∘ τ)) :
    (∑ σ : Perm (Fin h), if OldLegal (b.table.normalized.cols P) σ then
      matrixProduct .horizontal T Q τ P σ pad * (source (b.table.normalized.cols P) σ : ℂ)
      else 0) =
      (V (b.table.normalized.rows Q) τ : ℂ) *
        (b.table.normalized.particle.submatrix (word Q.val) (word P.val)).det := by
  simp only [horizontal_matrixProduct]
  exact pieri_minor Q τ P pad l

section Vertical
variable {R S : YoungDiagram} (c : Compatible R.transpose S.transpose)
  (Z : (nodes c).table.normalized.Out h) (ρ : Perm (Fin h))
  (Y : (nodes c).table.normalized.In h) (π : Perm (Fin h))

theorem vertical_matrixProduct :
    matrixProduct .vertical T Z ρ Y π (diagram_padded c) = verticalProduct c Z ρ Y π := by
  unfold verticalProduct
  split
  · rename_i g
    rw [matrixProduct_eq .vertical T Z ρ Y π (diagram_padded c) g]
    exact Finset.prod_congr rfl fun j _ => event_vertical c Z ρ Y π _ j
  · rename_i g
    rw [matrixProduct, dif_neg g]

theorem young_vertical_minor (l : Legal ((nodes c).table.normalized.rows Z ∘ ρ)) :
    (∑ π : Perm (Fin h), if OldLegal ((nodes c).table.normalized.cols Y) π then
      matrixProduct .vertical T Z ρ Y π (diagram_padded c) *
        ((oldRoot ((nodes c).table.normalized.cols Y) π / Real.sqrt (h.factorial : ℝ) : ℝ) : ℂ)
      else 0) =
      ((root ((nodes c).table.normalized.rows Z ∘ ρ) / Real.sqrt (h.factorial : ℝ) : ℝ) : ℂ) *
      ((sign (exponent (counts R S) ((vertical c).qWord Z) ((vertical c).pWord Y)) : ℤ) : ℂ) *
      ((nodes c).table.normalized.particle.submatrix (word Z.val) (word Y.val)).det := by
  simp only [vertical_matrixProduct]
  exact vertical_minor c Z ρ Y l

end Vertical
end Fourier.Boundary.Nodes.Window
