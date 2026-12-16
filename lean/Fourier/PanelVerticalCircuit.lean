import Fourier.PanelVerticalOutput

/-!
# Exact vertical same-sign panel using the horizontal rectangle

Apply the input chain sign before the table permutation, the block
sign at the exchange, and the output chain sign on the returned
record. The target coefficients use the vertical Young action
itself. The equivalence below also excludes leakage to another
virtual chain.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Colors
variable {n k : ℕ} {ι R S : Type} (F : Colors n k ι) [Fintype ι]
  {L : Fin (n+k) → R} {D : Fin (n+k) → S} {P : Plan (n+k)}

theorem central_scale (G : Bands L P) (u : Reorder L D P.perm) (a : ℂ)
    (v : F.Record L → Label n → ℂ) :
    F.central G u (a • v) = a • F.central G u v := by
  funext U
  rw [central,Pi.smul_apply,left_scale,Pi.smul_apply,central,smul_comm]

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (t : h.Opposite r q) (T : Fill h.right) (w : Root)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (unit : rootDot h.left w w = 1)

theorem encoded_scale (a : ℂ) (v : h.OpenInput r q → ℂ) :
    x.encoded E t T w (a • v) = a • x.encoded E t T w v := by
  rw [x.encoded_sum,x.encoded_sum,map_smul,Finset.smul_sum]
  simp only [Pi.smul_apply,smul_eq_mul,mul_smul]

def returnGauge (f : h.OpenOutput r q → ℂ) (u : h.OpenOutput r q) :=
  ((h.lastSeam r q).symm u).chainSign * f u

theorem return_twice (f : h.OpenOutput r q → ℂ) : returnGauge (returnGauge f) = f := by
  funext u
  rw [returnGauge,returnGauge,← mul_assoc,← sq,chainSign_sq,one_mul]

def verticalOutput (Z : Plan r) : h.OpenOutput r q → ℂ := fun u =>
  let y := (h.lastSeam r q).symm u
  if same : ∀ j ≤ q, y.shape j = x.shape j then x.verticalCoefficient T Z ⟨y,same⟩ else 0

include right pos pos' in
theorem vertical_output :
    returnGauge ((x.exchangeSign Z * x.chainSign) • x.output E T) = x.verticalOutput T Z := by
  funext u
  obtain ⟨y,rfl⟩ := (h.lastSeam r q).surjective u
  rw [returnGauge,Pi.smul_apply,smul_eq_mul,x.output_at,verticalOutput]
  simp only [Equiv.symm_apply_apply]
  split
  · rename_i same
    rw [x.vertical_matrix E T right pos pos' ⟨y,same⟩]
    ring
  · rw [mul_zero,mul_zero]

include left right pos pos' neg neg' unit in
theorem vertical_circuit (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      x.exchangeSign Z • F.central (X.alignment Z).bands (X.order Z)
        (x.chainSign • F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      returnGauge (rectangle t v) = x.verticalOutput T Z := by
  dsimp only
  have hx := (x.circuit E t T w left right pos pos' neg neg' unit s
    ((rectangle t).symm (x.output E T))).mpr (LinearEquiv.apply_symm_apply _ _)
  rw [Colors.central_scale,← hx,smul_smul]
  erw [← x.encoded_scale E t T w (x.exchangeSign Z * x.chainSign) ((rectangle t).symm (x.output E T)),
    (x.encoded_injective E t T w pos' neg' unit).eq_iff,← map_smul,
    LinearEquiv.eq_symm_apply,← x.vertical_output E T right pos pos']
  exact ⟨fun eq => congrArg returnGauge eq,fun eq => by
    simpa only [return_twice] using congrArg returnGauge eq⟩

end Fourier.RectangleSchedule.Geometry.Seam
