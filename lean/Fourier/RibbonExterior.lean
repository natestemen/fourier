import Fourier.RibbonEndpoints

/-!
# The common exterior candidate in the two midpoint bases

Both sign changes are diagonal. Relabeling the strictly interlaced
square compound and applying those phases preserves row orthogonality.
Its signed amplitude has the same phase as the actual exchange.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.DiagramWindow.Ribbon
open Contents Exterior Cauchy

section

variable {I J L : Type} [Fintype J] [Fintype L] [DecidableEq I] [DecidableEq L]
  (H : Matrix L L ℂ) (u : I ≃ L) (w : J ≃ L) (s : I → ℝ) (t : J → ℝ)

private def rephase : Matrix I J ℂ :=
  Matrix.of fun i j => ((s i * t j : ℝ) : ℂ) * H (u i) (w j)

private theorem rephase_rows (unit : H * Hᴴ = 1)
    (hs : ∀ i, s i ^ 2 = 1) (ht : ∀ j, t j ^ 2 = 1) :
    rephase H u w s t * (rephase H u w s t)ᴴ = 1 := by
  ext i l
  rw [Matrix.mul_apply]
  trans ((s i * s l : ℝ) : ℂ) * (H * Hᴴ) (u i) (u l)
  · rw [Matrix.mul_apply,← Equiv.sum_comp w,Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [rephase,Matrix.of_apply,Matrix.conjTranspose_apply,← starRingEnd_apply,
      map_mul,Complex.conj_ofReal,Complex.ofReal_mul]
    have eq : (t j : ℂ) ^ 2 = 1 := by rw [← Complex.ofReal_pow,ht,Complex.ofReal_one]
    ring_nf
    rw [eq]
    ring
  · rw [unit,Matrix.one_apply,Matrix.one_apply]
    by_cases e : i = l
    · subst l
      simp [← sq,hs]
    · simp [e,u.injective.ne e]

end

variable {m k h v : ℕ} {K : Shape m} {B : Shape (m+k+h)}
  (thin : Thin K.val B.val) (deg : h = (links K.val B.val).card + v)
  (S : Target .horizontal K B) (R : Source .horizontal K B)

def exterior : Matrix (Target .horizontal K B) (Source .horizontal K B) ℂ :=
  rephase (compound v (Square.transform (x K.val B.val) (y K.val B.val)))
    (outLabels thin deg) (inLabels thin deg) (fun S => outputSign S v) inputSign

theorem exterior_rows : exterior thin deg * (exterior thin deg)ᴴ = 1 :=
  rephase_rows _ _ _ _ _ ((interlaced K.val B.val).exterior v).2
    (fun S => outputSign_sq S v) inputSign_sq

def upperMinor :=
  Square.upperMinor (x K.val B.val) (y K.val B.val) (outLabels thin deg S)

def lowerMinor :=
  Square.lowerMinor (x K.val B.val) (y K.val B.val) (inLabels thin deg R)

theorem upperMinor_pos : 0 < upperMinor thin deg S := (interlaced K.val B.val).upper_pos _
theorem lowerMinor_pos : 0 < lowerMinor thin deg R := (interlaced K.val B.val).lower_pos _

abbrev mixed :=
  variablePairs K.val R.val.val S.val.val B.val (separation K.val B.val)

theorem mixed_pos : 0 < mixed S R := by
  unfold mixed variablePairs
  exact pairs_pos _ _ _ _

theorem exterior_value :
    exterior thin deg S R =
      ((fullPhase h K.val R.val.val S.val.val B.val *
        (upperMinor thin deg S * lowerMinor thin deg R / mixed S R) : ℝ) : ℂ) := by
  rw [exterior,rephase,Matrix.of_apply,(interlaced K.val B.val).minor,← Complex.ofReal_mul,
    ← mul_assoc,phase_formula, mixed, mixed_gap thin deg S R]
  rfl

end Fourier.DiagramWindow.Ribbon
