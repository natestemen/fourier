import Fourier.RibbonExterior
import Fourier.RibbonScaling

/-!
# Exact mixed ribbon exchange

For fixed outer diagrams, exchange the two signed bands by relabeling
both midpoints, applying one common exterior power, and changing
diagonal signs. The equality is proved for the actual Young action,
including its normalization. The zero degree is allowed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Young Young.PieriDetour

private theorem scale_entry {z : ℂ} {p f a b g t d n r u w : ℝ}
    (hz : z = ((p * |z.re| : ℝ) : ℂ)) (sq : z^2 = (f : ℂ))
    (eq : f * (g * t * d)^2 = a*b) (ha : 0 < a) (hb : 0 < b)
    (hg : 0 < g) (ht : 0 < t) (hd : 0 < d) (hr : 0 < r) (hu : 0 < u) :
    ((n/r : ℝ) : ℂ) * z * ((r * t * w / Real.sqrt b : ℝ) : ℂ) =
      ((n * Real.sqrt a / (g * u) : ℝ) : ℂ) *
      ((p * (u * w / d) : ℝ) : ℂ) := by
  have real : (z.re : ℂ) = z := by
    conv_rhs => rw [hz]
    exact congrArg Complex.ofReal (by simpa only [Complex.ofReal_re] using congrArg Complex.re hz)
  have square : z.re ^ 2 = f := Complex.ofReal_injective (by rw [Complex.ofReal_pow,real,sq])
  have mag : |z.re| = Real.sqrt a * Real.sqrt b / (g*t*d) := by
    have e := congrArg Real.sqrt eq
    rw [← square,← mul_pow,Real.sqrt_sq_eq_abs,abs_mul,
      abs_of_pos (mul_pos (mul_pos hg ht) hd),Real.sqrt_mul ha.le] at e
    exact (eq_div_iff (mul_pos (mul_pos hg ht) hd).ne').mpr e
  have hs := Real.sqrt_pos.mpr hb
  rw [hz,mag,← Complex.ofReal_mul,← Complex.ofReal_mul,← Complex.ofReal_mul]
  congr 1
  field_simp

variable {m k h v : ℕ} {K : Shape m} {B : Shape (m+k+h)}
  (thin : Thin K.val B.val) (deg : h = (links K.val B.val).card + v)
  (S : Target .horizontal K B) (R : Source .horizontal K B)

private def upperScale :=
  normalization K.val S.val.val * Real.sqrt (upperFactor K.val S.val.val B.val (m+h+(m+k))) /
    (outputFixed K.val S.val.val B.val (separation K.val B.val) * upperMinor thin deg S)

private def lowerScale :=
  normalization R.val.val B.val * inputFixed K.val R.val.val B.val (separation K.val B.val) *
    lowerMinor thin deg R / Real.sqrt (lowerFactor K.val R.val.val B.val (m+h+(m+k)))

private theorem upperScale_pos : 0 < upperScale thin deg S := by
  unfold upperScale outputFixed
  exact div_pos (mul_pos (normalization_pos S.property.1.le)
    (Real.sqrt_pos.mpr (upper_pos _ _ _ _))) (mul_pos (pairs_pos _ _ _ _) (upperMinor_pos _ _ _))

private theorem lowerScale_pos : 0 < lowerScale thin deg R := by
  unfold lowerScale inputFixed
  exact div_pos (mul_pos (mul_pos (normalization_pos R.property.2.le) (pairs_pos _ _ _ _))
    (lowerMinor_pos _ _ _)) (Real.sqrt_pos.mpr (lower_pos _ _ _ _))

private theorem scaled_entry :
    matrix .horizontal K B S R * (lowerScale thin deg R : ℂ) =
      (upperScale thin deg S : ℂ) * exterior thin deg S R := by
  have l : R.val.val.card = K.val.card + h := by rw [R.val.property,K.property]
  have t : B.val.card = S.val.val.card + h := by rw [B.property,S.val.property]
  obtain ⟨sign,sq⟩ := ordinary R.property.1 S.property.1 R.property.2 S.property.2 l t
  rw [R.val.property,S.val.property] at sq
  have eq := complete K.val R.val.val S.val.val B.val (m+h+(m+k))
    (by rw [R.val.property]; omega) (by rw [B.property]; omega)
  rw [split_pairs _ _ _ _ R.property.1 S.property.1 R.property.2 S.property.2] at eq
  rw [exterior_value,matrix,Matrix.of_apply,scaled,upperScale,lowerScale]
  exact scale_entry sign sq eq (upper_pos _ _ _ _) (lower_pos _ _ _ _)
    (by unfold outputFixed; exact pairs_pos _ _ _ _)
    (by unfold inputFixed; exact pairs_pos _ _ _ _) (mixed_pos S R)
    (normalization_pos R.property.2.le) (upperMinor_pos thin deg S)

/-- One signed exterior transform simultaneously handles all midpoints. -/
theorem factorization : matrix .horizontal K B = exterior thin deg :=
  cancel_scaling _ _ (columns _ _ _) (exterior_rows thin deg)
    (upperScale thin deg) (lowerScale thin deg)
    (upperScale_pos thin deg) (lowerScale_pos thin deg) (scaled_entry thin deg)

/-- The explicit two-strip exchange coefficient, using only endpoint
labels, two diagonal signs and the common square Cauchy matrix. -/
theorem formula (V : Tableau K) :
    ((after V S ⬝ᵥ moved V R : ℝ) : ℂ) =
    ((outputSign S v * inputSign R : ℝ) : ℂ) *
      Exterior.compound v (Cauchy.Square.transform (x K.val B.val) (y K.val B.val))
        (outLabels thin deg S) (inLabels thin deg R) := by
  rw [overlap,factorization thin deg]
  rfl

/-- The first midpoint supplies the shape condition and degree. -/
theorem parameters (R : Source .horizontal K B) : Thin K.val B.val ∧
    h = (links K.val B.val).card + (h - (links K.val B.val).card) := by
  have bd := Finset.card_le_card (inputRows R).property.2.1
  rw [(inputRows R).property.2.2] at bd
  exact ⟨thin_of_first R.property.1 R.property.2,(Nat.add_sub_of_le bd).symm⟩

/-- Full output vector, including zero entries outside the permitted
midpoints. There are no extra geometric or spectral assumptions. -/
theorem exchange_vector (V : Tableau K) (Y : Tableau B) :
    (moved V R Y : ℂ) = ∑ S : Target .horizontal K B,
      (after V S Y : ℂ) * exterior (parameters R).1 (parameters R).2 S R := by
  rw [expansion,factorization (parameters R).1 (parameters R).2]

end Fourier.DiagramWindow.Ribbon
