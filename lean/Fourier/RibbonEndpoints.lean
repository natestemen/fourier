import Fourier.RibbonCompletion
import Fourier.SquareMinor

/-!
# The mixed factors on the interlaced endpoint lists

The optional upper endpoint is shifted by one in the square transform.
The comparison is unchanged because the shifted and lower endpoints
are integral and disjoint. All remaining phases split by midpoint.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Exterior Triangular Finset Cauchy

private theorem rows_product {I : Type} [LinearOrder I] {v : ℕ}
    (P : Basis I v) (f : I → ℕ) (inj : Function.Injective f) (g : ℕ → ℝ) :
    (∏ i ∈ P.val.image f, g i) = ∏ j, g (f (word P j)) := by
  rw [prod_image inj.injOn,← prod_finset_coe (fun i => g (f i)) P.val]
  exact (Equiv.prod_comp (P.val.orderIsoOfFin P.property).toEquiv (fun i => g (f i.val))).symm

variable {m k h v : ℕ} {K : Shape m} {B : Shape (m+k+h)}
  (thin : Thin K.val B.val) (deg : h = (links K.val B.val).card + v)
  (S : Target .horizontal K B) (R : Source .horizontal K B)

include thin deg in
theorem endpoints (f : ℕ → ℕ → ℝ) :
    variablePairs K.val R.val.val S.val.val B.val f =
      ∏ i, ∏ j, f (upperRow K.val B.val (word (outLabels thin deg S) i)).val
        (OrderDual.ofDual (word (inLabels thin deg R) j)).val := by
  have inj : Function.Injective (fun i => (upperRow K.val B.val i).val) :=
    fun _ _ e => (upperRow _ _).injective (Subtype.ext e)
  have inj' : Function.Injective (fun i : Component K.val B.val => (OrderDual.ofDual i).val) :=
    fun _ _ e => OrderDual.ofDual.injective (Subtype.ext e)
  rw [variablePairs,pairs,← in_rows thin deg R,← out_rows thin deg S,
    rows_product _ _ inj]
  exact prod_congr rfl fun _ _ => rows_product _ _ inj' _

include thin deg in
theorem mixed_gap :
    variablePairs K.val R.val.val S.val.val B.val (separation K.val B.val) =
      Square.cross (x K.val B.val) (y K.val B.val) (outLabels thin deg S) (inLabels thin deg R) :=
  endpoints thin deg S R _

include thin deg in
theorem mixed_phase :
    variablePairs K.val R.val.val S.val.val B.val (comparison K.val B.val) =
      comparePhase (x K.val B.val ∘ word (outLabels thin deg S))
        (y K.val B.val ∘ word (inLabels thin deg R)) := by
  rw [endpoints thin deg S R]
  refine prod_congr rfl fun i _ => prod_congr rfl fun j _ => ?_
  have ne := (interlaced K.val B.val).apart (word (outLabels thin deg S) i)
    (word (inLabels thin deg R) j)
  simp only [Function.comp_apply,comparison,x,y] at ne ⊢
  have iff (z t : ℤ) (e : (z : ℝ) ≠ (t : ℝ)) :
      (z : ℝ) - 1 < (t : ℝ) ↔ (z : ℝ) < (t : ℝ) := by
    rw [← Int.cast_one (R := ℝ),← Int.cast_sub,Int.cast_lt,Int.cast_lt]
    have : z ≠ t := fun h => e (congrArg Int.cast h)
    omega
  split_ifs with ha hb hb <;> first | rfl | exact (hb ((iff _ _ ne).mp ha)).elim | exact (ha ((iff _ _ ne).mpr hb)).elim

def inputSign :=
  inputFixed K.val R.val.val B.val (comparison K.val B.val)

def outputSign (v : ℕ) :=
  ((-1 : ℝ) ^ h.choose 2 * (-1 : ℝ) ^ v.choose 2) *
    outputFixed K.val S.val.val B.val (comparison K.val B.val)

theorem inputSign_sq : inputSign R ^ 2 = 1 := by rw [inputSign,inputFixed,pairs_sq]

private theorem square_neg (a : ℕ) : ((-1 : ℝ) ^ a)^2 = 1 := by
  rw [← pow_mul,mul_comm a,pow_mul]
  simp

theorem outputSign_sq (v : ℕ) : outputSign S v ^ 2 = 1 := by
  rw [outputSign,mul_pow,mul_pow,square_neg,square_neg,outputFixed,pairs_sq,one_mul,one_mul]

include thin deg in
theorem phase_formula :
    outputSign S v * inputSign R * ((-1 : ℝ) ^ v.choose 2 *
      comparePhase (x K.val B.val ∘ word (outLabels thin deg S))
        (y K.val B.val ∘ word (inLabels thin deg R))) =
      fullPhase h K.val R.val.val S.val.val B.val := by
  rw [fullPhase,split_pairs _ _ _ _ R.property.1 S.property.1 R.property.2 S.property.2,
    mixed_phase thin deg S R,outputSign,inputSign]
  ring_nf
  rw [pow_mul,square_neg,mul_one]

end Fourier.DiagramWindow.Ribbon
