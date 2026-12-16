import Fourier.RibbonFormula

/-!
# The strict-pair exponent in the mixed exchange

In content coordinates the input and output signs are exactly the
two phases evaluated on either side of the common exterior map.
All comparisons are strict, including when mandatory intervals overlap.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Contents Exterior Finset Young

def strictCount (A C : Finset ℤ) := ∑ a ∈ A, (C.filter (a < ·)).card

variable (K B : YoungDiagram)

def lastCode (i : ℕ) := high B i - 1

def forcedInput := (links K B).image (low K)
def forcedOutput := ((links K B).image Nat.succ).image (lastCode B)

def chosenInput {v : ℕ} (J : Basis (Component K B) v) :=
  J.val.image fun j => low K (OrderDual.ofDual j).val

def chosenOutput {v : ℕ} (I : Basis (Component K B) v) :=
  I.val.image fun i => lastCode B (upperRow K B i).val

theorem pairs_count (Q P : Finset ℕ) :
    pairs Q P (comparison K B) =
      (-1 : ℝ) ^ strictCount (Q.image (lastCode B)) (P.image (low K)) := by
  have inj : Function.Injective (lastCode B) :=
    fun _ _ e => (high_decreasing B).injective (sub_left_inj.mp e)
  rw [strictCount,sum_image inj.injOn,← prod_pow_eq_pow_sum,pairs]
  refine prod_congr rfl fun i _ => ?_
  rw [← prod_const,prod_filter,prod_image (low_decreasing K).injective.injOn]
  refine prod_congr rfl fun j _ => ?_
  have e : (high B i : ℝ) - 1 < (low K j : ℝ) ↔ lastCode B i < low K j := by
    rw [← Int.cast_lt (R := ℝ) (m := lastCode B i)]
    simp [lastCode]
  simp [comparison,e]

variable {m k h v : ℕ} {A : Shape m} {D : Shape (m+k+h)}
  (thin : Thin A.val D.val) (deg : h = (links A.val D.val).card + v)
  (S : Target .horizontal A D) (R : Source .horizontal A D)

def beforeCount {v : ℕ} (J : Basis (Component K B) v) :=
  strictCount (forcedOutput K B) (chosenInput K B J)

def afterCount (h : ℕ) {v : ℕ} (I : Basis (Component K B) v) :=
  (h.choose 2 - v.choose 2) + strictCount (forcedOutput K B) (forcedInput K B) +
    strictCount (chosenOutput K B I) (forcedInput K B)

theorem before_phase :
    inputSign R = (-1 : ℝ) ^ beforeCount A.val D.val (inLabels thin deg R) := by
  rw [inputSign,inputFixed,pairs_count,← in_rows thin deg R]
  simp only [image_image,beforeCount,forcedOutput,chosenInput,Function.comp_def]

private theorem reversal_difference {n r : ℕ} (le : r ≤ n) :
    (-1 : ℝ)^n * (-1 : ℝ)^r = (-1 : ℝ)^(n-r) := by
  rw [show (-1 : ℝ)^n = (-1 : ℝ)^(n-r) * (-1 : ℝ)^r by
    rw [← pow_add,Nat.sub_add_cancel le],mul_assoc,← sq,← pow_mul,mul_comm r,pow_mul]
  simp

theorem after_phase :
    outputSign S v = (-1 : ℝ) ^ afterCount A.val D.val h (outLabels thin deg S) := by
  have sub : (links A.val D.val).image Nat.succ ⊆ active S.val.val D.val :=
    (outputRows S).property.2.1
  rw [outputSign,reversal_difference (Nat.choose_le_choose _ (show v ≤ h by omega)),
    outputFixed,pairs,← prod_sdiff sub,← out_rows thin deg S]
  change _ * (pairs _ (links A.val D.val) (comparison A.val D.val) *
    pairs _ (links A.val D.val) (comparison A.val D.val)) = _
  rw [pairs_count,pairs_count,image_image,afterCount,pow_add,pow_add]
  unfold chosenOutput forcedOutput forcedInput
  simp only [Function.comp_def]
  ring

theorem counted_formula (V : Tableau A) :
    ((after V S ⬝ᵥ moved V R : ℝ) : ℂ) =
      (((-1 : ℝ) ^ (afterCount A.val D.val h (outLabels thin deg S) +
        beforeCount A.val D.val (inLabels thin deg R)) : ℝ) : ℂ) *
      compound v (Cauchy.Square.transform (x A.val D.val) (y A.val D.val))
        (outLabels thin deg S) (inLabels thin deg R) := by
  rw [formula thin deg S R V,after_phase thin deg S,before_phase thin deg R,pow_add]

end Fourier.DiagramWindow.Ribbon
