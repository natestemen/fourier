import Fourier.StaircaseCauchyDictionary

/-!
# Localized perturbations of one partner digit

The rounded and exact angles need agree only to the declared accuracy
on columns occupied by the reference state. A row has two contributors.
Summing both terms uses the bijection flipping this digit, so there is
no factor for the number of labels, descriptors or partner bits.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Real
variable {a : Plan} {n : ℕ} (u : Fin n) (θ ϕ : Bits n → ℝ) (z : State n)

theorem coin_row (y : Bits n) :
    (coin u θ).toEuclideanLin z y =
      (cos (θ y) : ℂ) * z y +
      off ((CliffordT.flip u y) u) (θ (CliffordT.flip u y)) * z (CliffordT.flip u y) := by
  have e (x : Bits n) : y = CliffordT.flip u x ↔ CliffordT.flip u y = x :=
    ⟨fun h => by rw [h,CliffordT.flip_flip],fun h => by rw [← h,CliffordT.flip_flip]⟩
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,coin,
    add_mul,Finset.sum_add_distrib,ite_mul,e]

private theorem sum_le (x y : ℂ) : ‖x + y‖^2 ≤ 2*(‖x‖^2 + ‖y‖^2) :=
  (pow_le_pow_left₀ (norm_nonneg _) (norm_add_le _ _) 2).trans
    (by nlinarith [sq_nonneg (‖x‖ - ‖y‖)])

private theorem off_sq (b : Bool) (x y : ℝ) :
    ‖off b x - off b y‖ ^ 2 = (sin x - sin y)^2 := by
  cases b
  · simp only [off,Bool.false_eq_true,↓reduceIte,← Complex.ofReal_sub,Complex.norm_real,Real.norm_eq_abs,sq_abs]
  · rw [show off true x - off true y = -((sin x:ℂ) - sin y) by simp [off]; ring]
    rw [norm_neg,← Complex.ofReal_sub,Complex.norm_real,Real.norm_eq_abs,sq_abs]

theorem digit_error (close : ∀ x, z x ≠ 0 → Fmm.Gate.Close a (θ x) (ϕ x)) :
    dist ((coin u θ).toEuclideanLin z) ((coin u ϕ).toEuclideanLin z) ≤
      Fmm.Gate.allowance a * ‖z‖ := by
  let A (x : Bits n) := ((cos (θ x) : ℂ) - cos (ϕ x)) * z x
  let B (x : Bits n) := (off (x u) (θ x) - off (x u) (ϕ x)) * z x
  have row (x : Bits n) :
      ((coin u θ).toEuclideanLin z - (coin u ϕ).toEuclideanLin z) x =
        A x + B (CliffordT.flip u x) := by
    rw [PiLp.sub_apply,coin_row,coin_row]
    unfold A B
    ring
  have col (x : Bits n) : ‖A x‖^2 + ‖B x‖^2 ≤ (4*a.u)^2 * ‖z x‖^2 := by
    by_cases e : z x = 0
    · simp [A,B,e]
    unfold A B
    rw [norm_mul,norm_mul,mul_pow,mul_pow,← add_mul,off_sq,← Complex.ofReal_sub,
      Complex.norm_real,Real.norm_eq_abs,sq_abs]
    exact mul_le_mul_of_nonneg_right (close x e) (sq_nonneg _)
  have hu : 0 ≤ a.u := tol_nonneg _
  have bound : 6*a.u ≤ Fmm.Gate.allowance a := by
    unfold Fmm.Gate.allowance
    have h : 0 ≤ a.δ := tol_nonneg _
    exact le_add_of_nonneg_left (by positivity)
  apply le_trans _ (mul_le_mul_of_nonneg_right bound (norm_nonneg _))
  rw [dist_eq_norm_sub]
  apply le_of_sq_le_sq _ (by positivity)
  rw [EuclideanSpace.norm_sq_eq,mul_pow,EuclideanSpace.norm_sq_eq]
  simp only [row]
  apply (Finset.sum_le_sum fun x _ => sum_le (A x) (B (CliffordT.flip u x))).trans
  have reindex : ∑ x, ‖B (CliffordT.flip u x)‖ ^ 2 = ∑ x, ‖B x‖ ^ 2 :=
    Equiv.sum_comp (show Equiv.Perm (Bits n) from
      ⟨CliffordT.flip u,CliffordT.flip u,CliffordT.flip_flip u,CliffordT.flip_flip u⟩)
      (fun x => ‖B x‖ ^ 2)
  rw [← Finset.mul_sum,Finset.sum_add_distrib,reindex,← Finset.sum_add_distrib]
  apply (mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun x _ => col x))
    (show (0 : ℝ) ≤ 2 by norm_num)).trans
  rw [← Finset.mul_sum,← mul_assoc]
  exact mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg a.u])
    (Finset.sum_nonneg fun _ _ => sq_nonneg _)

end Fourier.Staircase.Cauchy
