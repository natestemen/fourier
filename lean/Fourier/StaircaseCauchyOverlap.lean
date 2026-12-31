import Fourier.StaircaseCauchyShift

/-!
# One-particle error including the artificial mode

The input and target omit the new pole. All output modes are
included in the distance. The Frobenius bound costs a factor
of at most the mode capacity, covered by the spare shift bits.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open Finset
open Fmm.Square.Pulse (atLabel isometry)
private abbrev ordered {ι : Type} [DecidableEq ι] (o : LinearOrder ι) : LinearOrder ι :=
  { o with
    toDecidableEq := inferInstance
    compare_eq_compareOfLessAndEq := by
      intro x y
      refine (o.compare_eq_compareOfLessAndEq x y).trans ?_
      unfold compareOfLessAndEq
      congr 2 }

scoped instance topOrder {α : Type} [LinearOrder α] : LinearOrder (Option α) :=
  ordered (ι := Option α) (inferInstance : LinearOrder (WithTop α))

variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Fmm.Square a I)

def port (I : Type) [LinearOrder I] : Matrix (Option I) I ℂ := atLabel some

theorem port_columns : (port I)ᴴ * port I = 1 := isometry _ (fun _ _ => Option.some.inj)

def actual := (lifted S).geom.matrix * port I
def target := port I * S.geom.matrix

theorem actual_columns : (actual S)ᴴ * actual S = 1 := by
  rw [actual,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc
    (lifted S).geom.matrixᴴ,(lifted S).orthogonal.1,Matrix.one_mul,port_columns]

theorem target_columns : (target S)ᴴ * target S = 1 := by
  rw [target,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc
    (port I)ᴴ,port_columns,Matrix.one_mul,S.orthogonal.1]

private theorem sharpen (j : I) :
    (∑ i, ((lifted S).geom.coeff (some i) (some j) - S.geom.coeff i j)^2) ≤
    (∑ i, (lifted S).geom.coeff (some i) (some j)^2)
      + 1 - 2 * (1 - loss a) := by
  have h := sum_le_sum (s := univ) (fun i _ => overlap S i j)
  rw [← mul_sum,S.columns,mul_one] at h
  simp only [sub_sq,mul_assoc,sum_add_distrib,sum_sub_distrib,← mul_sum,S.columns]
  linarith

theorem column (j : I) : ∑ i, ‖(actual S - target S) i j‖^2 ≤ tol (bits a)^2 := by
  have h := (lifted S).columns (some j)
  rw [Fintype.sum_option] at h
  have p (i : I) : (target S) (some i) j = S.geom.matrix i j := by
    simp [target,port,Matrix.mul_apply,atLabel,ite_mul]
  have q : (target S) none j = 0 := by
    simp [target,port,Matrix.mul_apply,atLabel]
  have t (i : Option I) : actual S i j = (lifted S).geom.matrix i (some j) :=
    Fmm.Square.Pulse.write _ _ _ _
  rw [Fintype.sum_option, ← loss_exact]
  simp only [Matrix.sub_apply,p,q,t,sub_zero,Geometry.matrix,Matrix.of_apply,
    ← Complex.ofReal_sub,Complex.norm_real,Real.norm_eq_abs,sq_abs]
  linarith only [h,sharpen S j]

private theorem row {J : Type} (A : Matrix J I ℂ) (x : Exterior.Space I) (j : J) :
    ‖(A.toEuclideanLin x) j‖^2 ≤ (∑ i, ‖A j i‖^2) * ‖x‖^2 := by
  simp only [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec,dotProduct,
    WithLp.ofLp_toLp,EuclideanSpace.norm_sq_eq]
  apply le_trans _ (sum_mul_sq_le_sq_mul_sq univ (fun i => ‖A j i‖) (fun i => ‖x i‖))
  apply pow_le_pow_left₀ (norm_nonneg _) _ 2
  simpa only [norm_mul] using norm_sum_le univ (fun i => A j i * x i)

theorem single (x : Exterior.Space I) :
    ‖(actual S).toEuclideanLin x - (target S).toEuclideanLin x‖ ≤
      (a.K : ℝ) * tol (bits a) * ‖x‖ := by
  have nonneg := tol_nonneg (bits a)
  apply le_of_sq_le_sq _ (by positivity)
  rw [← LinearMap.sub_apply,← map_sub,EuclideanSpace.norm_sq_eq,mul_pow,mul_pow]
  apply (sum_le_sum (fun j _ => row (actual S - target S) x j)).trans
  rw [← sum_mul,sum_comm]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  apply (sum_le_sum fun j _ => column S j).trans
  rw [sum_const,card_univ,nsmul_eq_mul]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  exact_mod_cast (S.cap.trans (Nat.le_self_pow (by decide : 2 ≠ 0) a.K))

end Far
end Fourier.Staircase.Cauchy
