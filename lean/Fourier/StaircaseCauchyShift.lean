import Fourier.StaircaseCauchyWindow
import Fourier.StaircaseCauchyCoherent
import Fourier.FmmSquareFilters

/-!
# Moving the extra star row to infinity

A square block can use the star circuit without filters. Reserve
one more mode and translate by a large dyadic. On the original
rows, the resulting entrywise factors stay close to one. The
column overlap controls leakage into the new row as well.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open Real Finset
def bits (a : Plan) := a.r + 1 + a.f + a.f
def shift (a : Plan) : Plan :=
  ⟨a.K+1, a.d + (bits a + bits a + 1), a.r+1, by omega⟩
def plan (a : Plan) := Fmm.Square.starPlan (shift a) (a.r+1)

variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Fmm.Square a I)

def wider : Fmm.Square (shift a) I where
  x := S.x
  y := S.y
  order := S.order
  x_grid i := (S.x_grid i).trans_le
    (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _))
  y_grid j := (S.y_grid j).trans_le
    (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _))
  cap := Nat.le_succ_of_le S.cap

def lifted : Strict (plan a) (Option I) I :=
  (wider S).enlarge (Nat.lt_succ_of_le S.cap) (a.r+1)

def loss (a : Plan) : ℝ := (2 : ℝ)^a.d / 2^(shift a).d

theorem loss_exact (a : Plan) : 2 * loss a = tol (bits a) ^ 2 := by
  change 2 * ((2:ℝ)^a.d / 2^(a.d+(bits a + bits a + 1))) = _
  rw [pow_add,pow_succ,pow_add,tol]
  field_simp

private theorem ratio {z t M B : ℝ} (hz : 0 ≤ z) (ht : 0 ≤ t) (hM : 0 < M)
    (hb : z ≤ B) : 1 - B/M ≤ √(t+M) / √(z+M) := by
  have h1 : 1 - B/M ≤ M/(z+M) := by
    rw [sub_div' hM.ne',div_le_div_iff₀ hM (by positivity)]
    nlinarith [mul_nonneg (hz.trans hb) hz]
  apply h1.trans
  have p : M / (z+M) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  calc
    _ ≤ √(M / (z+M)) := by
      apply Real.le_sqrt_of_sq_le
      simpa [sq] using mul_le_mul_of_nonneg_left p
        (show 0 ≤ M / (z+M) by positivity)
    _ ≤ _ := by
      rw [Real.sqrt_div hM.le]
      exact div_le_div_of_nonneg_right (Real.sqrt_le_sqrt (by linarith)) (Real.sqrt_nonneg _)

theorem overlap (i j : I) : (1 - loss a) * S.geom.coeff i j ^ 2 ≤
    (lifted S).geom.coeff (some i) (some j) * S.geom.coeff i j := by
  have gap : ((wider S).raisedX (some i):ℝ) - (wider S).raisedY j =
      (S.x i:ℝ) - S.y j := by
    rw [Fmm.Square.x_cast,Fmm.Square.y_cast,add_sub_add_right_eq_sub]
    rfl
  have m : (lifted S).geom.coeff (some i) (some j) =
      (√((wider S).raisedY j:ℝ) / √((wider S).raisedX (some i):ℝ)) * S.geom.coeff i j := by
    rw [Strict.ordinary,S.ordinary]
    change (wider S).raisedA (some i) * (wider S).raisedB j /
      (((wider S).raisedX (some i):ℝ) - (wider S).raisedY j) = _
    rw [gap,Fmm.Square.raisedA,Fmm.Square.raisedB]
    change S.a i / _ * (S.b j * _) / _ = _
    simp only [div_eq_mul_inv]
    ring
  rw [m,mul_assoc,← sq,Fmm.Square.x_cast,Fmm.Square.y_cast]
  refine mul_le_mul_of_nonneg_right (ratio (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    (by positivity) ?_) (sq_nonneg _)
  exact_mod_cast (S.x_grid i).le

end Far
end Fourier.Staircase.Cauchy
