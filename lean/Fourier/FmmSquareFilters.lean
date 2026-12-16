import Fourier.FmmSquareStar

/-!
# Two binary filters for the extra star row

Use the translated row and column coordinates themselves as
rotation operands. Their success amplitudes multiply the live
part of the enlarged matrix to exactly half the desired matrix.
The failure amplitudes are kept in separate registers.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square
open FiniteExterior Real Finset
variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)
    (spare : Fintype.card I < p.K) (r : ℕ)

theorem raisedX_lt (i : Option I) : S.raisedX i < 2^(p.d+1) := by
  cases i with
  | none => exact Nat.two_pow_pos _
  | some i => rw [raisedX,pow_succ];have := S.x_grid i;omega

theorem raisedY_lt (j : I) : S.raisedY j < 2^(p.d+1) := by
  rw [raisedY,pow_succ]
  have := S.y_grid j
  omega

def enlarge : Strict (starPlan p r) (Option I) I where
  x := S.raisedX
  y := S.raisedY
  a := S.raisedA
  b := S.raisedB
  x_grid := S.raisedX_lt
  y_grid := S.raisedY_lt
  x_inj i j e := by
    cases i <;> cases j
    · rfl
    · exact ((S.raisedX_pos _).ne e).elim
    · exact ((S.raisedX_pos _).ne' e).elim
    · exact congrArg some (S.x_inj (Nat.add_right_cancel e))
  y_inj _ _ e := S.y_inj (Nat.add_right_cancel e)
  disjoint i j e := by
    cases i with
    | none => exact (S.raisedY_pos j).ne e
    | some i => exact S.disjoint i j (Nat.add_right_cancel e)
  card := Fintype.card_option
  cap := by rw [Fintype.card_option];exact spare
  a_pos i := by
    cases i with
    | none => exact sqrt_pos.2 S.headMass_pos
    | some i => exact div_pos (S.a_pos i) (sqrt_pos.2 (Nat.cast_pos.mpr (S.raisedX_pos _)))
  b_pos j := mul_pos (S.b_pos j) (sqrt_pos.2 (Nat.cast_pos.mpr (S.raisedY_pos _)))
  a_sq := S.raisedA_sq
  b_sq := S.raisedB_sq

def post (i : I) := √((S.raisedX (some i):ℝ) / (2 * (2:ℝ)^p.d))
def pre (j : I) := √((2:ℝ)^p.d / (2 * (S.raisedY j:ℝ)))

theorem post_active (i : I) : S.raisedX (some i) < 2 * 2^p.d := by
  rw [mul_comm,← pow_succ];exact S.raisedX_lt _

theorem pre_active (j : I) : 2^p.d < 2 * S.raisedY j := by
  rw [raisedY]
  have := Nat.two_pow_pos p.d
  omega

theorem post_sq (i : I) : S.post i ^ 2 ≤ 1 := by
  rw [post,Real.sq_sqrt (by positivity),div_le_one (by positivity)]
  exact_mod_cast (S.post_active i).le

theorem pre_sq (j : I) : S.pre j ^ 2 ≤ 1 := by
  have := S.raisedY_pos j
  rw [pre,Real.sq_sqrt (by positivity),div_le_one (by positivity)]
  exact_mod_cast (S.pre_active j).le

theorem filtered (i j : I) :
    S.post i * ((S.enlarge spare r).geom.coeff (some i) (some j) * S.pre j) =
      (1/2:ℝ) * S.geom.coeff i j := by
  have hx : 0 < (S.raisedX (some i):ℝ) := Nat.cast_pos.mpr (S.raisedX_pos _)
  have hy : 0 < (S.raisedY j:ℝ) := Nat.cast_pos.mpr (S.raisedY_pos _)
  have gap : (S.raisedX (some i):ℝ) - S.raisedY j = (S.x i:ℝ) - S.y j := by
    rw [S.x_cast,S.y_cast,add_sub_add_right_eq_sub]
  rw [Strict.ordinary,S.ordinary]
  change S.post i * (S.raisedA (some i) * S.raisedB j /
    ((S.raisedX (some i):ℝ) - S.raisedY j) * S.pre j) = _
  rw [gap,raisedA,raisedB,post,pre,sqrt_div hx.le,sqrt_div (by positivity),
    sqrt_mul (by norm_num : (0:ℝ) ≤ 2),sqrt_mul (by norm_num : (0:ℝ) ≤ 2)]
  have nz := sub_ne_zero.mpr (S.order.apart i j)
  field_simp
  rw [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)]
  ring

end Fourier.Fmm.Square
