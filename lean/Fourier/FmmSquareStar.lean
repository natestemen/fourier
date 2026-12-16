import Fourier.FmmSquare

/-!
# An exact reduction from a square Cauchy problem to a star problem

Translate both lists by one grid length and add one row at zero.
The added row interlaces before the first column. Only one spare
mode and one extra coordinate bit are needed. All old entries
change by separate positive row and column factors.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square
open FiniteExterior Real Finset

variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)

def starPlan (p : Plan) (r : ℕ) : Plan := ⟨p.K,p.d+1,r,p.positive⟩
def raisedX : Option I → ℕ
  | none => 0
  | some i => S.x i + 2^p.d

def raisedY (j : I) := S.y j + 2^p.d

def headMass := (∏ j, (S.raisedY j : ℝ)) / ∏ i, (S.raisedX (some i) : ℝ)

def raisedA : Option I → ℝ
  | none => √S.headMass
  | some i => S.a i / √(S.raisedX (some i) : ℝ)

def raisedB (j : I) := S.b j * √(S.raisedY j : ℝ)

theorem raisedX_pos (i : I) : 0 < S.raisedX (some i) :=
  Nat.add_pos_right _ (Nat.two_pow_pos _)

theorem raisedY_pos (j : I) : 0 < S.raisedY j :=
  Nat.add_pos_right _ (Nat.two_pow_pos _)

theorem headMass_pos : 0 < S.headMass := by
  apply div_pos
  · exact prod_pos fun j _ => Nat.cast_pos.mpr (S.raisedY_pos j)
  · exact prod_pos fun i _ => Nat.cast_pos.mpr (S.raisedX_pos i)

theorem x_cast (i : I) : (S.raisedX (some i) : ℝ) = S.x i + (2:ℝ)^p.d := by
  simp [raisedX]

theorem y_cast (i : I) : (S.raisedY i : ℝ) = S.y i + (2:ℝ)^p.d := by
  simp [raisedY]

private theorem except_none (f : Option I → ℝ) :
    (∏ i ∈ univ.erase none, f i) = ∏ i, f (some i) := by
  rw [← filter_ne',prod_filter,Fintype.prod_option]
  simp

private theorem except_some (f : Option I → ℝ) (i : I) :
    (∏ j ∈ univ.erase (some i), f j) = f none * ∏ j ∈ univ.erase i, f (some j) := by
  rw [← filter_ne',prod_filter,Fintype.prod_option,← filter_ne',prod_filter]
  simp

omit [Fintype I] [LinearOrder I] in
private theorem flip_product (s : Finset I) (f : I → ℝ) (z : ℝ) :
    (∏ i ∈ s, (f i-z)) = (-1:ℝ)^s.card * ∏ i ∈ s, (z-f i) := by
  rw [← prod_const,← prod_mul_distrib]
  exact prod_congr rfl fun i _ => by ring

theorem raisedA_sq (i : Option I) : S.raisedA i ^ 2 =
    (∏ j, ((S.raisedX i:ℝ)-S.raisedY j)) /
      ∏ t ∈ univ.erase i, ((S.raisedX i:ℝ)-S.raisedX t) := by
  cases i with
  | none =>
    rw [raisedA,Real.sq_sqrt S.headMass_pos.le,except_none,raisedX,Nat.cast_zero]
    have neg (f : I → ℝ) : (∏ i, (0-f i)) = (-1:ℝ)^(univ : Finset I).card * ∏ i, f i := by
      rw [← prod_const,← prod_mul_distrib]
      exact prod_congr rfl fun _ _ => by ring
    rw [neg,neg,mul_div_mul_left _ _ (show (-1:ℝ)^((univ : Finset I).card) ≠ 0 by positivity)]
    rfl
  | some i =>
    rw [raisedA,div_pow,Real.sq_sqrt (Nat.cast_nonneg _),S.a_sq,except_some]
    simp only [S.y_cast,add_sub_add_right_eq_sub,raisedX,Nat.cast_add,
      Nat.cast_pow,Nat.cast_ofNat,Nat.cast_zero,sub_zero]
    rw [div_div, mul_comm _ ((S.x i:ℝ) + 2^p.d)]

theorem raisedB_sq (j : I) : S.raisedB j ^ 2 =
    -(∏ i, ((S.raisedX i:ℝ)-S.raisedY j)) /
      ∏ t ∈ univ.erase j, ((S.raisedY t:ℝ)-S.raisedY j) := by
  rw [raisedB,mul_pow,Real.sq_sqrt (Nat.cast_nonneg _),S.b_sq,Fintype.prod_option,raisedX,
    Nat.cast_zero,zero_sub,neg_mul,neg_neg]
  simp only [S.x_cast,S.y_cast,add_sub_add_right_eq_sub]
  rw [flip_product univ (fun i => (S.x i:ℝ)) (S.y j),
    flip_product (univ.erase j) (fun t => (S.y t:ℝ)) (S.y j),
    ← card_erase_add_one (mem_univ j),pow_succ]
  have nz : (-1:ℝ) ^ (univ.erase j).card ≠ 0 := by positivity
  field_simp

end Fourier.Fmm.Square
