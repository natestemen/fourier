import Fourier.FmmResidues
import Fourier.FmmConstant
import Fourier.ProbabilityRotation

/-!
# Integer input words for the Cauchy acceptance rotation

A row sum and a column sum of the rounded residue table, the exact
integer distance and one generated public constant determine both
integer operands. The computed numerator stays strictly below the
denominator, so the physical angle circuit selects its active branch.
-/

namespace Fourier.Fmm
open FiniteExterior Real Finset ExteriorAngles
open CliffordT.Boolean.Arithmetic.Cordic

def distance (x : ℕ) : Option ℕ → ℕ
  | none => 1
  | some y => (x-y)+(y-x)

theorem cast_distance (x : ℕ) (y : Option ℕ) : (distance x y:ℝ) = |gap x y| := by
  cases y with
  | none => simp [gap,distance]
  | some y =>
    rcases le_total x y with h|h
    · simp [gap,distance,Nat.sub_eq_zero_of_le h,Nat.cast_sub h,
        abs_of_nonpos (sub_nonpos.mpr (Nat.cast_le.mpr h : (x:ℝ) ≤ y))]
    · simp [gap,distance,Nat.sub_eq_zero_of_le h,Nat.cast_sub h,
        abs_of_nonneg (sub_nonneg.mpr (Nat.cast_le.mpr h : (y:ℝ) ≤ x))]

theorem distance_bound {d x : ℕ} {y : Option ℕ} (hx : x < 2^d) (hy : Tag.Valid d x y) :
    0 < distance x y ∧ distance x y < 2^(d+1) := by
  have : 0 < (2:ℕ)^d := by positivity
  cases y with
  | none => rw [distance,pow_succ]; omega
  | some y => rw [distance,pow_succ]; obtain ⟨_,_⟩ := hy; omega

def top (p : Plan) (r c : ℕ) := r*c*Public.numerator p
def bottom (p : Plan) (g : ℕ) := 2^(p.b+9+p.B+p.B)*(g*g)

noncomputable section

theorem ratio (p : Plan) (r c : ℕ) (x : ℕ) (y : Option ℕ) :
    (top p r c:ℝ)/bottom p (distance x y) =
      Public.dyadic p * decode p r * decode p c * ((gap x y ^ 2)⁻¹) := by
  unfold top bottom Public.dyadic decode
  push_cast
  rw [cast_distance,←sq,sq_abs,pow_add,pow_add]
  ring

theorem selected {Z : Type*} (p : Plan) (w : Z → ℝ) (v : Z → ℕ)
    (h : ∀ i, Rel (p.u/16) (w i ^ 2) (decode p (v i))) (I : Finset Z) :
    Rel (p.u/16) (∑ i ∈ I, w i ^ 2) (decode p (∑ i ∈ I, v i)) := by
  classical
  induction I using Finset.induction_on with
  | empty => simp [ExteriorAngles.Rel,decode]
  | @insert i I hi ih =>
    rw [sum_insert hi,sum_insert hi,decode,Nat.cast_add,add_div]
    exact (h i).add ih

namespace Strict
variable {p : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict p X Y)

def rowTotal (t : Tag p.d) (j : Option Y) :=
  ∑ i ∈ univ.filter (fun i => S.geom.linked t i j), S.rowWord i

def colTotal (t : Tag p.d) (i : X) :=
  ∑ j ∈ univ.filter (fun j => S.geom.linked t i j), S.colWord j

theorem rowTotal_fit (t : Tag p.d) (j : Option Y) : S.rowTotal t j < 2^p.R :=
  sum_cap _ _ ((card_filter_le _ _).trans (by rw [card_univ]; exact S.cap))
    fun i _ => mass_cap (S.rowWord_spec i) (S.row_range i).2

theorem colTotal_fit (t : Tag p.d) (i : X) : S.colTotal t i < 2^p.R :=
  sum_cap _ _ ((card_filter_le _ _).trans (by rw [card_univ,Fintype.card_option,← S.card]; exact S.cap))
    fun j _ => mass_cap (S.colWord_spec j) (S.col_range j).2

theorem rowTotal_relative (t : Tag p.d) (j : Option Y) :
    Rel (p.u/16) (S.geom.rowMass t j) (decode p (S.rowTotal t j)) := by
  have e := selected p S.a S.rowWord S.rowWord_spec (univ.filter (fun i => S.geom.linked t i j))
  rw [sum_filter] at e
  simpa only [Geometry.rowMass,Geometry.rowPart,ite_pow,zero_pow (by decide : 2 ≠ 0),rowTotal]
    using e

theorem colTotal_relative (t : Tag p.d) (i : X) :
    Rel (p.u/16) (S.geom.colMass t i) (decode p (S.colTotal t i)) := by
  have e := selected p S.geom.b S.colWord S.colWord_spec (univ.filter (fun j => S.geom.linked t i j))
  rw [sum_filter] at e
  simpa only [Geometry.colMass,Geometry.colPart,ite_pow,zero_pow (by decide : 2 ≠ 0),colTotal]
    using e

def flagTop (t : Tag p.d) (i : X) (j : Option Y) := top p (S.rowTotal t j) (S.colTotal t i)
def flagBottom (i : X) (j : Option Y) := bottom p (distance (S.x i) (S.geom.y j))

variable {t : Tag p.d} {i : X} {j : Option Y}

theorem flag_split (h : S.geom.linked t i j) :
    Split (4*p.u) (S.geom.accept t i j ^ 2) (1 - S.geom.accept t i j ^ 2)
      ((S.flagTop t i j:ℝ)/S.flagBottom i j) (1-(S.flagTop t i j:ℝ)/S.flagBottom i j) := by
  rw [flagTop,flagBottom,ratio]
  exact S.geom.stable S.orthogonal.1 h (Public.accuracy p)
    (S.rowTotal_relative _ _) (S.colTotal_relative _ _)

theorem flag_active (h : S.geom.linked t i j) : S.flagTop t i j < S.flagBottom i j := by
  have hn := (distance_bound (S.geom.grid i) (S.geom.valid i j)).1
  have hpos : (0:ℝ) < S.flagBottom i j := by
    change (0:ℝ) < (bottom p (distance (S.geom.x i) (S.geom.y j)):ℝ)
    unfold bottom; positivity
  have he := (S.flag_split h).second.interval.1
  have hp := S.geom.acceptance_slack S.orthogonal.1 h
  have q : (0:ℝ) < (1-4*p.u)*(1-S.geom.accept t i j ^ 2) :=
    mul_pos (by linarith [p.unit_small]) (by linarith)
  have lt : (S.flagTop t i j:ℝ)/S.flagBottom i j < 1 := by linarith
  rw [div_lt_one hpos] at lt
  exact_mod_cast lt

theorem flag_angle (h : S.geom.linked t i j) :
    let θ := desired true (S.flagTop t i j) (S.flagBottom i j)
    (cos θ - S.geom.accept t i j)^2 + (sin θ - √(1-S.geom.accept t i j ^ 2))^2 ≤
      (4*p.u)^2 := by
  have lt := S.flag_active h
  have f := (S.flag_split h).distance (by linarith [p.unit_small])
  have e := CliffordT.Probability.target_coefficients lt
  have pos : (0:ℝ) < S.flagBottom i j := by exact_mod_cast (show 0 < S.flagBottom i j by omega)
  dsimp only
  rw [desired,if_pos rfl,if_pos lt,e.1,e.2,Nat.cast_sub lt.le,sub_div,div_self pos.ne']
  rw [sqrt_sq (S.geom.accept_nonneg t i j)] at f
  exact f

end Strict
end
end Fourier.Fmm
