import Fourier.FmmStrict
import Fourier.FmmMoments

/-!
# Finite-precision masses from the two strict Cauchy node sets

Both kinds of residues use a single charged cloud. Self terms and unit
distances contribute zero to the logarithm. The entrywise values after
the actual polynomial approximations are dyadic nonnegative integers
at the claimed scale, with common word width for all segmented sums.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior Moments Real Finset ExteriorAngles Layout

namespace Strict
variable {p : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict p X Y)

def cloud : Cloud p (X ⊕ Y) where
  support := univ
  point := Sum.elim S.x S.y
  charge := Sum.elim (fun _ => -1) (fun _ => 1)
  count := by rw [card_univ,Fintype.card_sum]; have := S.card; have := S.cap; omega
  bound j _ := by cases j with
    | inl i => exact S.x_grid i
    | inr j => exact S.y_grid j
  unit j _ := by cases j <;> norm_num

theorem potential (z : ℕ) : S.cloud.potential z =
    (∑ j, log ((z:ℝ)-S.y j)) - ∑ i, log ((z:ℝ)-S.x i) := by
  rw [Cloud.potential,show S.cloud.support = univ by rfl,Fintype.sum_sum_type]
  simp only [Cloud.logTerm,cloud,Sum.elim_inl,Sum.elim_inr,log_abs,neg_one_mul,one_mul,
    sum_neg_distrib,sub_eq_add_neg]
  rw [add_comm]

private theorem log_erase {Z : Type*} [Fintype Z] [DecidableEq Z] (i : Z) (f : Z → ℕ) :
    (∑ k ∈ univ.erase i, log ((f i:ℝ)-f k)) = ∑ k, log ((f i:ℝ)-f k) := by
  rw [sum_erase_eq_sub (mem_univ i)]
  simp

theorem log_row (i : X) : log (S.a i ^ 2) = S.cloud.potential (S.x i) := by
  have n1 : ∀ j ∈ (univ : Finset Y), (S.x i:ℝ) - S.y j ≠ 0 := fun j _ =>
    sub_ne_zero.mpr (by exact_mod_cast S.disjoint i j)
  have n2 : ∀ k ∈ univ.erase i, (S.x i:ℝ) - S.x k ≠ 0 := fun k hk =>
    sub_ne_zero.mpr (by exact_mod_cast S.x_inj.ne (ne_of_mem_erase hk).symm)
  rw [S.a_sq,log_div (prod_ne_zero_iff.mpr n1) (prod_ne_zero_iff.mpr n2),
    log_prod n1,log_prod n2,log_erase,S.potential]

theorem log_col (j : Y) : log (S.b j ^ 2) = -S.cloud.potential (S.y j) := by
  have n1 : ∀ i ∈ (univ : Finset X), (S.x i:ℝ) - S.y j ≠ 0 := fun i _ =>
    sub_ne_zero.mpr (by exact_mod_cast S.disjoint i j)
  have n2 : ∀ t ∈ univ.erase j, (S.y t:ℝ) - S.y j ≠ 0 := fun t ht =>
    sub_ne_zero.mpr (by exact_mod_cast S.y_inj.ne (ne_of_mem_erase ht))
  rw [S.b_sq,log_div (neg_ne_zero.mpr (prod_ne_zero_iff.mpr n1)) (prod_ne_zero_iff.mpr n2),
    log_neg_eq_log,log_prod n1,log_prod n2,S.potential,neg_sub]
  have flip (x y : ℝ) : log (x-y) = log (y-x) := by rw [←neg_sub,log_neg_eq_log]
  simp only [flip _ (S.y j),log_erase]

theorem relative_row (i : X) :
    Rel (p.u/16) (S.a i ^ 2) (S.cloud.approximate (S.x i) 1) := by
  refine ⟨sq_nonneg _,S.cloud.relative _ (S.x_grid i) (by norm_num) ?_
    (S.row_range i).1 (S.row_range i).2⟩
  rw [one_mul,S.log_row]

theorem relative_col (j : Y) :
    Rel (p.u/16) (S.b j ^ 2) (S.cloud.approximate (S.y j) (-1)) := by
  refine ⟨sq_nonneg _,S.cloud.relative _ (S.y_grid j) (by norm_num) ?_
    (S.col_range (some j)).1 (S.col_range (some j)).2⟩
  rw [neg_one_mul,S.log_col]

end Strict

def decode (p : Plan) (v : ℕ) : ℝ := v / 2^p.B

theorem integer_mass (p : Plan) (x : ℝ) (hx : 0 ≤ nearest p.B x) :
    decode p ⌊nearest p.B x * 2^p.B⌋₊ = nearest p.B x := by
  let z := ⌊(x + tol (p.B+1))*2^p.B⌋
  have hz : nearest p.B x * 2^p.B = (z:ℝ) := div_mul_cancel₀ _ (by positivity)
  have hz0 : 0 ≤ z := by
    exact_mod_cast (show (0:ℝ) ≤ z by rw [←hz]; positivity)
  rw [decode,hz,←Int.toNat_of_nonneg hz0]
  push_cast
  rw [Nat.floor_natCast,div_eq_iff (by positivity),hz,←Int.cast_natCast,Int.toNat_of_nonneg hz0]

theorem mass_cap {p : Plan} {x : ℝ} {v : ℕ} (h : Rel (p.u/16) x (decode p v))
    (hi : x ≤ 2^(2*p.d)) : v < 2^(p.B+2*p.d+1) := by
  have hh : decode p v < 2 * 2^(2*p.d) := by
    apply h.interval.2.trans_lt
    have hp : 0 < (2:ℝ)^(2*p.d) := by positivity
    apply lt_of_le_of_lt (mul_le_mul_of_nonneg_left hi
      (by have hu : 0 ≤ p.u := tol_nonneg _; positivity))
    exact mul_lt_mul_of_pos_right (by linarith [p.unit_small]) hp
  rw [decode,div_lt_iff₀ (by positivity)] at hh
  have h' : (v:ℝ) < 2^(p.B+2*p.d+1) := by
    rw [pow_add,pow_add]; exact hh.trans_eq (by ring)
  exact_mod_cast h'

theorem sum_cap {p : Plan} {Z : Type*} (I : Finset Z) (v : Z → ℕ) (hc : I.card ≤ p.K)
    (hv : ∀ i ∈ I, v i < 2^(p.B+2*p.d+1)) : (∑ i ∈ I, v i) < 2^p.R := by
  have hw : p.K < 2^p.f := ceilLog_cover _
  calc
    _ ≤ ∑ _i ∈ I, 2^(p.B+2*p.d+1) := sum_le_sum fun i hi => (hv i hi).le
    _ = I.card * 2^(p.B+2*p.d+1) := by rw [sum_const,smul_eq_mul]
    _ < 2^p.f * 2^(p.B+2*p.d+1) := Nat.mul_lt_mul_of_pos_right (hc.trans_lt hw) (by positivity)
    _ ≤ 2^p.R := by
      rw [←pow_add]
      exact Nat.pow_le_pow_right (by norm_num) (by unfold Plan.R; omega)

namespace Strict
variable {p : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict p X Y)

def rowWord (i : X) := ⌊S.cloud.approximate (S.x i) 1 * 2^p.B⌋₊
def colWord : Option Y → ℕ
  | none => 2^p.B
  | some j => ⌊S.cloud.approximate (S.y j) (-1) * 2^p.B⌋₊

theorem rowWord_spec (i : X) : Rel (p.u/16) (S.a i ^ 2) (decode p (S.rowWord i)) := by
  have e := S.relative_row i
  rw [rowWord,Cloud.approximate,integer_mass p _ (e.nonneg (by linarith [p.unit_small]))]
  exact e

theorem colWord_spec (j : Option Y) : Rel (p.u/16) (S.geom.b j ^ 2) (decode p (S.colWord j)) := by
  cases j with
  | none =>
    change Rel _ (1 ^ 2) (decode p (2^p.B))
    simp [ExteriorAngles.Rel,decode]
    have : 0 ≤ p.u := tol_nonneg _
    positivity
  | some j =>
    have e := S.relative_col j
    rw [colWord,Cloud.approximate,integer_mass p _ (e.nonneg (by linarith [p.unit_small]))]
    exact e

end Strict
end Fourier.Fmm
